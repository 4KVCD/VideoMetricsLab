#include "run_worker.h"

#include <algorithm>
#include <chrono>
#include <exception>
#include <stdexcept>
#include <thread>
#include <utility>

#include "vml/app_log.h"
#include "vml/ffmpeg_tools.h"
#include "vml/gpu_frames.h"
#include "vml/hardware_decoding.h"
#include "vml/perceptual.h"
#include "vml/platform/system.h"
#include "vml/vship_run.h"

namespace vml::app {

namespace {

// A fake run's task (FakeRun): frames counted at about 120 a
// second to three fifths of the video, then held there, until the run is
// cancelled; paused while the run is. A failing one fails at once. Nothing
// is read or scored. It never returns: its job's real task is never run.
[[noreturn]] void fake_task(FakeRun fake, long long total, const ProgressCallback& on_progress,
               const CancelToken& cancel) {
    if (fake == FakeRun::failing) {
        throw std::runtime_error("A fake failure (VML_DEV): nothing was scored.");
    }
    total = std::max(total, 1000LL);
    long long current = 0;
    // A step of 12 frames every tenth tick of 10 ms: a cancel is seen within
    // 10 ms.
    for (int tick = 0;; ++tick) {
        cancel.throw_if_cancelled();
        if (!cancel.paused() && tick % 10 == 0) {
            current = std::min(current + 12, total * 3 / 5);
            if (on_progress) {
                on_progress(current, total, 120.0);
            }
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
}

}  // namespace

RunWorker::RunWorker(std::vector<VmafJob> jobs, bool gpu_metrics_together, Settings settings, QObject* parent,
                     FakeRun fake)
    : QThread(parent),
      job_count_(jobs.size()),
      gpu_decode_(std::any_of(jobs.begin(), jobs.end(), [](const VmafJob& job) { return job.options.gpu_decode; })),
      settings_(std::move(settings)),
      fake_(fake) {
    if (fake != FakeRun::none) {
        // Without the saved scores a video's result is made from, a failed
        // or cancelled fake video has no result: it is never shown or saved
        // again (a real run keeps and saves what was saved, with what it
        // finished).
        for (VmafJob& job : jobs) {
            job.cached_result.reset();
            job.cached_metrics = MetricResultSet();
            // A video scored already has nothing planned: given a task, it is
            // faked too, rather than failing at once as having none.
            if (job.tasks.empty()) {
                job.tasks.push_back(MetricTask{"ffmpeg", job.metric_keys.empty() ? std::vector<std::string>{"psnr"}
                                                                                  : job.metric_keys});
            }
        }
    }
    qRegisterMetaType<std::vector<vml::TaskSnapshot>>();
    qRegisterMetaType<vml::ComparisonResult>();
    qRegisterMetaType<vml::MetricFailures>();
    qRegisterMetaType<vml::RunFacts>();
    RunEvents events;
    events.job_started = [this](std::size_t index) { emit job_started(static_cast<int>(index)); };
    events.task_progress = [this](std::size_t index, const std::vector<TaskSnapshot>& tasks) {
        emit task_progress(static_cast<int>(index), tasks);
    };
    events.result_updated = [this](std::size_t index, const ComparisonResult& result) {
        emit result_updated(static_cast<int>(index), result);
    };
    events.job_finished = [this](std::size_t index, const ComparisonResult& result) {
        ended(index);
        emit job_finished(static_cast<int>(index), result);
    };
    events.job_partially_failed = [this](std::size_t index, const ComparisonResult& result, const std::string& message,
                                         const std::string& stderr_tail, const MetricFailures& failures) {
        ended(index);
        emit job_partially_failed(static_cast<int>(index), result, QString::fromStdString(message),
                                  QString::fromStdString(stderr_tail), failures);
    };
    events.job_failed = [this](std::size_t index, const std::string& message, const std::string& stderr_tail) {
        ended(index);
        emit job_failed(static_cast<int>(index), QString::fromStdString(message), QString::fromStdString(stderr_tail));
    };
    events.job_facts = [this](std::size_t index, const RunFacts& facts) {
        emit job_facts(static_cast<int>(index), facts);
    };
    events.cancelled = [this] { emit cancelled(); };
    // The counts files state, always (they cost nothing); whole files read
    // only when asked. ffprobe as the run found it (environment_, set as it starts).
    // Each file once: every test video's pairing asks for the reference's.
    if (fake == FakeRun::none) {  // a fake run reads no file
        events.count_frames = counting_each_file_once([this, read = settings_.check_frame_counts](const VideoInfo& video) {
            return container_frame_counter(environment_.ffprobe, cancel_, read)(video);
        });
    }
    scheduler_ = std::make_unique<JobScheduler>(
        std::move(jobs), std::move(events),
        [this](const VmafJob& job, const VmafOptions& options, const ProgressCallback& on_progress,
               const StatusCallback& on_status, const CancelToken& token) {
            if (fake_ != FakeRun::none) {
                fake_task(fake_, job.distorted_info.nb_frames, on_progress, token);  // never returns
            }
            return run_job_task(environment_, job, options, on_progress, on_status, token);
        },
        [this](const VmafJob& job, const std::vector<std::string>& keys, bool together, const PerceptualHooks& hooks,
               const CancelToken& token) {
            if (fake_ != FakeRun::none) {
                fake_task(fake_, job.distorted_info.nb_frames, hooks.on_progress, token);  // never returns
            }
            const PerceptualRequest request{environment_, job.source_info,         job.distorted_info,
                                            job.options,  job.perceptual_backends, job.cvvdp};
            return run_perceptual_task(request, keys, together, hooks, token);
        },
        gpu_metrics_together, cancel_);
}

RunWorker::~RunWorker() = default;

// The run's own lines in the log, as the Python app's JobScheduler writes
// them.
const app_log::Logger run_logger("vml.job_runner");

void RunWorker::cancel() {
    run_logger.info("Run: cancel requested");
    cancel_.cancel();
}

void RunWorker::pause() {
    run_logger.info("Run: paused");
    cancel_.pause();
}

void RunWorker::resume() {
    run_logger.info("Run: resumed");
    cancel_.resume();
}

void RunWorker::run() {
    // A background boundary: whatever goes wrong ends the videos the run had
    // not ended, with why, rather than the program.
    try {
        if (fake_ != FakeRun::none) {
            scheduler_->run();  // no FFmpeg asked for: nothing is read
            emit all_finished();
            return;
        }
        const ToolsStatus tools = check_tools(settings_);
        if (!tools.ok()) {
            std::string why = "FFmpeg cannot be used:";
            for (const std::string& problem : tools.problems()) {
                why += " " + problem;
            }
            fail_the_rest(why);
        } else {
            // Which decoders this FFmpeg and these GPUs have is only asked
            // when a video may be decoded on the GPU, once per FFmpeg (the
            // run's plan asked already, MainWindow::use_tools too).
            environment_ = RunEnvironment{
                tools.ffmpeg.path, format_version(tools.ffmpeg.version), tools.ffprobe.path,
                gpu_decode_ ? DecodingCapabilities::remembered(tools.ffmpeg.path) : DecodingCapabilities{},
                platform::logical_cores()};
            trust_gpu_decoding();  // found wrong in an earlier run, maybe under another program's load: asked again
            scheduler_->calculate_saved_scores_of_other_bars(environment_.ffmpeg);
            scheduler_->run();
        }
    } catch (const std::exception& error) {
        fail_the_rest(error.what());
    }
    emit all_finished();
}

void RunWorker::ended(std::size_t index) {
    const std::lock_guard lock(ended_mutex_);
    ended_.insert(index);
}

void RunWorker::fail_the_rest(const std::string& message) {
    for (std::size_t index = 0; index < job_count_; ++index) {
        bool open = false;
        {
            const std::lock_guard lock(ended_mutex_);
            open = ended_.insert(index).second;
        }
        if (open) {
            emit job_failed(static_cast<int>(index), QString::fromStdString(message), QString());
        }
    }
}

}  // namespace vml::app
