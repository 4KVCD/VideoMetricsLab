// Asynchronous score saving and withdrawal for a comparison run (run_saves.h).
#include "run_saves.h"

#include <exception>
#include <string>
#include <utility>
#include <vector>

#include "vml/app_log.h"
#include "vml/metrics.h"

namespace vml {

namespace {

using namespace run_events;

const app_log::Logger logger("vml.job_runner");

// Bound the large arrays retained by asynchronous snapshots. A later snapshot
// can share earlier series, so charge their full capacities conservatively.
std::size_t series_bytes(const MetricResultSet& scores) {
    const auto storage = [](const auto& series) {
        return series.frame.capacity() * sizeof(int) + series.time.capacity() * sizeof(double) +
               series.values.capacity() * sizeof(float);
    };
    std::size_t bytes = 0;
    for (const auto& key : scores.keys()) {
        if (const auto* frames = scores.frame(key)) {
            bytes += storage(*frames) + frames->exact.capacity() * sizeof(double);
        } else if (const auto* sequence = scores.sequence(key)) {
            bytes += storage(*sequence);
        }
    }
    return bytes;
}

}  // namespace

void tell_safely(const RunEventSink& on_event, RunEvent event) {
    try {
        on_event(std::move(event));
    } catch (const std::exception& error) {
        logger.error(std::string("A run's event was not taken: ") + error.what());
    } catch (...) {
        logger.error("A run's event was not taken");
    }
}

void RunSaves::save(std::size_t job, const SaveTarget& target, std::shared_ptr<const ComparisonResult> result) {
    auto folder = std::make_shared<std::filesystem::path>();
    const auto bytes = series_bytes(result->metric_results);
    write(bytes, [this, job, target, result = std::move(result), folder] { *folder = store(job, target, *result); },
          [this, job, folder](const std::string& error) {
              if (error.empty()) {
                  tell_safely(on_event_, ScoresSaved{job, *folder});
              } else {
                  tell_safely(on_event_, SaveFailed{job, error});
              }
          });
}

void RunSaves::save_quietly(const SaveTarget& target, std::shared_ptr<const ComparisonResult> result) {
    const auto bytes = series_bytes(result->metric_results);
    write(bytes, [target, result = std::move(result)] { store(target, *result, nullptr); },
          [label = target.label](const std::string& error) {
              if (!error.empty()) {
                  logger.warning("Could not save the frame counts of " + label + ": " + error);
              }
          });
}

void RunSaves::take_back(std::size_t job, const MetricResultSet& scores) {
    write(series_bytes(scores), [this, job, scores] { files_[job].wrong.merge(withdraw_scores(scores, files_[job].written)); },
          [job](const std::string& error) {
              if (!error.empty()) {
                  logger.warning("Could not delete withdrawn scores of video " + std::to_string(job + 1) + ": " +
                                 error);
              }
          });
}

void RunSaves::end() {
    wait();
    for (const auto& [job, files] : std::exchange(files_, {})) {
        std::vector<std::string> metrics;
        for (const auto& [file, key] : files.wrong) {
            metrics.push_back(key);
        }
        if (!metrics.empty()) {
            const std::string why =
                metric_labels(metrics, " and ") + ": another program may have the file open. Calculate it again";
            logger.warning("Video " + std::to_string(job + 1) + ": wrong scores are still saved: " + why);
            tell_safely(on_event_, SaveFailed{job, why, true});
        }
    }
}

std::filesystem::path RunSaves::store(const SaveTarget& target, const ComparisonResult& result,
                                      WrittenScores* written) {
    return store_result(target.folder, result.source, target.test, target.recipe, result, target.label,
                        target.metrics, written);
}

std::filesystem::path RunSaves::store(std::size_t job, const SaveTarget& target, const ComparisonResult& result) {
    struct Noted {
        JobFiles& files;
        WrittenScores now{};
        ~Noted() {
            for (const auto& [file, key] : now) {
                files.written.insert_or_assign(file, key);
                files.wrong.erase(file);
            }
        }
    } noted{files_[job]};
    return store(target, result, &noted.now);
}

void RunSaves::wait() {
    std::unique_lock lock(mutex_);
    written_.wait(lock, [this] { return pending_ == 0; });
}

void RunSaves::write(std::size_t bytes, std::function<void()> work,
                     std::function<void(const std::string& error)> told) {
    {
        // Only scoring producers wait. The UI and the writer itself can keep
        // submitting unrelated work. Always admit one oversized result alone.
        constexpr std::size_t budget = 64 * 1024 * 1024;
        std::unique_lock lock(mutex_);
        written_.wait(lock, [&] {
            return pending_ == 0 || (pending_ < 64 && bytes <= budget && pending_bytes_ <= budget - bytes);
        });
        pending_bytes_ += bytes;
        ++pending_;
    }
    try {
        writes_.submit(std::move(work), [this, bytes, told = std::move(told)](const std::string& error) {
            try {
                told(error);
            } catch (...) {
                // WriteQueue completion callbacks must not throw.
                logger.error("Could not report the outcome of a score save");
            }
            done(bytes);
        });
    } catch (...) {
        done(bytes);
        throw;
    }
}

void RunSaves::done(std::size_t bytes) {
    const std::lock_guard lock(mutex_);
    pending_bytes_ -= bytes;
    --pending_;
    written_.notify_all();
}

}  // namespace vml
