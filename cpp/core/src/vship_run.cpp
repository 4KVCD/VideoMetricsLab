#include "vml/vship_run.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <deque>
#include <fstream>
#include <future>
#include <iterator>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <system_error>
#include <thread>
#include <tuple>

#include "vml/app_log.h"
#include "vml/append.h"
#include "vml/build_info.h"
#include "vml/colour.h"
#include "vml/crop_detect.h"
#include "vml/ffmpeg_tools.h"
#include "vml/film_grain_scoring.h"
#include "vml/frame_sync.h"
#include "vml/geometry.h"
#include "vml/gpu_checks.h"
#include "vml/gpu_frames.h"
#include "vml/gpu_share.h"
#include "vml/gpu_vmaf.h"
#include "vml/grain_feed.h"
#include "vml/hardware_decoding.h"
#include "vml/isolated.h"
#include "vml/metrics.h"
#include "vml/number_format.h"
#include "vml/perceptual_cpu.h"
#include "vml/platform/pipe.h"
#include "vml/platform/process.h"
#include "vml/platform/system.h"
#include "vml/python_text.h"
#include "vml/run_errors.h"
#include "vml/run_json.h"
#include "vml/size_changes.h"
#include "vml/threads.h"
#include "vml/score_identity.h"

namespace vml {

namespace {

const app_log::Logger logger("vml.perceptual_vship");

// Vship handlers working at once per metric. Where the GPU sets the pace,
// more keep it busy between one handler's kernels: Vship-fast's README
// measures three at 1.2-1.6x the speed of one on an RTX 3070. Where decoding
// does, they change nothing: on an RTX 5090, FFmpeg decoding 4K 10-bit, each
// metric scored about 50 pairs a second with one, two or three, with the
// same scores. On MoltenVK one: on an M1 Pro two gained at most 3%
// (1080p, 480 pairs: SSIMULACRA2 53.2 against 54.5 pairs a second,
// Butteraugli 21.7 against 22.0, CVVDP 39.1 against 39.2), for twice the
// handlers' memory; Vship 5.1.2 lost the GPU there with two Butteraugli
// handlers.
#ifdef __APPLE__
constexpr std::size_t lanes_per_metric = 1;
#else
constexpr std::size_t lanes_per_metric = 2;
#endif
// Frames in flight per video whose frames reach Vship through pinned memory:
// one per lane being scored, one waiting and one being filled, so that
// decoding, transfer and GPU work overlap. A 4K 10-bit frame is 25 MB of
// pinned memory, so this is 250 MB for a 4K pair.
constexpr int ring_slots = static_cast<int>(lanes_per_metric) + 3;
// The pictures a GPU decoder keeps of its own, in GPU memory.
constexpr int decoder_pool = 4;
// Where the decoder copies its pictures into Vship's GPU memory instead
// (DeviceSlots), the ring is GPU memory too, beside the decoder's own: one
// slot per lane, and two pictures for the decoder to decode ahead into, keep
// a video at the 4 frames of GPU memory its decoder held alone before. On an
// RTX 5090, a 4K 10-bit pair, against 5 slots and 4 pictures: SSIMULACRA2
// 21.84 against 21.87 s, all three metrics 78.57 against 78.32 s, the GPU's
// peak memory 2175 against 2634 MB above idle (2170 through pinned memory).
constexpr int device_ring_slots = static_cast<int>(lanes_per_metric);
constexpr int device_decoder_pool = 2;
constexpr int end_of_video = -1;
constexpr std::string_view y4m_frame_marker = "FRAME\n";
// How long an FFmpeg that ended partway through a frame is given to exit by
// itself.
constexpr std::chrono::seconds partial_frame_exit_wait(10);
const std::vector<std::string> vship_metrics{"ssimulacra2", "butteraugli", "cvvdp"};

std::string label_of(const std::string& key) { return std::string(metric_definition(key).label); }

// The source's and the test video's leads (frame_range.h's with_leads); none where the test video is resampled.
std::pair<long long, long long> leads(const VmafOptions& options) {
    if (options.resample_test) {
        return {0, 0};
    }
    return {std::max(0LL, options.source_lead_frames), std::max(0LL, options.test_lead_frames)};
}

// Where the pairs end in the reference's frames: the test video's end moved by the leads.
long long pair_frames(const VmafOptions& options, const VideoInfo& source, const VideoInfo& distorted) {
    const auto [source_lead, test_lead] = leads(options);
    return std::max(0LL, std::min(source.estimated_frame_count(),
                                  distorted.estimated_frame_count() - test_lead + source_lead));
}

// An exit code as the log gives it: in hexadecimal too, as Windows' crash
// codes are known (0xC0000005).
std::string exit_code_for_log(int code) {
    std::array<char, 16> hex{};
    std::snprintf(hex.data(), hex.size(), "0x%08X", static_cast<unsigned>(code));
    return platform::exit_code_text(code) + " (" + hex.data() + ")";
}

// ------------------------------------------------------------ frame memory

// One frame's buffer in Vship's pinned (page-locked) memory, its size rounded
// up to whole host_import_alignment, so that a GPU decoder can import all of it.
class PinnedBuffer {
public:
    static constexpr std::size_t import_alignment = host_import_alignment;

    PinnedBuffer(const VshipLibrary& library, std::size_t bytes, int gpu_id)
        : library_(library),
          capacity_((bytes + import_alignment - 1) / import_alignment * import_alignment),
          gpu_id_(gpu_id) {
        const int error = library_.pinned_malloc(&address_, capacity_, gpu_id);
        if (error != 0 || address_ == nullptr) {
            address_ = nullptr;
            throw VshipUnavailableError("Could not allocate Vship pinned frame memory: " + library_.message(error));
        }
    }
    ~PinnedBuffer() {
        if (address_ != nullptr) {
            library_.pinned_free(address_, gpu_id_);
        }
    }
    PinnedBuffer(const PinnedBuffer&) = delete;
    PinnedBuffer& operator=(const PinnedBuffer&) = delete;

    std::uint8_t* data() const { return static_cast<std::uint8_t*>(address_); }
    std::size_t capacity() const { return capacity_; }
    // Whether a GPU decoder can import the whole buffer (Vship's allocations
    // have started 64 KiB aligned on every GPU tried)
    bool importable() const { return reinterpret_cast<std::uintptr_t>(address_) % import_alignment == 0; }

    // The frame's three planes, in the order Vship reads them.
    std::array<const std::uint8_t*, 3> planes(const VshipImageFormat& format,
                                              const std::array<std::size_t, 3>& sizes) const {
        const std::array<std::size_t, 3> offsets{0, sizes[0], sizes[0] + sizes[1]};
        std::array<const std::uint8_t*, 3> found{};
        for (std::size_t plane = 0; plane < 3; ++plane) {
            found[plane] = data() + offsets[static_cast<std::size_t>(format.plane_order[plane])];
        }
        return found;
    }

private:
    const VshipLibrary& library_;
    std::size_t capacity_;
    void* address_ = nullptr;
    int gpu_id_;
};

// How a hardware-decoded frame crosses the pipe as it was downloaded (NV12,
// P010): a luma plane of `luma` bytes, then U and V interleaved, `plane`
// bytes each once split, 2 bytes a sample when `wide`.
struct InterleavedChroma {
    std::size_t luma = 0;
    std::size_t plane = 0;
    bool wide = false;
};

using Planes = std::vector<std::array<const std::uint8_t*, 3>>;  // each slot's planes

// A ring's frames in Vship's GPU memory instead of pinned memory, each
// imported by the video's own decoder, which copies its pictures there on the
// GPU (copy_planes): a picture then never crosses to system memory and back,
// and Vship reads it where it is. Each slot is one allocation, imported once
// (a second import of an allocation fails), its planes packed as a host
// frame's, each starting on a plane_alignment boundary.
class DeviceSlots {
public:
    // Nothing where Vship's build has no such memory, the video is not 4:2:0
    // (the decoders copy 4:2:0 planes only), or the memory cannot be made or
    // the decoder cannot import it; `refusal` then says why, and the video's
    // frames go through pinned memory as before.
    static std::unique_ptr<DeviceSlots> open(const VshipLibrary& library, GpuFrameStream& decoder,
                                             const VshipImageFormat& image,
                                             const VshipImageFormat::Layout& layout, int gpu_id,
                                             std::string& refusal) {
        if (const std::optional<std::string> why = refusal_for(library, image)) {
            refusal = *why;
            return nullptr;
        }
        if (!decoder.copies_planes()) {
            refusal = "its decoder does not copy its pictures on the GPU";
            return nullptr;
        }
        try {
            return std::unique_ptr<DeviceSlots>(new DeviceSlots(library, decoder, image, layout, gpu_id));
        } catch (const VshipUnavailableError& error) {
            refusal = error.what();
            return nullptr;
        }
    }

    // Why a video with this `image` cannot have its frames in Vship's GPU
    // memory, whatever its decoder; nothing where it can.
    static std::optional<std::string> refusal_for(const VshipLibrary& library, const VshipImageFormat& image) {
        if (library.device_input_malloc == nullptr || library.device_input_free == nullptr ||
            library.shared_device_info == nullptr || library.compute_handler_from_device == nullptr) {
            return "this Vship cannot take frames in GPU memory";
        }
        if (image.family == 1 || image.subw != 1 || image.subh != 1) {
            return "it is not 4:2:0";
        }
        return std::nullopt;
    }

    ~DeviceSlots() {
        unimport();
        for (const Slot& slot : slots_) {
            library_.device_input_free(slot.address, gpu_id_);
        }
    }
    DeviceSlots(const DeviceSlots&) = delete;
    DeviceSlots& operator=(const DeviceSlots&) = delete;

    // Copies the decoder's picture in `picture` into ring slot `slot` with
    // the GPU, returning once it is there.
    void copy(int picture, int slot) {
        const std::uint64_t base = slots_[static_cast<std::size_t>(slot)].imported;
        decoder_.copy_planes(picture, {base + offsets_[0], base + offsets_[1], base + offsets_[2]}, strides_);
    }

    // Each slot's planes as Vship's device addresses, in the order Vship
    // reads them.
    Planes planes() const {
        Planes found;
        for (const Slot& slot : slots_) {
            std::array<const std::uint8_t*, 3> planes{};
            for (std::size_t plane = 0; plane < 3; ++plane) {
                const std::uint64_t address =
                    slot.address + offsets_[static_cast<std::size_t>(image_.plane_order[plane])];
                planes[plane] = reinterpret_cast<const std::uint8_t*>(static_cast<std::uintptr_t>(address));
            }
            found.push_back(planes);
        }
        return found;
    }

    // Gives the imports back to the decoder: before it closes, which
    // forgets them.
    void unimport() {
        for (Slot& slot : slots_) {
            if (slot.import != nullptr) {
                decoder_.unimport(slot.import);
                slot.import = nullptr;
            }
        }
    }

private:
    // Vship needs 16 bytes; a GPU page of alignment costs nothing here.
    static constexpr std::uint64_t plane_alignment = 256;

    struct Slot {
        std::uint64_t address = 0;   // Vship's
        std::uint64_t imported = 0;  // the decoder's, for the same memory
        void* import = nullptr;      // what the decoder's unimport takes
    };

    DeviceSlots(const VshipLibrary& library, GpuFrameStream& decoder, const VshipImageFormat& image,
                const VshipImageFormat::Layout& layout, int gpu_id)
        : library_(library), decoder_(decoder), image_(image), strides_(layout.strides), gpu_id_(gpu_id) {
        for (std::size_t plane = 1; plane < 3; ++plane) {
            const std::uint64_t end = offsets_[plane - 1] + layout.plane_bytes[plane - 1];
            offsets_[plane] = (end + plane_alignment - 1) / plane_alignment * plane_alignment;
        }
        const std::uint64_t bytes = offsets_[2] + layout.plane_bytes[2];
        // AMD's decoder and vvdec-vulkan import into a Vulkan device of their
        // own, which must be Vship's GPU and driver.
        SharedDevice exporter;
        if (library_.shared_device_info(exporter.device_uuid.data(), exporter.driver_uuid.data(), gpu_id) != 0) {
            throw VshipUnavailableError("Vship cannot share its GPU memory: " + library_.message(std::nullopt));
        }
        try {
            // One at a time, so that a failure part-way through frees those
            // already made (the destructor does not run).
            for (int count = 0; count < device_ring_slots; ++count) {
                Slot slot;
                void* handle = nullptr;
                std::uint64_t allocation = 0;
                if (library_.device_input_malloc(&slot.address, &handle, &allocation, &exporter.memory_type, bytes,
                                                 gpu_id) != 0) {
                    throw VshipUnavailableError("Vship's GPU memory for frames: " + library_.message(std::nullopt));
                }
                const std::optional<std::pair<std::uint64_t, void*>> imported =
                    decoder_.import_memory(handle, allocation, &exporter);
                platform::close_native_handle(handle);
                if (!imported) {
                    library_.device_input_free(slot.address, gpu_id);
                    throw VshipUnavailableError("the decoder cannot write into Vship's GPU memory");
                }
                std::tie(slot.imported, slot.import) = *imported;
                slots_.push_back(slot);
            }
        } catch (...) {
            unimport();
            for (const Slot& slot : slots_) {
                library_.device_input_free(slot.address, gpu_id);
            }
            throw;
        }
    }

    const VshipLibrary& library_;
    GpuFrameStream& decoder_;
    VshipImageFormat image_;
    std::array<std::uint64_t, 3> offsets_{};
    std::array<std::int64_t, 3> strides_;
    int gpu_id_;
    std::vector<Slot> slots_;
};

// A ring of pinned frame buffers that a thread fills with one video's
// frames, handing them over in order, and that the scoring gives each slot
// back to once Vship is done with it. The pinned memory is freed with the
// ring, once the thread that fills it has stopped (each kind of stream's
// close).
class FrameRing {
public:
    // Without `pinned`, the slots' memory is the kind's own (NativeFrameStream's DeviceSlots).
    FrameRing(const VshipLibrary& library, std::size_t frame_bytes, int gpu_id, bool pinned = true) {
        // One at a time, so that a failure part-way through frees those
        // already allocated (25 MB of pinned memory each for 4K 10-bit).
        const int slots = pinned ? ring_slots : device_ring_slots;
        for (int slot = 0; slot < slots; ++slot) {
            if (pinned) {
                buffers_.push_back(std::make_unique<PinnedBuffer>(library, frame_bytes, gpu_id));
            }
            free_.put(slot);
        }
    }
    virtual ~FrameRing() = default;
    FrameRing(const FrameRing&) = delete;
    FrameRing& operator=(const FrameRing&) = delete;

    // Each slot's planes, in the order Vship reads them.
    virtual Planes planes(const VshipImageFormat& format, const std::array<std::size_t, 3>& sizes) const {
        Planes found;
        for (const std::unique_ptr<PinnedBuffer>& buffer : buffers_) {
            found.push_back(buffer->planes(format, sizes));
        }
        return found;
    }

    // Whether planes() are addresses in Vship's GPU memory.
    virtual bool on_device() const { return false; }

    // Starts decoding.
    virtual void start() = 0;

    // Stops decoding and the thread that fills the ring.
    virtual void close() = 0;

    // The next filled slot, or end_of_video. Throws the filling thread's
    // error, and Cancelled; checks `cancel` every 100 ms while it waits.
    int next(const CancelToken& cancel) {
        while (true) {
            cancel.throw_if_cancelled();
            if (std::optional<Filled> item = filled_.get_for(std::chrono::milliseconds(100))) {
                if (item->error) {
                    std::rethrow_exception(item->error);
                }
                return item->slot;
            }
        }
    }

    // Gives a slot back once Vship is done with it.
    void release(int slot) { free_.put(slot); }

protected:
    struct Filled {
        int slot = end_of_video;
        std::exception_ptr error;  // the filling thread's, handed over instead of a slot
    };

    std::vector<std::unique_ptr<PinnedBuffer>> buffers_;
    Channel<int> free_;
    Channel<Filled> filled_;
    std::thread thread_;
};

// One video decoded by FFmpeg, feeding a ring (the Python app's
// _FrameStream): a thread reads FFmpeg's frames into free slots. If hardware
// decoding fails before giving a frame, the same pictures are decoded in
// software instead (the next command), and `on_software` is called first.
// `video` is the file it decodes, which a VideoSizeChanged names. With a
// `feed`, FFmpeg reads the video's pictures from the app (grain_feed.h; its
// one command has the feed's input): the feeding's failure, or its end
// before the video's, fails the pass for good, whatever FFmpeg did.
class FrameStream : public FrameRing {
public:
    FrameStream(const VshipLibrary& library, std::size_t frame_bytes, std::vector<std::vector<std::string>> commands,
                std::filesystem::path video, std::string label, std::optional<InterleavedChroma> split,
                std::function<void()> on_software, int gpu_id, std::unique_ptr<PictureFeed> feed = nullptr)
        : FrameRing(library, frame_bytes, gpu_id),
          frame_bytes_(frame_bytes),
          commands_(std::move(commands)),
          video_(std::move(video)),
          label_(std::move(label)),
          split_(split),
          on_software_(std::move(on_software)),
          feed_(std::move(feed)) {
        if (split_) {
            staging_.resize(2 * split_->plane);
        }
    }

    ~FrameStream() override { close(); }

    void start() override {
        thread_ = std::thread([this] { run(); });
    }

    void close() override {
        {
            const std::lock_guard lock(process_mutex_);
            stopping_ = true;
            if (process_ != nullptr) {
                process_->terminate();
            }
        }
        free_.put(end_of_video);  // wakes a reader waiting for a slot
        if (thread_.joinable()) {
            thread_.join();
        }
    }

private:

    // The reading thread: runs each FFmpeg command in turn (hardware decoding
    // first) until one succeeds. What fails here is the pass's input
    // (VshipInputError).
    void run() {
        try {
            for (std::size_t attempt = 0; attempt < commands_.size(); ++attempt) {
                std::tuple<long long, int, std::string> decoded;
                try {
                    decoded = decode(commands_[attempt]);
                } catch (...) {
                    finish_feed();  // a failed feeding is the cause of what FFmpeg then did
                    throw;
                }
                if (stopping_) {
                    return;
                }
                finish_feed();
                const auto& [frames, code, errors] = decoded;
                if (code == 0) {
                    filled_.put({end_of_video, nullptr});
                    return;
                }
                if (frames == 0 && attempt + 1 < commands_.size()) {
                    // Hardware decoding refused this stream: decode it in software.
                    if (on_software_) {
                        on_software_();
                    }
                    continue;
                }
                logger.error("Vship: FFmpeg failed while decoding the " + label_ + " (exit code " +
                             exit_code_for_log(code) + ")");
                throw VshipUnavailableError("FFmpeg failed while decoding the " + label_ + " for Vship" +
                                            (errors.empty() ? "." : ": " + errors));
            }
        } catch (const VshipInputError&) {  // handed to the scoring thread, never lost
            filled_.put({end_of_video, std::current_exception()});
        } catch (const VideoSizeChanged&) {  // the pass is made again, the video scaled first
            filled_.put({end_of_video, std::current_exception()});
        } catch (const FilmGrainRefusal&) {  // final, not an input to read again
            filled_.put({end_of_video, std::current_exception()});
        } catch (const Cancelled&) {
            filled_.put({end_of_video, std::current_exception()});
        } catch (const std::exception& error) {
            filled_.put({end_of_video, std::make_exception_ptr(VshipInputError(error.what()))});
        } catch (...) {
            filled_.put({end_of_video, std::current_exception()});
        }
    }

    // Once FFmpeg has ended, unless the stream is closing (the feeding is then
    // let go as the feed is destroyed): waits for the feeding of the video's
    // pictures, if FFmpeg had one. Throws FilmGrainRefusal if it failed.
    void finish_feed() {
        if (feed_ && !stopping_) {
            feed_->finish();
        }
    }

    // Runs one FFmpeg command into the ring: the frames it gave, its exit
    // code, and the end of its error output.
    std::tuple<long long, int, std::string> decode(const std::vector<std::string>& command) {
        platform::ProcessOptions options;
        options.output_pipe_bytes = platform::frame_pipe_bytes;
        // FFmpeg rebuilding its filters partway (the video's size changed:
        // size_changes.h) stops the reading: what it sends after is not what
        // the pass scores.
        const auto rebuilt = std::make_shared<FilterRebuild>();
        options.on_error_line = rebuild_watcher(rebuilt);
        std::optional<platform::ChildProcess> process;
        try {
            process.emplace(platform::ChildProcess::start(command, options));
        } catch (const platform::ProcessError& error) {
            throw VshipUnavailableError("Could not start FFmpeg for Vship: " + std::string(error.what()));
        }
        {
            const std::lock_guard lock(process_mutex_);
            process_ = &*process;
            if (stopping_) {
                process->terminate();
            }
        }
        long long frames = 0;
        const bool y4m = std::find(command.begin(), command.end(), "yuv4mpegpipe") != command.end();
        std::optional<std::string> cut;  // how much came of a frame FFmpeg ended partway through
        std::exception_ptr failure;
        try {
            bool reading = !y4m || y4m_header(*process);  // no header: FFmpeg wrote nothing, its code says why
            while (reading && !stopping_ && !*rebuilt) {
                const int slot = free_.get();
                if (slot == end_of_video) {
                    break;
                }
                if (y4m && !y4m_frame(*process, cut)) {
                    free_.put(slot);
                    break;
                }
                const std::size_t received = fill(*process, slot);
                if (received == frame_bytes_) {
                    filled_.put({slot, nullptr});
                    ++frames;
                    continue;
                }
                free_.put(slot);
                if (received > 0 || y4m) {  // a "FRAME" line with no frame after it
                    cut = std::to_string(received) + " of its " + std::to_string(frame_bytes_) + " bytes";
                }
                reading = false;
            }
        } catch (...) {
            failure = std::current_exception();
            process->terminate();
        }
        if (*rebuilt) {
            process->terminate();
        }
        // An FFmpeg that ended partway through a frame has closed its output.
        // It is given a while to exit by itself, so that the exit code kept
        // is its own, but not for ever: it could still be running.
        bool still_running = false;
        if (cut && !failure && !process->wait_for(partial_frame_exit_wait)) {
            still_running = true;
            process->terminate();
        }
        const int code = process->wait();
        // The end of FFmpeg's error output, as the Python app kept it.
        std::string errors = error_lines_of(process->standard_error());
        if (errors.size() > 2000) {
            errors.erase(0, errors.size() - 2000);
        }
        {
            const std::lock_guard lock(process_mutex_);
            process_ = nullptr;
        }
        if (*rebuilt) {  // every line read: standard_error waited for the output's end
            throw VideoSizeChanged(video_, rebuilt->size());
        }
        if (failure) {
            std::rethrow_exception(failure);
        }
        errors = std::string(python_strip(replace_invalid_utf8(errors)));
        if (cut) {
            log_partial_frame(command, frames, *cut, still_running, code, process->output_error(), errors);
            throw VshipInputError("FFmpeg ended partway through a " + label_ + " frame.");
        }
        // Reading failing between two frames looks like the video's end.
        if (const int read_error = process->output_error(); read_error != 0 && !stopping_) {
            throw VshipInputError("Reading FFmpeg's " + label_ + " frames failed (system error " +
                                  std::to_string(read_error) + ").");
        }
        return {frames, code, errors};
    }

    // Logs what is known of an FFmpeg that ended partway through a frame.
    // The pass's own message stays the one the window has a translation for.
    void log_partial_frame(const std::vector<std::string>& command, long long frames, const std::string& cut,
                           bool still_running, int code, int output_error, const std::string& errors) const {
        const bool hardware = std::find(command.begin(), command.end(), "-hwaccel") != command.end();
        const std::string ended =
            still_running ? "still running " + std::to_string(partial_frame_exit_wait.count()) + " s later, so ended"
                          : "exit code " + exit_code_for_log(code);
        const std::string output = output_error == 0 ? "FFmpeg closed its output"
                                                     : "reading its output failed (system error " +
                                                           std::to_string(output_error) + ")";
        logger.error("Vship: FFmpeg ended partway through the " + label_ + "'s frame " + std::to_string(frames) +
                     " (" + cut + "), decoding " + (hardware ? "on the GPU" : "in software") + "; " + output +
                     "; " + ended + (errors.empty() ? "" : "; FFmpeg said: " + errors));
    }

    // Reads a YUV4MPEG stream's first line; false if there is no stream.
    bool y4m_header(platform::ChildProcess& process) {
        std::string line;
        std::uint8_t byte = 0;
        while (process.read(&byte, 1) == 1) {
            if (byte == '\n') {
                if (!line.starts_with("YUV4MPEG2 ")) {
                    break;
                }
                return true;
            }
            line += static_cast<char>(byte);
            if (line.size() > 1024) {
                break;
            }
        }
        if (!line.empty()) {
            throw VshipUnavailableError("FFmpeg's " + label_ + " frames are not a YUV4MPEG stream.");
        }
        return false;
    }

    // Reads the "FRAME" line before a frame; false at the stream's end, with
    // `cut` set if FFmpeg ended partway through the line.
    bool y4m_frame(platform::ChildProcess& process, std::optional<std::string>& cut) {
        std::array<std::uint8_t, y4m_frame_marker.size()> marker{};
        const std::size_t received = process.read_full(marker.data(), marker.size());
        if (received == 0) {
            return false;
        }
        if (received < marker.size()) {
            cut = std::to_string(received) + " of the " + std::to_string(marker.size()) + " bytes of its FRAME line";
            return false;
        }
        if (std::memcmp(marker.data(), y4m_frame_marker.data(), marker.size()) != 0) {
            throw VshipUnavailableError("FFmpeg's " + label_ + " frames are not where they were expected.");
        }
        return true;
    }

    // Reads one frame into `slot`, straight into its pinned memory, and
    // returns the number of bytes read. A frame sent as NV12 or P010 has its
    // luma read straight into the slot, and its U and V pairs into staging
    // memory, from which they are split into the slot's U and V planes.
    std::size_t fill(platform::ChildProcess& process, int slot) {
        std::uint8_t* frame = buffers_[static_cast<std::size_t>(slot)]->data();
        if (!split_) {
            return process.read_full(frame, frame_bytes_);
        }
        const std::size_t received = process.read_full(frame, split_->luma);
        if (received < split_->luma) {
            return received;
        }
        const std::size_t chroma = process.read_full(staging_.data(), staging_.size());
        if (chroma == staging_.size()) {
            std::uint8_t* u = frame + split_->luma;
            std::uint8_t* v = u + split_->plane;
            const std::uint8_t* pair = staging_.data();
            if (split_->wide) {
                for (std::size_t at = 0; at < split_->plane; at += 2, pair += 4) {
                    u[at] = pair[0];
                    u[at + 1] = pair[1];
                    v[at] = pair[2];
                    v[at + 1] = pair[3];
                }
            } else {
                for (std::size_t at = 0; at < split_->plane; ++at, pair += 2) {
                    u[at] = pair[0];
                    v[at] = pair[1];
                }
            }
        }
        return received + chroma;
    }

    std::size_t frame_bytes_;
    std::vector<std::vector<std::string>> commands_;
    std::filesystem::path video_;
    std::string label_;
    std::optional<InterleavedChroma> split_;
    std::function<void()> on_software_;
    std::vector<std::uint8_t> staging_;
    std::atomic<bool> stopping_{false};
    std::mutex process_mutex_;
    platform::ChildProcess* process_ = nullptr;  // the FFmpeg running, if one is
    std::unique_ptr<PictureFeed> feed_;          // the feeding of FFmpeg's input, if any
};

// One video decoded in this process by the GPU's decoder or the software
// decoder (gpu_frames.h), feeding a ring as FrameStream does (the Python
// app's _NativeFrameStream): each picture FFmpeg's chain would send goes
// straight into a free slot, copied there by the GPU from NVIDIA's decoder,
// vvdec-vulkan and AMD's handing over (into Vship's GPU memory where it can
// take them, DeviceSlots, else into pinned memory), or by the CPU from the
// others. FFmpeg's chain numbers
// the frames, keeps every `step`-th, and its trim those `range` decodes
// (the pictures before them passed over undownloaded). A decoding failure
// after the start is thrown from next() as GpuDecodeFailedError, and the
// pass is then made again without decoding here (remade_vship_pass).
class NativeFrameStream : public FrameRing {
public:
    // `range`: this video's own frames (video_frames: moved by `lead`, how far
    // its numbers are from the reference's), whose every `step`-th frame of
    // the reference's numbering is kept.
    // With `device`, the decoder's DeviceSlots: the ring's frames are there,
    // not in pinned memory.
    NativeFrameStream(const VshipLibrary& library, std::size_t frame_bytes, std::unique_ptr<GpuFrameStream> decoder,
                      std::unique_ptr<DeviceSlots> device, int step, const FrameRange& range, long long lead,
                      int gpu_id)
        : FrameRing(library, frame_bytes, gpu_id, device == nullptr),
          decoder_(std::move(decoder)),
          device_(std::move(device)),
          frame_bytes_(frame_bytes),
          step_(step),
          range_(range),
          lead_(lead) {}

    ~NativeFrameStream() override { close(); }

    Planes planes(const VshipImageFormat& format, const std::array<std::size_t, 3>& sizes) const override {
        return device_ ? device_->planes() : FrameRing::planes(format, sizes);
    }

    bool on_device() const override { return device_ != nullptr; }

    void start() override {
        // vvdec-vulkan copies each picture on the GPU straight into Vship's
        // memory, which it must import first: before it starts decoding, so
        // that a buffer it cannot take starts nothing. It has no other way to
        // hand its pictures out, so the pass is then made again with the
        // app's VVdeC on the CPU (GpuDecodeFailedError).
        if (decoder_->backend() == vvdec_decoder && !device_) {
            for (const std::unique_ptr<PinnedBuffer>& buffer : buffers_) {
                if (!buffer->importable() || !decoder_->pin(buffer->data(), buffer->capacity())) {
                    throw GpuDecodeFailedError("vvdec-vulkan could not import Vship's frame memory",
                                               std::string(vvdec_decoder));
                }
                pinned_.push_back(buffer->data());
            }
            logger.info("Vship: " + std::to_string(pinned_.size()) +
                        " frame buffers imported by vvdec-vulkan, which copies the pictures into them on the GPU");
        }
        decoder_->start();
        // NVIDIA's decoder copies each picture with the GPU: straight into
        // Vship's memory once CUDA has page-locked it too; else CUDA stages
        // the copy itself.
        if (gpu_decoder(decoder_->backend()).cuda_copies && !device_) {
            for (const std::unique_ptr<PinnedBuffer>& buffer : buffers_) {
                if (decoder_->pin(buffer->data(), frame_bytes_)) {
                    pinned_.push_back(buffer->data());
                }
            }
            logger.info("Vship: " + std::to_string(pinned_.size()) + " of " + std::to_string(buffers_.size()) +
                        " frame buffers page-locked for NVIDIA's decoder");
        }
        thread_ = std::thread([this] { run(); });
    }

    void close() override {
        stopping_ = true;
        stop_.cancel();  // ends the decoder's wait for its next picture
        free_.put(end_of_video);  // wakes a copier waiting for a slot
        if (thread_.joinable()) {
            thread_.join();
        }
        for (void* host : pinned_) {
            decoder_->unpin(host);
        }
        pinned_.clear();
        if (device_) {
            device_->unimport();
        }
        decoder_->close();
    }

private:
    // What FFmpeg's chain does with a decoded picture.
    enum class Taken { piped, skipped, ended };

    // The selection of the picture numbered `at` in the whole video
    // (range_.decode_start, less the lead, is a multiple of the step, so the
    // picked frames are a run over the whole video's).
    Taken select(long long at) const {
        if (range_.decode_end && at >= *range_.decode_end) {
            return Taken::ended;
        }
        return (at - lead_) % step_ == 0 ? Taken::piped : Taken::skipped;
    }

    // The copying thread: copies each selected picture into a free slot.
    void run() {
        try {
            if (range_.decode_start > 0 && !decoder_->skip(range_.decode_start, stop_)) {
                filled_.put({end_of_video, nullptr});
                return;
            }
            long long number = range_.decode_start;  // each decoded picture's number, as FFmpeg's chain numbers it
            while (!stopping_) {
                const std::optional<GpuFrameStream::Picture> picture = decoder_->next(stop_);
                if (!picture) {
                    break;  // the end, checked
                }
                const Taken taken = select(number++);
                if (taken == Taken::ended) {
                    decoder_->release(picture->slot);  // the output ends here
                    break;
                }
                if (taken == Taken::skipped) {
                    decoder_->release(picture->slot);
                    continue;
                }
                const int slot = free_.get();
                if (slot == end_of_video) {
                    decoder_->release(picture->slot);
                    return;
                }
                try {
                    if (device_) {
                        device_->copy(picture->slot, slot);
                    } else {
                        decoder_->download(picture->slot, buffers_[static_cast<std::size_t>(slot)]->data());
                    }
                } catch (...) {
                    decoder_->release(picture->slot);
                    throw;
                }
                decoder_->release(picture->slot);
                filled_.put({slot, nullptr});
            }
            filled_.put({end_of_video, nullptr});
        } catch (...) {  // handed to the scoring thread, never lost
            filled_.put({end_of_video, std::current_exception()});
        }
    }

    std::unique_ptr<GpuFrameStream> decoder_;
    std::unique_ptr<DeviceSlots> device_;  // after decoder_: freed first, as it holds it
    std::size_t frame_bytes_;
    std::vector<void*> pinned_;  // the buffers CUDA page-locked or vvdec-vulkan imported, unpinned before the decoder closes
    int step_;
    FrameRange range_;
    long long lead_ = 0;
    std::atomic<bool> stopping_{false};
    CancelToken stop_;  // set by close()
};

// ------------------------------------------------------------------- lanes

// Each frame's score, by frame index, as the lanes finish them out of
// order. Kept in chunks, so that a long video's scores never move under a
// lane writing one; the feeding thread adds a chunk before any lane is given
// an index in it.
class ScoreArray {
public:
    void reserve(long long index) {
        const std::lock_guard lock(mutex_);
        while (static_cast<std::size_t>(index) >= chunks_.size() * chunk) {
            chunks_.push_back(std::make_unique<std::array<double, chunk>>());
            chunks_.back()->fill(std::nan(""));
        }
    }

    void set(long long index, double value) {
        const std::lock_guard lock(mutex_);
        (*chunks_[static_cast<std::size_t>(index) / chunk])[static_cast<std::size_t>(index) % chunk] = value;
    }

    // The first `count` scores, as 32-bit floats.
    std::vector<float> values(long long count) const {
        const std::lock_guard lock(mutex_);
        std::vector<float> found;
        found.reserve(static_cast<std::size_t>(count));
        for (std::size_t index = 0; index < static_cast<std::size_t>(count); ++index) {
            found.push_back(static_cast<float>((*chunks_[index / chunk])[index % chunk]));
        }
        return found;
    }

private:
    static constexpr std::size_t chunk = 8192;
    mutable std::mutex mutex_;
    std::vector<std::unique_ptr<std::array<double, chunk>>> chunks_;
};

// A frame pair handed to a lane: its index, and the two streams' slots.
struct LaneJob {
    long long index = 0;
    int source_slot = 0;
    int distorted_slot = 0;
};

// What a lane scores with: Vship's library and GPU, each video's colour
// space, the planes and strides of the streams' ring slots, whom to tell
// once it is done with a pair, and the pass's abort flag.
struct LaneSetup {
    const VshipLibrary& library;
    const VshipDevice& device;
    vship_api::Colorspace source;
    vship_api::Colorspace distorted;
    const Planes& source_planes;
    const Planes& distorted_planes;
    std::array<std::int64_t, 3> source_strides;
    std::array<std::int64_t, 3> distorted_strides;
    int on_device;  // bit 0 / bit 1: the source's / the test video's planes are in Vship's GPU memory
    std::function<void(long long)> finished;  // given a pair's index
    const std::atomic<bool>& abort;
};

// One Vship handler on a thread of its own, scoring the pairs it is given.
// A lane whose handler fails keeps handing its pairs back unscored, so that
// the other metrics can finish.
class Lane {
public:
    explicit Lane(LaneSetup setup) : setup_(std::move(setup)) {}
    // Each kind of lane stops and joins its thread as it is destroyed: the
    // thread runs that kind's run().
    virtual ~Lane() = default;
    Lane(const Lane&) = delete;
    Lane& operator=(const Lane&) = delete;

    void start() {
        thread_ = std::thread([this] { run(); });
    }

    // Hands the lane a pair to score.
    void give(const LaneJob& job) { jobs_.put(job); }

    // Tells the lane to stop after the pairs already given.
    void stop() { jobs_.put(std::nullopt); }

    void join() {
        if (thread_.joinable()) {
            thread_.join();
        }
    }

    // The handler's failure, if it failed.
    std::exception_ptr error() const {
        const std::lock_guard lock(error_mutex_);
        return error_;
    }

protected:
    void fail(std::exception_ptr error) {
        const std::lock_guard lock(error_mutex_);
        error_ = std::move(error);
    }

    // The pair's planes, in the order Vship reads them.
    const std::uint8_t* const* source_planes(const LaneJob& job) const {
        return setup_.source_planes[static_cast<std::size_t>(job.source_slot)].data();
    }
    const std::uint8_t* const* distorted_planes(const LaneJob& job) const {
        return setup_.distorted_planes[static_cast<std::size_t>(job.distorted_slot)].data();
    }

    // Scores the pair into `score` with the handler: Vship's error code.
    int compute_pair(void* handler, void* score, const LaneJob& job) const {
        const VshipLibrary& library = setup_.library;
        if (setup_.on_device != 0) {
            return library.compute_handler_from_device(handler, score, source_planes(job), distorted_planes(job),
                                                       setup_.source_strides.data(),
                                                       setup_.distorted_strides.data(), setup_.on_device);
        }
        return library.compute_handler(handler, score, source_planes(job), distorted_planes(job),
                                       setup_.source_strides.data(), setup_.distorted_strides.data());
    }

    virtual void run() = 0;

    const LaneSetup setup_;
    Channel<std::optional<LaneJob>> jobs_;

private:
    mutable std::mutex error_mutex_;
    std::exception_ptr error_;
    std::thread thread_;
};

// One of SSIMULACRA2's or Butteraugli's handlers (the Python app's
// _MetricLane). Frame pairs are dealt to a metric's lanes in turn; each lane
// writes its score by frame index, so the order they finish in does not
// matter.
class MetricLane : public Lane {
public:
    MetricLane(LaneSetup setup, std::string key, ScoreArray& scores)
        : Lane(std::move(setup)), key_(std::move(key)), scores_(scores) {}

    ~MetricLane() override {
        stop();
        join();
    }

    const std::string& key() const { return key_; }

private:
    void run() override {
        void* handler = nullptr;
        try {
            handler = make_handler();
        } catch (...) {
            fail(std::current_exception());
        }
        while (true) {
            const std::optional<LaneJob> job = jobs_.get();
            if (!job || setup_.abort) {
                break;
            }
            if (!error()) {
                try {
                    scores_.set(job->index, compute(handler, *job));
                } catch (...) {
                    fail(std::current_exception());
                }
            }
            setup_.finished(job->index);
        }
        if (handler != nullptr) {
            setup_.library.free_handler(handler);
        }
    }

    // A Vship handler for SSIMULACRA2 or Butteraugli.
    void* make_handler() {
        void* handler = nullptr;
        int error = 0;
        if (key_ == "ssimulacra2") {
            vship_api::InitSsimulacra2 init;
            init.src_colorspace = setup_.source;
            init.dis_colorspace = setup_.distorted;
            init.gpu_id = setup_.device.gpu_id;
            error = setup_.library.init_handler(&handler, &init);
        } else {
            // Vship's defaults (doc/BUTTERAUGLI.md): the 2-norm, reported
            // beside the 3-norm the app shows, for a 203-nit display.
            vship_api::InitButteraugli init;
            init.src_colorspace = setup_.source;
            init.dis_colorspace = setup_.distorted;
            init.Qnorm = 2;
            init.intensity_multiplier = 203.0f;
            init.gpu_id = setup_.device.gpu_id;
            error = setup_.library.init_handler(&handler, &init);
        }
        if (error != 0) {
            throw VshipUnavailableError("Could not initialize Vship " + key_ + ": " +
                                        setup_.library.message(std::nullopt));
        }
        return handler;
    }

    // Scores one frame pair with the handler.
    double compute(void* handler, const LaneJob& job) {
        const VshipLibrary& library = setup_.library;
        const std::string label = key_ == "ssimulacra2" ? "SSIMULACRA2" : "Butteraugli";
        double value = 0.0;
        int error = 0;
        if (key_ == "ssimulacra2") {
            vship_api::ScoreSsimulacra2 score;
            error = compute_pair(handler, &score, job);
            value = score.score;
        } else {
            vship_api::ScoreButteraugli score;  // dstp nullptr: no distortion map
            error = compute_pair(handler, &score, job);
            value = score.norm3;
        }
        if (error != 0) {
            throw VshipUnavailableError("Vship " + label + " failed: " + library.handler_error(handler, error));
        }
        if (!std::isfinite(value)) {
            throw VshipUnavailableError("Vship " + label + " returned a non-finite value.");
        }
        return value;
    }

    std::string key_;
    ScoreArray& scores_;
};

// CVVDP's one handler, fed every frame pair in order (the Python app's
// _CvvdpLane). CVVDP judges each frame together with the ones before it, so
// its pairs cannot be dealt in turn to two handlers. Its score is reset at
// each new second of video, which gives each second's JOD (the timeline),
// and the whole video's JOD is pooled from those seconds
// (pool_cvvdp_windows).
class CvvdpLane : public Lane {
public:
    // `first_frame`: the first pair's frame in the whole video (a ranged
    // run's decode_start): its seconds are the whole video's.
    CvvdpLane(LaneSetup setup, CvvdpSettings settings, double fps, long long first_frame)
        : Lane(std::move(setup)), settings_(std::move(settings)), fps_(fps), first_frame_(first_frame) {}

    ~CvvdpLane() override {
        stop();
        join();
    }

    // Each second scored, once the lane has stopped.
    const std::vector<CvvdpWindow>& windows() const { return windows_; }

private:
    void run() override {
        void* handler = nullptr;
        try {
            handler = make_handler();
        } catch (...) {
            fail(std::current_exception());
        }
        long long start = 0;
        long long count = 0;
        long long second = 0;
        double jod = std::nan("");
        while (true) {
            const std::optional<LaneJob> job = jobs_.get();
            if (!job || setup_.abort) {
                break;
            }
            if (!error()) {
                try {
                    const long long frame = first_frame_ + job->index;
                    const long long this_second = second_of_frame(frame, fps_);
                    if (count == 0) {
                        start = frame;
                    } else if (this_second != second) {
                        windows_.push_back({start, count, jod});
                        reset(handler);
                        start = frame;
                        count = 0;
                    }
                    second = this_second;
                    jod = compute(handler, *job);
                    ++count;
                } catch (...) {
                    fail(std::current_exception());
                }
            }
            setup_.finished(job->index);
        }
        if (!error() && count != 0) {
            windows_.push_back({start, count, jod});
        }
        if (handler != nullptr) {
            setup_.library.free_handler(handler);
        }
    }

    // A Vship handler for CVVDP, with the display model and the frame rate.
    void* make_handler() {
        if (!(std::isfinite(fps_) && fps_ > 0)) {
            // CVVDP models how the eye integrates over time, so the frame
            // rate is part of the score, and must not be quietly replaced by
            // a guess.
            throw VshipUnavailableError("CVVDP needs the video's frame rate, and none was found (it was read as " +
                                        format_general(fps_) + " fps).");
        }
        // The display as JSON text, which Vship reads itself when it starts
        // with "{". Not a file: Vship opens one with a narrow-character path,
        // which fails for a Windows user name outside the ANSI code page.
        const std::string config = vship_display_json(settings_.display);
        vship_api::InitCvvdp init;
        init.src_colorspace = setup_.source;
        init.dis_colorspace = setup_.distorted;
        init.fps = static_cast<float>(fps_);
        init.resizeToDisplay = settings_.resize_to_display;
        init.model_key_cstr = vship_model_key;
        init.model_config_json_cstr = config.c_str();
        init.gpu_id = setup_.device.gpu_id;
        void* handler = nullptr;
        if (setup_.library.init_handler(&handler, &init) != 0) {
            throw VshipUnavailableError("Could not initialize Vship CVVDP: " + setup_.library.message(std::nullopt));
        }
        return handler;
    }

    // Scores the next frame pair: the JOD of the frames since the last reset.
    double compute(void* handler, const LaneJob& job) {
        const VshipLibrary& library = setup_.library;
        vship_api::ScoreCvvdp score;  // dstp nullptr: no distortion map
        const int error = compute_pair(handler, &score, job);
        if (error != 0) {
            throw VshipUnavailableError("Vship CVVDP failed: " + library.handler_error(handler, error));
        }
        if (!std::isfinite(score.score)) {
            throw VshipUnavailableError("Vship CVVDP returned a non-finite value.");
        }
        return score.score;
    }

    // Starts a new second: clears the score's sum, not the handler's history.
    void reset(void* handler) {
        if (const int error = setup_.library.reset_score(handler); error != 0) {
            throw VshipUnavailableError("Vship CVVDP failed: " + setup_.library.handler_error(handler, error));
        }
    }

    CvvdpSettings settings_;
    double fps_;
    long long first_frame_;
    std::vector<CvvdpWindow> windows_;
};

// A pass's frame rate for its progress reports, timed from its first frame
// pair rather than from the pass's start (FFmpeg opening both videos, the
// first 4K frames, Vship's handlers set up), which says nothing about its
// speed. The rate is in the video's frames, as the progress is: with frame
// subsampling, each pair covers `step` frames.
class PassRate {
public:
    explicit PassRate(int step) : step_(step) {}

    double frames_per_second(long long pairs) {
        const auto now = std::chrono::steady_clock::now();
        if (!first_at_) {
            first_at_ = now;
            first_pairs_ = pairs;
            return 0.0;
        }
        const double span = std::chrono::duration<double>(now - *first_at_).count();
        return span >= warmup_seconds ? static_cast<double>(pairs - first_pairs_) * step_ / span : 0.0;
    }

private:
    static constexpr double warmup_seconds = 0.5;
    int step_;
    std::optional<std::chrono::steady_clock::time_point> first_at_;
    long long first_pairs_ = 0;
};

// ------------------------------------------------------------------- a pass

// How one video of a pass is decoded and handed to Vship.
struct VideoPlan {
    VideoInfo info;
    std::optional<CropBox> crop;
    std::string side;   // "source" or "distorted"
    std::string label;  // "reference" or "test video", for messages
    std::optional<std::string> hwaccel;  // how FFmpeg decodes it; nothing for software
    std::optional<std::pair<VshipImageFormat, std::string>> passthrough;
    VshipImageFormat image;
    std::pair<int, int> size;  // the size it is compared at
    vship_api::Colorspace colour;
    VshipImageFormat::Layout layout;
};

// What a pass is given, beside the request: its metrics, the GPU, the
// black-bar crops, each video's decoder, and whether it runs on stock Vship
// 5.1.2 (the fallback after Vship-fast failed) rather than Vship-fast.
struct PassPlan {
    std::vector<std::string> keys;
    VshipDevice device;
    std::optional<CropBox> source_crop;
    std::optional<CropBox> distorted_crop;
    HardwareDecoding decoding;
    VshipBuild build = VshipBuild::fast;
};

// One pass of Vship's metrics over a pair of videos (the Python app's
// _VshipPass): both videos are decoded once, their frames paired, and each
// pair handed to every metric's lanes and then given back to its decoder. A
// pair's two slots are counted: a slot goes back to its stream once the
// pairing and every metric are done with it.
class VshipPass {
public:
    // `native` decodes a video in this process where a decoder of the app's
    // takes it.
    VshipPass(const PerceptualRequest& request, const PassPlan& plan, bool native, const ProgressCallback& on_progress,
              const StatusCallback& on_status, const CancelToken& cancel)
        : request_(request),
          plan_(plan),
          native_(native),
          on_progress_(on_progress),
          on_status_(on_status),
          cancel_(cancel),
          library_(vship_library(plan.build)),
          decode_(plan.decoding) {
        if (plan.keys.empty() || !std::all_of(plan.keys.begin(), plan.keys.end(), is_perceptual_metric)) {
            throw std::invalid_argument("A Vship pass scores SSIMULACRA2, Butteraugli and CVVDP only.");
        }
        validate_pair(request.source, request.distorted, request.options);
        cancel.throw_if_cancelled();
        plan_videos();
        step_ = request.step_of(plan.keys.front());
        for (const std::string& key : plan.keys) {
            if (request.step_of(key) != step_) {
                throw VshipUnavailableError("Perceptual metrics in one task must use the same frame coverage.");
            }
        }
        for (const std::string& key : plan.keys) {
            if (key == "cvvdp") {
                // The display as a saved score says it was scored on: its
                // identity's rounded values.
                cvvdp_ = CvvdpSettings::from_parameters(nlohmann::json(request.cvvdp.parameters()));
            } else {
                frame_keys_.push_back(key);
            }
        }
        if (cvvdp_ && step_ != 1) {
            throw VshipUnavailableError("CVVDP scores every frame; it cannot be subsampled.");
        }
        // Both videos' frames are numbered at the test video's frame rate
        // (frame_sync.h) and both are kept to the same range's, so they keep
        // the same frames.
        numbering_rate_ = frame_rate(request.distorted);
        const VshipRanges ranges =
            vship_ranges(request.options, request.source, request.distorted, step_, cvvdp_.has_value());
        range_ = ranges.pass;
        cvvdp_range_ = ranges.cvvdp;
        const long long frames = pair_frames(request.options, request.source, request.distorted);
        expected_frames_ = std::max(1LL, std::min(frames, range_.decode_end.value_or(frames)) - range_.decode_start);
        total_units_ = std::max(1LL, (expected_frames_ + step_ - 1) / step_) * step_;
        for (const std::string& key : frame_keys_) {
            scores_.emplace(key, std::make_unique<ScoreArray>());
        }
    }

    // Makes the pass and returns its scores. A metric whose lanes fail is in
    // the output's failures while the others keep their scores; the pass
    // fails only when every metric does.
    PerceptualTaskOutput run() {
        const auto started = std::chrono::steady_clock::now();
        try {
            const PerceptualTaskOutput output = run_pass(started);
            close();
            return output;
        } catch (const Cancelled&) {
            close();
            throw;
        } catch (const ComparisonCutShortError&) {
            // A video cut short is the file's fault, not the GPU's: the CPU
            // would stop as short.
            close();
            throw;
        } catch (const GpuDecodeFailedError&) {
            close();  // made again with FFmpeg decoding (remade_vship_pass)
            throw;
        } catch (const SeekRefused&) {
            close();  // made again from the videos' start (remade_vship_pass)
            throw;
        } catch (const VideoSizeChanged&) {
            close();  // made again with the video scaled first (run_perceptual_task)
            throw;
        } catch (const FilmGrainRefusal&) {
            close();  // final: stock Vship 5.1.2 and the CPU would meet it alike
            throw;
        } catch (const VshipInputError& error) {
            logger.error("Vship pass (" + metric_labels(plan_.keys, ", ") + ") failed: " + error.what());
            // Made again the same way (remade_vship_pass), but not where a
            // metric's lane failed too: then the GPU may be what failed (a
            // reset ends FFmpeg's GPU decoding as well), and nothing is run
            // on it again.
            stop_lanes();
            const std::vector<std::pair<std::string, std::exception_ptr>> lanes = lane_errors();
            close();
            if (!lanes.empty()) {
                const std::string first = message_of(lanes.front().second);
                logger.error("Vship pass: " + lanes.front().first + " failed: " + first);
                throw VshipUnavailableError(first + " (and: " + error.what() + ")");
            }
            throw;
        } catch (const VshipUnavailableError& error) {
            logger.error("Vship pass (" + metric_labels(plan_.keys, ", ") + ") failed: " + error.what());
            close();
            throw;
        } catch (const std::exception& error) {
            logger.error("Vship pass (" + metric_labels(plan_.keys, ", ") + ") failed: " + error.what());
            close();
            throw VshipUnavailableError(std::string("Vship GPU calculation failed: ") + error.what());
        }
    }

private:
    // How each video is decoded, sized and laid out for Vship. Decoding
    // follows the run's GPU decode setting, per video and per codec;
    // hardware decoding is bit-exact, so it changes only the speed. A video
    // without chroma siting is read with the other's (shared_chroma_location),
    // one without colour tags with the other's, and one without a colour
    // matrix with the other's or the reference's guess (with_shared_colours).
    void plan_videos() {
        const auto [source_size, distorted_size] =
            vship_scaled_sizes(request_.source, request_.distorted, request_.options.scale_direction,
                               plan_.source_crop, plan_.distorted_crop);
        const auto [source_siting, distorted_siting] =
            shared_chroma_location(request_.source.chroma_location, request_.distorted.chroma_location);
        if (chroma_location_shared(request_.source.chroma_location, request_.distorted.chroma_location)) {
            logger.info("Vship: one video gives no chroma siting; both are read as " + source_siting);
        }
        const auto [source_read, distorted_read] = with_shared_colours(request_.source, request_.distorted);
        if (matrix_shared(request_.source, request_.distorted)) {
            logger.info("Vship: the videos are read with one colour matrix, " + source_read.color_space);
        }
        for (const bool source : {true, false}) {
            VideoPlan& video = videos_[source ? 0 : 1];
            video.info = source ? source_read : distorted_read;
            video.crop = source ? plan_.source_crop : plan_.distorted_crop;
            video.side = source ? "source" : "distorted";
            video.label = source ? "reference" : "test video";
            video.hwaccel = source ? plan_.decoding.source : plan_.decoding.distorted;
            video.size = source ? source_size : distorted_size;
            video.passthrough = passthrough_format(video.info, video.hwaccel);
            // NV12 only where FFmpeg does not scale the video: swscale scales
            // 8-bit 4:2:0 into NV12 otherwise than into the planes every other
            // decoding scales it into (other pictures, other scores). P010
            // comes out of it the same as planes.
            if (video.passthrough && video.passthrough->second == "nv12" &&
                (video.info.resample_via || content_size(video.info, video.crop) != video.size)) {
                video.passthrough.reset();
            }
            video.image = video.passthrough ? video.passthrough->first : vship_image_format(video.info);
            video.layout = video.image.frame_layout(video.size.first, video.size.second);
            VideoInfo described = video.info;
            described.chroma_location = source ? source_siting : distorted_siting;
            video.colour = vship_colorspace(described, video.image, video.size.first, video.size.second);
        }
    }

    PerceptualTaskOutput run_pass(std::chrono::steady_clock::time_point started) {
        // One at a time, so that if the test video's buffers cannot be
        // allocated, the source's stream is already kept and freed.
        for (const VideoPlan& video : videos_) {
            streams_.push_back(open_stream(video));
        }
        if (on_status_) {
            const std::lock_guard lock(decode_mutex_);
            on_status_(decoding_status("Vship GPU (" + plan_.device.name + "): calculating " +
                                           metric_labels(plan_.keys, ", "),
                                       decode_, StatusKind::step, "\xE2\x80\xA6"));
        }
        for (const std::unique_ptr<FrameRing>& stream : streams_) {
            stream->start();
        }
        start_lanes();
        PassRate rate(step_);
        const long long frames = feed_pairs(rate);
        stop_lanes();
        return finish(frames, rate, started);
    }

    // The lanes first: they read the pinned frames the streams own, so the
    // streams may only free that memory once no lane can touch it.
    void close() {
        abort_ = true;
        stop_lanes();
        lanes_.clear();
        cvvdp_lane_.reset();
        for (const std::unique_ptr<FrameRing>& stream : streams_) {
            stream->close();
        }
    }

    // The decoder of one video, when `backend`'s can give it in the layout
    // Vship is told: 8-bit planes, or P016's 16-bit samples as they are or
    // shifted to 10-bit (as FFmpeg converts full-range 10-bit), scaled where
    // it is to the size compared at with the comparison's filter. Nothing
    // when FFmpeg decodes the video.
    std::unique_ptr<GpuFrameStream> native_decoder(const VideoPlan& video, const std::string& backend) {
        static const std::map<std::string, int, std::less<>> shifts{
            {"yuv420p", 0}, {"yuv420p16le", 0}, {"yuv420p10le", 6}};
        std::string reason;  // why FFmpeg decodes it, for the log
        const auto shift = shifts.find(video.image.pixel_format);
        if (shift == shifts.end()) {
            reason = "Vship reads it as " + video.image.pixel_format;
        } else {
            try {
                const DecodePlan decode = plan_decode(video.info, video.crop, shift->second, false, video.size,
                                                      request_.options.scale_algorithm);
                if (decode.frame_bytes() != video.layout.frame_bytes) {
                    throw GpuDecodeUnavailableError("its frames would be " + std::to_string(decode.frame_bytes()) +
                                                    " bytes, not " + std::to_string(video.layout.frame_bytes));
                }
                // VVC on the GPU (vvdec-vulkan) where wanted (Settings' VVC decoder), its pictures copied there
                // into Vship's memory; not in a pass made again after a decoder failed (native_ off), and where it
                // cannot start, the app's VVdeC on the CPU, vvdec-vulkan then off for the run
                const VmafOptions& options = request_.options;
                if (backend == software_decoder && native_ &&
                    vship_build_on_vulkan(plan_.build) &&  // it copies into Vulkan's memory (NativeFrameStream)
                    vvdec_chosen(decode, vvdec_wanted(options.gpu_decode, options.vvc_on_gpu))) {
                    if (on_status_) {
                        on_status_({"VVC decoded on the GPU by vvdec-vulkan", StatusKind::vvdec_used});
                    }
                    try {
                        return open_decoder(video, decode, std::string(vvdec_decoder));
                    } catch (const GpuDecodeUnavailableError& error) {
                        logger.info("Vship: the " + video.label + " is not decoded by vvdec-vulkan (" + error.what() +
                                    ")");
                        turn_off_vvdec(error.what(), on_status_);
                    }
                }
                return open_decoder(video, decode, backend);
            } catch (const GpuDecodeUnavailableError& error) {
                reason = error.what();
            }
        }
        logger.info("Vship: the " + video.label + " is not decoded in the scoring process (" + reason + ")");
        return nullptr;
    }

    // A video's own frames of the range (moved by the leads) and how far they are moved.
    FrameRange own_range(const VideoPlan& video) const {
        return video.side == "source" ? source_frames(range_) : test_frames(range_);
    }
    long long own_lead(const VideoPlan& video) const { return video.side == "source" ? 0 : range_.test_shift(); }

    // `backend`'s decoder for the video, as plan_decode laid its frames out;
    // GpuDecodeUnavailableError where it cannot decode it.
    std::unique_ptr<GpuFrameStream> open_decoder(const VideoPlan& video, const DecodePlan& decode,
                                                 const std::string& backend) {
        // NVIDIA's decoder on CUDA's first GPU, where FFmpeg's -hwaccel cuda
        // decodes too: Vship's number is Vulkan's, a list in another order. On
        // HIP or CUDA it is theirs, which the other decoders do not number by.
        const int device = backend == nvidia_decoder || !vship_build_on_vulkan(plan_.build) ? 0 : plan_.device.gpu_id;
        // Asked first, because a stream the decoder refuses once the pass has
        // started (10-bit H.264, say) means making the whole pass again.
        const auto [supported, refusal] = decoder_supports(device, decode, backend);
        if (!supported) {
            throw GpuDecodeUnavailableError(refusal);
        }
        DecodePlan seeking = decode;
        plan_range_seek(seeking, video.info, own_range(video).decode_start, request_.environment.ffmpeg,
                        request_.environment.ffprobe, cancel_);
        read_near_range_ = read_near_range_ || seeking.seek.has_value();
        // AMD's decoder hands its pictures over on the GPU (can_hand_over: unscaled, not widened) where Vship can
        // take them in its GPU memory (DeviceSlots); NVIDIA's and vvdec-vulkan's always do.
        const bool handover = backend == amd_decoder && library_.device_input_malloc != nullptr &&
                              can_hand_over(seeking, backend);
        // Its ring then holds frames in GPU memory beside the decoder's own
        // pictures, and the decoder keeps fewer (device_decoder_pool).
        const bool to_device = !DeviceSlots::refusal_for(library_, video.image) &&
                               (backend == nvidia_decoder || backend == vvdec_decoder || handover);
        auto decoder = std::make_unique<GpuFrameStream>(video.info, seeking, device,
                                                        to_device ? device_decoder_pool : decoder_pool, backend,
                                                        request_.environment.ffmpeg, request_.environment.ffprobe,
                                                        handover);
        logger.info("Vship: the " + video.label + " is decoded by the " + backend + " decoder in the scoring process" +
                    (backend == software_decoder ? " (" + software_reason(video.info) + ")" : std::string()));
        return decoder;
    }

    // The video's ring in Vship's GPU memory, which its decoder copies its
    // pictures into on the GPU (DeviceSlots), where both can; else nothing,
    // and pinned memory as before. Logged either way for a decoder that
    // copies on the GPU.
    std::unique_ptr<DeviceSlots> device_slots(const VideoPlan& video, GpuFrameStream& decoder) {
        if (!decoder.copies_planes()) {
            return nullptr;  // the software decoder, Intel's, AMD's not handing over
        }
        std::string refusal;
        std::unique_ptr<DeviceSlots> device =
            DeviceSlots::open(library_, decoder, video.image, video.layout, plan_.device.gpu_id, refusal);
        if (device) {
            const std::string backend =
                decoder.backend() == vvdec_decoder ? std::string("vvdec-vulkan") : decoder.backend();
            logger.info("Vship: the " + video.label + "'s pictures are copied on the GPU by its decoder (" + backend +
                        ") into Vship's GPU memory");
        } else {
            logger.info("Vship: the " + video.label + "'s pictures go through system memory (" + refusal + ")");
        }
        return device;
    }

    // Why the software decoder decodes the video in the scoring process: for VVC, the app's VVdeC, as vvdec-vulkan
    // decodes it only where it is wanted and takes it (native_decoder); for any other codec, FFmpeg's GPU rules.
    std::string software_reason(const VideoInfo& info) const {
        if (ascii_lower(info.codec_name) != "vvc") {
            return software_decoding_reason(info, request_.options.gpu_decode);
        }
        if (!request_.options.gpu_decode) {
            return "VVdeC: GPU decoding is off";
        }
        if (!request_.options.vvc_on_gpu) {
            return "VVdeC: the VVC decoder chosen is the CPU's";
        }
        return "VVdeC: vvdec-vulkan does not decode it here";  // turned off, not bundled, or it does not take the video
    }

    // One video's frame stream: decoded in this process where it can be, by
    // the decoder FFmpeg would use, else by FFmpeg, as a video whose size
    // changes always is (its frames are scaled to one size first,
    // size_changes.h).
    std::unique_ptr<FrameRing> open_stream(const VideoPlan& video) {
        bool said = false;  // native_decoder logs which decoder the video has, or why none here
        // A video the app's decoder makes the pictures of (VVC, or grain only
        // it adds) stays with it when the pass is made again without decoding
        // here (the other video's decoder failed): FFmpeg would only be fed
        // the same decoder's pictures, through a pipe.
        const bool only_here = decoded_by_the_app(video.info);
        if ((native_ || only_here) && !video.info.scaled_to) {
            if (const std::optional<std::string> backend = decoder_here(video.hwaccel)) {
                said = true;
                if (std::unique_ptr<GpuFrameStream> decoder = native_decoder(video, *backend)) {
                    std::unique_ptr<DeviceSlots> device = device_slots(video, *decoder);
                    return std::make_unique<NativeFrameStream>(library_, video.layout.frame_bytes, std::move(decoder),
                                                               std::move(device), step_, own_range(video),
                                                               own_lead(video), plan_.device.gpu_id);
                }
            }
        }
        // A video only the app's decoder makes the pictures of (VML_FEED=all:
        // every one it takes) is fed to FFmpeg by it (grain_feed.h); the
        // feeding is made from the file's own details, not the colours the
        // other video lent it (with_shared_colours).
        const VideoInfo& file = video.side == "source" ? request_.source : request_.distorted;
        std::unique_ptr<PictureFeed> feed;
        if (fed_to_ffmpeg(file)) {
            feed = std::make_unique<PictureFeed>(file, request_.environment.ffmpeg, request_.environment.ffprobe,
                                                 cancel_);
            logger.info("Vship: the " + video.label + "'s pictures are decoded by the app and fed to FFmpeg");
        } else if (said) {
            logger.info("Vship: the " + video.label + " is decoded by FFmpeg");
        } else {
            logger.info("Vship: the " + video.label + " is decoded by FFmpeg " +
                        (video.hwaccel ? "on the GPU (-hwaccel " + *video.hwaccel + ")"
                                       : "in software (" +
                                             software_decoding_reason(video.info, request_.options.gpu_decode) +
                                             ")"));
        }
        std::optional<InterleavedChroma> split;
        if (video.passthrough) {
            split = InterleavedChroma{video.layout.plane_bytes[0], video.layout.plane_bytes[1], video.image.wide()};
        }
        const std::string pixel_format = video.passthrough ? video.passthrough->second : video.image.pixel_format;
        const std::string side = video.side;
        std::vector<std::vector<std::string>> commands = ffmpeg_commands(video, pixel_format, feed.get());
        return std::make_unique<FrameStream>(library_, video.layout.frame_bytes, std::move(commands), video.info.path,
                                             video.label, split,
                                             [this, side] { decoded_in_software(side); }, plan_.device.gpu_id,
                                             std::move(feed));
    }


    // The FFmpeg commands to try for one video, keeping every step-th frame,
    // cut to the range: with hardware decoding first if it has any,
    // then in software. The software retry sends the same layout as the
    // hardware attempt, because Vship's handlers are set up for one layout
    // per video. A `fed` video has one, its input the feed's (raw pictures:
    // nothing to decode on the GPU).
    std::vector<std::vector<std::string>> ffmpeg_commands(const VideoPlan& video, const std::string& pixel_format,
                                                          const PictureFeed* fed) {
        const std::optional<RangeSeek> seek =
            fed != nullptr ? std::nullopt
                           : ffmpeg_range_seek(video.info, own_range(video).decode_start, request_.environment.ffmpeg,
                                               request_.environment.ffprobe, cancel_);
        read_near_range_ = read_near_range_ || seek.has_value();
        std::vector<std::optional<std::string>> attempts{fed != nullptr ? std::nullopt : video.hwaccel};
        if (attempts.front()) {
            attempts.emplace_back(std::nullopt);
        }
        std::vector<std::vector<std::string>> commands;
        for (const std::optional<std::string>& accel : attempts) {
            std::string chain =
                vship_filter_chain(video.info, video.crop, video.size, pixel_format, step_,
                                   request_.options.scale_algorithm, accel, numbering_rate_,
                                   video.colour.colorFamily == 0 && video.colour.range == 1);
            if (const std::optional<std::string> trim = range_trim_filter(own_range(video), seek)) {
                chain = *trim + "," + chain;  // first: the frames counted as decoded, from the video's lead on
            }
            std::vector<std::string> command{request_.environment.ffmpeg, "-hide_banner", "-loglevel",
                                             watched_log_level, "-nostats", "-nostdin"};
            if (fed != nullptr) {
                append(command, fed->input_arguments());
            } else {
                const std::vector<std::string> decode = hwaccel_args(accel);
                append(command, decode);
                const std::vector<std::string> input = with_seek(video.info.decode_options(), seek);
                append(command, input);
                command.insert(command.end(), {as_stored, "-i", input_path(video.info.path)});
            }
            command.insert(command.end(), {"-map", "0:" + std::string(video_stream), "-an", "-sn", "-dn", "-vf", chain});
            command.insert(command.end(), {"-fps_mode", "passthrough"});
            const std::vector<std::string> piped = vship_piped_as(pixel_format);
            append(command, piped);
            commands.push_back(std::move(command));
        }
        return commands;
    }

    // Reports a video falling back to software decoding. The two videos'
    // threads can both fall back.
    void decoded_in_software(const std::string& side) {
        const std::lock_guard lock(decode_mutex_);
        (side == "source" ? decode_.source : decode_.distorted).reset();
        if (on_status_) {
            on_status_(decoding_status("GPU decode failed for the " +
                                           std::string(side == "distorted" ? "test video" : side) +
                                           ", decoding it in software",
                                       decode_, StatusKind::step, "\xE2\x80\xA6"));
        }
    }

    // Starts CVVDP's lane, if it is asked for, and each frame metric's lanes,
    // on the planes of the streams' buffers.
    void start_lanes() {
        const VideoPlan& source = videos_[0];
        const VideoPlan& distorted = videos_[1];
        source_planes_ = streams_.at(0)->planes(source.image, source.layout.plane_bytes);
        distorted_planes_ = streams_[1]->planes(distorted.image, distorted.layout.plane_bytes);
        const int on_device = (streams_[0]->on_device() ? 1 : 0) | (streams_[1]->on_device() ? 2 : 0);
        const auto setup = [&] {
            return LaneSetup{library_,
                             plan_.device,
                             source.colour,
                             distorted.colour,
                             source_planes_,
                             distorted_planes_,
                             source.layout.strides,
                             distorted.layout.strides,
                             on_device,
                             [this](long long index) { pair_done(index); },
                             abort_};
        };
        if (cvvdp_) {
            cvvdp_lane_ = std::make_unique<CvvdpLane>(setup(), *cvvdp_, request_.source.fps, range_.decode_start);
        }
        for (const std::string& key : frame_keys_) {
            for (std::size_t lane = 0; lane < lanes_per_metric; ++lane) {
                lanes_.push_back(std::make_unique<MetricLane>(setup(), key, *scores_.at(key)));
            }
        }
        for (Lane* lane : every_lane()) {
            lane->start();
        }
    }

    // CVVDP's lane, if it has one, then the frame metrics'.
    std::vector<Lane*> every_lane() const {
        std::vector<Lane*> found;
        if (cvvdp_lane_) {
            found.push_back(cvvdp_lane_.get());
        }
        for (const std::unique_ptr<MetricLane>& lane : lanes_) {
            found.push_back(lane.get());
        }
        return found;
    }

    void stop_lanes() {
        const std::vector<Lane*> lanes = every_lane();
        for (Lane* lane : lanes) {
            lane->stop();
        }
        for (Lane* lane : lanes) {
            lane->join();
        }
    }

    // Each failed metric's first error: the frame metrics', then CVVDP's.
    // One failed lane fails its metric, because the other lane's frames
    // alone would leave holes.
    std::vector<std::pair<std::string, std::exception_ptr>> lane_errors() const {
        std::vector<std::pair<std::string, std::exception_ptr>> errors;
        for (const std::string& key : frame_keys_) {
            for (const std::unique_ptr<MetricLane>& lane : lanes_) {
                if (lane->key() == key) {
                    if (std::exception_ptr error = lane->error()) {
                        errors.emplace_back(key, error);
                        break;
                    }
                }
            }
        }
        if (cvvdp_lane_) {
            if (std::exception_ptr error = cvvdp_lane_->error()) {
                errors.emplace_back("cvvdp", error);
            }
        }
        return errors;
    }

    // ------------------------------------------------------------ the slots

    void hold(std::size_t side, int slot) {
        const std::lock_guard lock(slots_mutex_);
        ++held_[side][slot];
    }

    // One holder of stream `side`'s `slot` is done with it; the last gives it
    // back to the stream.
    void drop(std::size_t side, int slot) {
        {
            const std::lock_guard lock(slots_mutex_);
            int& holders = held_[side][slot];
            if (--holders > 0) {
                return;
            }
            held_[side].erase(slot);
        }
        streams_[side]->release(slot);
    }

    // One metric is done with pair `index`; the last one drops its slots.
    void pair_done(long long index) {
        std::array<int, 3> entry{};
        {
            const std::lock_guard lock(slots_mutex_);
            std::array<int, 3>& pending = pending_.at(index);
            if (--pending[0] > 0) {
                return;
            }
            entry = pending;
            pending_.erase(index);
        }
        drop(0, entry[1]);
        drop(1, entry[2]);
    }

    // Stream `side`'s next frame's slot, held for the pairing, or
    // end_of_video.
    int next_frame(std::size_t side) {
        const int slot = streams_[side]->next(cancel_);
        if (slot != end_of_video) {
            hold(side, slot);
        }
        return slot;
    }

    // Hands pair `frame` to each metric's lanes, which hold its slots until
    // they are done with them.
    void give_pair(long long frame, int source_slot, int distorted_slot, PassRate& rate) {
        const auto metrics = static_cast<int>(plan_.keys.size());
        const std::vector<std::pair<std::string, std::exception_ptr>> errors = lane_errors();
        if (static_cast<int>(errors.size()) == metrics) {
            // Nothing left to score: stop now rather than decode the rest of
            // the video.
            std::rethrow_exception(errors.front().second);
        }
        // No abort here: a failed lane keeps handing its frames back, so the
        // ring never fills with slots nobody gives back.
        {
            const std::lock_guard lock(slots_mutex_);
            pending_[frame] = {metrics, source_slot, distorted_slot};
            ++held_[0][source_slot];
            ++held_[1][distorted_slot];
        }
        for (const std::string& key : frame_keys_) {
            scores_.at(key)->reserve(frame);
        }
        // Each frame metric's lanes are dealt pairs in turn; CVVDP's one
        // takes every pair.
        for (std::size_t metric = 0; metric < frame_keys_.size(); ++metric) {
            lanes_[metric * lanes_per_metric + static_cast<std::size_t>(frame) % lanes_per_metric]->give(
                {frame, source_slot, distorted_slot});
        }
        if (cvvdp_lane_) {
            cvvdp_lane_->give({frame, source_slot, distorted_slot});
        }
        report_progress(std::min((frame + 1) * step_, total_units_), rate.frames_per_second(frame + 1));
    }

    // Hands every pair to each metric's lanes: each test frame with the
    // source frame of the same number, as every metric pairs them
    // (frame_sync), until either video ends. Returns how many pairs.
    long long feed_pairs(PassRate& rate) {
        long long frame = 0;
        while (true) {
            const int distorted_slot = next_frame(1);
            if (distorted_slot == end_of_video) {
                break;
            }
            const int source_slot = next_frame(0);
            if (source_slot == end_of_video) {
                drop(1, distorted_slot);
                break;
            }
            try {
                give_pair(frame, source_slot, distorted_slot, rate);
                ++frame;
            } catch (...) {
                drop(1, distorted_slot);
                drop(0, source_slot);
                throw;
            }
            // The pairing is done with this pair; its metrics may still hold it.
            drop(1, distorted_slot);
            drop(0, source_slot);
        }
        return frame;
    }

    // Passes the pass's progress on, at most every tenth of a second besides
    // its first and last figures: the pairs come up to hundreds a second, and
    // each report crosses to the run's process (the Python app's job queue
    // thins them the same way).
    void report_progress(long long done, double fps) {
        if (!on_progress_) {
            return;
        }
        const auto now = std::chrono::steady_clock::now();
        if (last_report_ && done < total_units_ && now - *last_report_ < std::chrono::milliseconds(100)) {
            return;
        }
        last_report_ = now;
        on_progress_(done, total_units_, fps);
    }

    // ------------------------------------------------------------ results

    PerceptualTaskOutput finish(long long frames, PassRate& rate, std::chrono::steady_clock::time_point started) {
        if (frames == 0) {
            throw VshipUnavailableError("FFmpeg produced no frame pairs for Vship.");
        }
        if (const std::optional<std::string> short_run =
                short_of_its_videos(expected_frames_, frames * step_, range_.decode_start, request_.source.fps, step_,
                                    range_, compares_to_the_end(request_.options, request_.source, request_.distorted),
                                    request_.source, &request_.distorted, request_.environment.ffprobe, cancel_)) {
            // (Not once seeking is off: this pass is then the one from the start.)
            if (read_near_range_ && range_may_seek(range_.decode_start, frame_rate(request_.source))) {
                throw SeekRefused(*short_run);  // a video really cut short, or a seek short of its promise: to tell
            }
            throw ComparisonCutShortError(*short_run);
        }
        // A metric whose handler failed (out of GPU memory on a smaller card,
        // say) is reported on its own, and the others keep their scores.
        const std::vector<std::pair<std::string, std::exception_ptr>> errors = lane_errors();
        if (errors.size() == plan_.keys.size()) {
            std::rethrow_exception(errors.front().second);
        }
        PerceptualFailures failures;
        for (const auto& [key, error] : errors) {
            set_failure(failures, key, message_of(error));
        }
        PerceptualTaskOutput output;
        output.metrics = results(frames, failures);
        output.source_crop = videos_[0].crop;
        output.distorted_crop = videos_[1].crop;
        const auto [first, last] = pairs_in_range(frames);
        output.compared_frame_count = (last - first) * step_;
        output.failures = failures;
        const double elapsed =
            std::max(std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count(), 1e-6);
        logger.info("Vship pass (" + metric_labels(plan_.keys, ", ") + ") on " + plan_.device.name + ": " +
                    std::to_string(frames) + " frame pairs in " + format_fixed(elapsed, 1) + " s, " +
                    format_fixed(static_cast<double>(frames) / elapsed, 1) + " pairs/s");
        for (const auto& [key, error] : errors) {
            logger.error("Vship " + std::string(metric_definition(key).label) + " failed in its pass: " +
                         message_of(error));
        }
        if (on_progress_) {
            // A pass too short to time from its first frame is timed over its
            // whole length instead.
            const double fps = rate.frames_per_second(frames);
            on_progress_(frames * step_, frames * step_,
                         fps != 0.0 ? fps : static_cast<double>(frames * step_) / elapsed);
        }
        return output;
    }

    // Each metric's scores that did not fail: per frame, and CVVDP's per
    // second of video.
    MetricResultSet results(long long frames, const PerceptualFailures& failures) const {
        const VshipDevice& device = plan_.device;
        const auto [first, last] = pairs_in_range(frames);
        std::vector<int> frame_numbers;
        std::vector<double> times;
        for (long long index = first; index < last; ++index) {
            const auto number = static_cast<int>(range_.decode_start + index * step_);
            frame_numbers.push_back(number);
            times.push_back(static_cast<double>(number) / std::max(request_.source.fps, 1.0));
        }
        // How the frames reached Vship and how the videos' colour tags were
        // read, as the Python app records it (its values as JSON text).
        const std::map<std::string, std::string> parameters{
            {"gpu_backend", nlohmann::json(device.backend).dump()},
            {"gpu_name", nlohmann::json(device.name).dump()},
            {"input", nlohmann::json("ffmpeg frames (hardware-decoded NV12/P010 split into planes); "
                                     "native range/transfer and primaries")
                          .dump()},
            {"coverage_step", std::to_string(step_)},
            {"butteraugli_norm", nlohmann::json("3-norm").dump()},
            {"color_tags", nlohmann::json(score_identity::vship_colour_tags).dump()},
        };
        MetricResultSet found;
        for (const std::string& key : frame_keys_) {
            if (failure_of(failures, key) != nullptr) {
                continue;
            }
            MetricProvenance provenance{"Vship/" + key, build_name(), "gpu", score_id(key), parameters,
                                        build_stamp()};
            mark_range(provenance, range_);
            std::vector<float> values = scores_.at(key)->values(frames);
            values = std::vector<float>(values.begin() + first, values.begin() + last);
            found.add(FrameMetricResult{key, frame_numbers, times, std::move(values), std::move(provenance)});
        }
        if (cvvdp_lane_ && !cvvdp_lane_->error()) {
            found.add(cvvdp_result());
        }
        return found;
    }

    // The build that calculated the scores, as their provenance names it:
    // Vship-fast, or stock Vship with the version it says.
    std::string build_name() const {
        if (plan_.build == VshipBuild::fast) {
            return "Vship-fast " + plan_.device.version;
        }
        const vship_api::Version version = library_.get_version();
        const std::string api = plan_.build == VshipBuild::hip ? " HIP" : plan_.build == VshipBuild::cuda ? " CUDA" : "";
        return "Vship " + std::to_string(version.major) + "." + std::to_string(version.minor) + "." +
               std::to_string(version.minorMinor) + api;
    }

    // The id a score of `key` is saved under (score_identity.h): Vship-fast's,
    // or Vship 5.1's for stock Vship's builds.
    std::string score_id(const std::string& key) const {
        const bool vship51 = plan_.build != VshipBuild::fast;
        if (key == "cvvdp") {
            return std::string(vship51 ? score_identity::vship51_cvvdp : score_identity::cvvdp);
        }
        return vship51 ? score_identity::vship51_gpu(key) : score_identity::vship_gpu(key);
    }

    // The pairs (by their place, `frames` in all) whose frames are in range:
    // [first, last). A ranged run with CVVDP decodes frames before them for
    // its look back, and one after (frame_range's looks_around, for VMAF's
    // look ahead), which no Vship metric needs.
    std::pair<long long, long long> pairs_in_range(long long frames) const {
        const auto place_of = [this](long long frame) {
            return std::max(0LL, (frame - range_.decode_start + step_ - 1) / step_);  // the first pair at or after it
        };
        const long long first = std::min(frames, place_of(range_.start));
        const long long last = range_.end ? std::min(frames, place_of(*range_.end)) : frames;
        return {first, std::max(first, last)};
    }

    // CVVDP's score, with each second's JOD at the second's first frame. A
    // ranged run's seconds before the range (its warm-up) are left out, and
    // its score is pooled from its seconds' JODs as they are saved (float),
    // as a range cut from a saved result is pooled: the same score either
    // way. Its frames are saved with it (range_frames; a whole run's reach
    // in cvvdp_frames_reached).
    SequenceMetricResult cvvdp_result() const {
        const VshipDevice& device = plan_.device;
        std::vector<CvvdpWindow> windows;
        for (const CvvdpWindow& window : cvvdp_lane_->windows()) {
            if (window.first >= cvvdp_range_.start && (!cvvdp_range_.end || window.first < *cvvdp_range_.end)) {
                windows.push_back(window);
            }
        }
        if (!cvvdp_range_.whole()) {
            for (CvvdpWindow& window : windows) {
                window.jod = static_cast<float>(window.jod);
            }
        }
        SequenceMetricResult result;
        result.key = "cvvdp";
        result.score = windows.empty() ? std::nan("") : pool_cvvdp_windows(windows);
        result.provenance = {"Vship/cvvdp",
                             build_name(),
                             "gpu",
                             score_id("cvvdp"),
                             {{"gpu_backend", nlohmann::json(device.backend).dump()},
                              {"gpu_name", nlohmann::json(device.name).dump()},
                              {"display", cvvdp_->display.identity().dump()},
                              {"resize_to_display", nlohmann::json(cvvdp_->resize_to_display).dump()},
                              {"timeline", nlohmann::json("JOD of each second of video").dump()},
                              {"color_tags", nlohmann::json(score_identity::vship_colour_tags).dump()}},
                             build_stamp()};
        if (!windows.empty()) {
            // Where its run reached, which the length of its last second
            // needs: a ranged run's in its range_frames, a whole run's on its
            // own, for a range to be cut from it (metric_cache.cpp).
            const long long reached = windows.back().first + windows.back().frames;
            if (request_.options.compared_range().whole()) {
                result.provenance.parameters["cvvdp_frames_reached"] = nlohmann::json(reached).dump();
            } else {
                // A range's score, marked as one even where its nearest
                // seconds are the whole videos' ("frame 5 to the end" at 24
                // fps): a range's saved scores are only taken marked.
                mark_range(result.provenance, FrameRange{cvvdp_range_.start, reached, 0, std::nullopt}, reached);
            }
        }
        for (const CvvdpWindow& window : windows) {
            result.frame.push_back(static_cast<int>(window.first));
            result.time.push_back(static_cast<double>(static_cast<int>(window.first)) /
                                  std::max(request_.source.fps, 1.0));
            result.values.push_back(static_cast<float>(window.jod));
        }
        return result;
    }

    const PerceptualRequest& request_;
    const PassPlan& plan_;
    bool native_;
    const ProgressCallback& on_progress_;
    const StatusCallback& on_status_;
    const CancelToken& cancel_;
    const VshipLibrary& library_;
    std::array<VideoPlan, 2> videos_;
    int step_ = 1;
    std::vector<std::string> frame_keys_;  // the metrics scored per frame: all but CVVDP
    std::optional<CvvdpSettings> cvvdp_;   // with CVVDP, the display it models
    Rational numbering_rate_;
    // The frames compared and decoded; and CVVDP's, its whole seconds (of a
    // range of frames, the nearest: range_ then decodes both).
    FrameRange range_;
    FrameRange cvvdp_range_;
    long long expected_frames_ = 0;
    bool read_near_range_ = false;  // a video of the pass starts near the range, not at its start
    long long total_units_ = 1;
    std::mutex decode_mutex_;
    HardwareDecoding decode_;  // where each video is decoded, as statuses report it
    std::vector<std::unique_ptr<FrameRing>> streams_;  // the source's, then the test video's
    Planes source_planes_;
    Planes distorted_planes_;
    std::vector<std::unique_ptr<MetricLane>> lanes_;  // each frame metric's, in turn
    std::unique_ptr<CvvdpLane> cvvdp_lane_;
    std::map<std::string, std::unique_ptr<ScoreArray>, std::less<>> scores_;
    std::atomic<bool> abort_{false};
    std::mutex slots_mutex_;
    std::map<long long, std::array<int, 3>> pending_;  // pair -> [metrics left, source slot, test slot]
    std::array<std::map<int, int>, 2> held_;           // each stream's slots -> how many hold them
    std::optional<std::chrono::steady_clock::time_point> last_report_;
};

// ------------------------------------------------- a pass in its own process

nlohmann::json request_json(const PerceptualRequest& request, const PassPlan& plan) {
    return {{"ffmpeg", request.environment.ffmpeg},
            {"ffprobe", request.environment.ffprobe},
            {"source", video_json(request.source)},
            {"distorted", video_json(request.distorted)},
            {"options", options_json(child_options(request.options))},
            {"backends", request.backends},
            {"cvvdp", request.cvvdp.parameters()},
            {"keys", plan.keys},
            {"device", vship_device_json(plan.device)},
            {"source_crop", crop_json(plan.source_crop)},
            {"distorted_crop", crop_json(plan.distorted_crop)},
            {"decoding",
             {{"source", plan.decoding.source ? nlohmann::json(*plan.decoding.source) : nlohmann::json()},
              {"distorted", plan.decoding.distorted ? nlohmann::json(*plan.decoding.distorted) : nlohmann::json()}}},
            {"vship_build", std::string(vship_build_value(plan.build))},
            {"app_decoding_refused", app_decoding_refused(request.source.path, request.distorted.path)},
            {"timestamps_repeat",
             timestamps_repeat_json(request.environment.ffprobe, request.source.path, request.distorted.path)}};
}

// One pass in this process (the Python app's _score_vship_pass), with the
// videos that a decoder of the app's takes decoded here, made again where
// that can give its scores (remade_vship_pass).
PerceptualTaskOutput score_vship_pass(const PerceptualRequest& request, const PassPlan& plan,
                                      const ProgressCallback& on_progress, const StatusCallback& on_status,
                                      const CancelToken& cancel) {
    return remade_vship_pass(
        [&](bool native) { return VshipPass(request, plan, native, on_progress, on_status, cancel).run(); },
        on_status, cancel,
        !app_decoding_refused(request.source.path, request.distorted.path) &&
            !timestamps_repeat_early(request.environment.ffprobe, request.source.path) &&
            !timestamps_repeat_early(request.environment.ffprobe, request.distorted.path));
}

// One attempt of run_vship_pass in a process of its own: the pass's output or the video it cut short,
// `vvdec_used` set where it opened vvdec-vulkan.
void run_vship_child(const PerceptualRequest& request, const PassPlan& plan, const ProgressCallback& on_progress,
                     const StatusCallback& on_status, const CancelToken& cancel, bool& vvdec_used,
                     PerceptualTaskOutput& output, std::optional<std::string>& cut_short) {
    run_isolated(
        "vship-pass", "Vship", request_json(request, plan),
        [&](const nlohmann::json& message) {
            if (message.contains("progress") && on_progress) {
                const nlohmann::json& counts = message["progress"];
                on_progress(counts.at(0).get<long long>(), counts.at(1).get<long long>(), counts.at(2).get<double>());
            } else if (message.contains("status")) {
                take_child_status(status_from_json(message["status"]), on_status, vvdec_used);
            }
        },
        cancel, [&](const nlohmann::json& result, const std::filesystem::path& folder) {
            if (result.contains("cut_short")) {
                cut_short = result.at("cut_short").get<std::string>();
            } else {
                output = perceptual_output_from(result, folder);
            }
        });
}

// One pass, in a process of its own where a program to run it is set (the
// Python app's _run_vship_pass): Vship and the GPU's driver run in the
// process that loads them, and a crash in either then ends only that
// process, failing the pass like any other GPU failure.
PerceptualTaskOutput run_vship_pass(const PerceptualRequest& request, const PassPlan& plan,
                                    const ProgressCallback& on_progress, const StatusCallback& on_status,
                                    const CancelToken& cancel) {
    if (!isolation_program()) {
        if (plan.build != VshipBuild::fast) {
            // This process has Vship-fast's library (vship_library).
            throw VshipUnavailableError("Stock Vship runs only in a process of its own");
        }
        return score_vship_pass(request, plan, on_progress, on_status, cancel);
    }
    PerceptualTaskOutput output;
    std::optional<std::string> cut_short;
    // A pass that opened vvdec-vulkan and then failed or crashed, where it did not turn vvdec-vulkan off itself, is
    // made once more with it off (the app's VVdeC on the CPU)
    for (bool retried = false;; retried = true) {
        bool vvdec_used = false;
        try {
            run_vship_child(request, plan, on_progress, on_status, cancel, vvdec_used, output, cut_short);
            break;
        } catch (const std::runtime_error& error) {
            if (ends_the_run(error)) {
                throw;  // the child's, kept by run_isolated
            }
            if (!retried && vvdec_used && !vvdec_turned_off()) {
                turn_off_vvdec(std::string("its pass failed: ") + error.what(), on_status);
                continue;
            }
            if (dynamic_cast<const IsolatedCrashError*>(&error) != nullptr) {
                logger.error("Vship pass (" + metric_labels(plan.keys, ", ") + ") failed: " + error.what());
                throw VshipUnavailableError("Vship GPU calculation failed: " + std::string(error.what()));
            }
            throw VshipUnavailableError(error.what());  // the child's own error, as its message
        }
    }
    if (cut_short) {
        // A video cut short keeps its kind, so that it is not retried on the
        // CPU.
        throw ComparisonCutShortError(*cut_short);
    }
    return output;
}

// ------------------------------------------------------------------- a task

// The metrics of `keys` that `device` does not calculate at the size the
// videos are compared at (size_refusal), each with the reason.
PerceptualFailures size_refusals(const PerceptualRequest& request, const std::vector<std::string>& keys,
                                 const VshipDevice& device, const std::optional<CropBox>& source_crop,
                                 const std::optional<CropBox>& distorted_crop) {
    const std::pair<int, int> size =
        vship_scaled_sizes(request.source, request.distorted, request.options.scale_direction, source_crop,
                           distorted_crop)
            .first;
    PerceptualFailures refused;
    for (const std::string& key : keys) {
        // CVVDP set to fill the display is calculated at the display's size,
        // so a 1080p comparison on a 4K display would otherwise get through
        // at the size that hangs Intel's GPU.
        const std::optional<std::pair<int, int>> computed =
            key == "cvvdp" ? std::optional(cvvdp_computed_size(
                                 size, CvvdpSettings::from_parameters(nlohmann::json(request.cvvdp.parameters()))))
                           : std::nullopt;
        if (const std::optional<std::string> reason = size_refusal(device, key, size, computed)) {
            set_failure(refused, key, *reason);
        }
    }
    return refused;
}

// Scores one task's Vship metrics, in one pass or several (the Python app's
// _VshipTask).
class VshipTask {
public:
    // `build`: on stock Vship 5.1.2, the fallback, rather than the build found;
    // always on a device only 5.1.2 found.
    VshipTask(const PerceptualRequest& request, const std::vector<std::string>& keys, const VshipDevice& device,
              const std::optional<CropBox>& source_crop, const std::optional<CropBox>& distorted_crop,
              bool together, const PerceptualHooks& hooks, const CancelToken& cancel,
              std::optional<VshipBuild> build = std::nullopt)
        : request_(with_resample_test_video(request, source_crop)),
          keys_(keys),
          device_(device),
          source_crop_(source_crop),
          distorted_crop_(distorted_crop),
          together_(together),
          hooks_(hooks),
          cancel_(cancel),
          build_(build.value_or(device.build)) {}

    PerceptualTaskOutput run() {
        const PerceptualFailures refused = refused_for_size();
        if (!refused.empty()) {
            return run_without(refused);
        }
        if (keys_.size() <= 1) {
            if (hooks_.on_pass) {
                hooks_.on_pass(1, 1, keys_);
            }
            return run_pass(keys_, hooks_.on_progress);
        }
        return run_passes();
    }

private:
    PerceptualFailures refused_for_size() const {
        return size_refusals(request_, keys_, device_, source_crop_, distorted_crop_);
    }

    // Scores the metrics not `refused`, which are reported as failed with
    // their reasons.
    PerceptualTaskOutput run_without(const PerceptualFailures& refused) {
        for (const auto& [key, reason] : refused) {
            logger.warning(std::string(metric_definition(key).label) + " not started: " + reason);
        }
        std::vector<std::string> keys;
        for (const std::string& key : keys_) {
            if (failure_of(refused, key) == nullptr) {
                keys.push_back(key);
            }
        }
        if (keys.empty()) {
            throw VshipPassesFailedError(refused.front().second, refused);
        }
        PerceptualTaskOutput output;
        try {
            output = VshipTask(request_, keys, device_, source_crop_, distorted_crop_, together_, hooks_, cancel_,
                               build_)
                         .run();
        } catch (const ComparisonCutShortError&) {
            throw;
        } catch (const VshipPassesFailedError& error) {
            // The others failed too. Each keeps its own reason.
            PerceptualFailures reasons = error.failures();
            for (const auto& [key, reason] : refused) {
                set_failure(reasons, key, reason);
            }
            throw VshipPassesFailedError(error.what(), reasons);
        } catch (const std::exception& error) {
            if (ends_the_run(error)) {
                throw;
            }
            PerceptualFailures reasons;
            for (const std::string& key : keys) {
                set_failure(reasons, key, error.what());
            }
            for (const auto& [key, reason] : refused) {
                set_failure(reasons, key, reason);
            }
            throw VshipPassesFailedError(error.what(), reasons);
        }
        for (const auto& [key, reason] : refused) {
            set_failure(output.failures, key, reason);
        }
        return output;
    }

    PerceptualTaskOutput run_pass(const std::vector<std::string>& keys, const ProgressCallback& progress) const {
        // On a Mac every video VideoToolbox decodes, 8-bit ones too: the
        // pass is slower than its decoding (MacGpuDecoding).
        const PassPlan plan{keys,
                            device_,
                            source_crop_,
                            distorted_crop_,
                            request_.options.gpu_decode
                                ? plan_hardware_decoding(request_.environment.decoding, request_.options.gpu_vendor,
                                                         request_.source, request_.distorted, MacGpuDecoding::on)
                                : HardwareDecoding{},
                            build_};
        if (hooks_.on_status && request_.options.gpu_decode) {
            hooks_.on_status(
                decoding_why_status(plan.decoding, request_.source, request_.distorted, MacGpuDecoding::on));
        }
        return run_vship_pass(request_, plan, progress, hooks_.on_status, cancel_);
    }

    // Scores the metrics in the passes vship_passes groups them into, then
    // each metric that failed in a shared pass in a pass of its own. They
    // share one pass only when Settings > GPU metrics says so: it decodes
    // each video once for all of them, which is faster only on a very
    // powerful GPU, and takes far more of the GPU's memory.
    PerceptualTaskOutput run_passes() {
        const std::vector<std::vector<std::string>> passes =
            vship_passes(keys_, request_.options.n_subsample, together_);
        run_groups(passes, 0, static_cast<int>(passes.size()));
        std::vector<std::string> shared;
        for (const std::vector<std::string>& group : passes) {
            if (group.size() > 1) {
                for (const std::string& key : group) {
                    if (failure_of(failures_, key) != nullptr) {
                        shared.push_back(key);
                    }
                }
            }
        }
        if (!shared.empty()) {
            retry_alone(shared, static_cast<int>(passes.size()));
        }
        if (metrics_.empty()) {
            if (errors_.empty()) {
                throw VshipUnavailableError("Vship produced no scores.");
            }
            throw VshipPassesFailedError(message_of(errors_.front()), failures_);
        }
        return PerceptualTaskOutput{metrics_, source_crop_, distorted_crop_, frames_, failures_};
    }

    // Scores each metric that failed in a shared pass in a pass of its own,
    // numbered after the `passes_before` passes.
    void retry_alone(const std::vector<std::string>& shared, int passes_before) {
        const std::string labels = metric_labels(shared, " and ");
        logger.warning(labels + " failed in the GPU pass shared with the other metrics; calculating " +
                       (shared.size() == 1 ? "it in a pass of its own" : "them in a pass of their own"));
        if (hooks_.on_status) {
            hooks_.on_status({labels + " failed in the shared GPU pass; calculating " +
                              (shared.size() == 1 ? "it" : "each") + " in a pass of its own\xE2\x80\xA6"});
        }
        for (const std::string& key : shared) {
            std::erase_if(failures_, [&key](const auto& failure) { return failure.first == key; });
        }
        std::vector<std::exception_ptr> failed_before;
        failed_before.swap(errors_);
        std::vector<std::vector<std::string>> alone;
        for (const std::string& key : shared) {
            alone.push_back({key});
        }
        run_groups(alone, passes_before, passes_before + static_cast<int>(shared.size()));
        append(errors_, failed_before);  // the retries' own first
    }

    // Runs `passes` as passes first + 1 onwards of `count`, keeping each
    // one's scores, or its error as each of its metrics' failure.
    void run_groups(const std::vector<std::vector<std::string>>& passes, int first, int count) {
        for (std::size_t offset = 0; offset < passes.size(); ++offset) {
            const int number = first + static_cast<int>(offset);
            const std::vector<std::string>& group = passes[offset];
            if (hooks_.on_status && count > 1) {
                hooks_.on_status({"GPU metric " + std::to_string(number + 1) + "/" + std::to_string(count) + ": " +
                                      metric_labels(group, " + "),
                                  StatusKind::gpu_pass});
            }
            if (hooks_.on_pass) {
                hooks_.on_pass(number + 1, count, group);
            }
            reached_.push_back(0);
            ProgressCallback progress;
            if (hooks_.on_progress) {
                long long done = 0;
                for (const long long reached : reached_) {
                    done += reached;
                }
                progress = pass_progress(reached_.size() - 1, done, count - number);
            }
            PerceptualTaskOutput output;
            try {
                output = run_pass(group, progress);
            } catch (const ComparisonCutShortError&) {
                // A video that ends early is cut short for every metric: the
                // file's fault, the same in each pass and on the CPU.
                throw;
            } catch (const std::exception& error) {
                if (ends_the_run(error)) {
                    throw;  // the same in every pass and on the CPU
                }
                if (cancel_.cancelled()) {
                    throw Cancelled();
                }
                logger.error("GPU metric " + std::to_string(number + 1) + "/" + std::to_string(count) + " (" +
                             metric_labels(group, " + ") + ") failed: " + error.what());
                errors_.push_back(std::current_exception());
                for (const std::string& key : group) {
                    set_failure(failures_, key, error.what());
                }
                continue;
            }
            metrics_.add_all(output.metrics);
            for (const auto& [key, reason] : output.failures) {
                set_failure(failures_, key, reason);
            }
            frames_ = std::max(frames_, output.compared_frame_count);
            if (hooks_.on_pass_done && !output.metrics.empty()) {
                hooks_.on_pass_done(output);
            }
        }
    }

    // Reports a pass's progress as the task's: after `done` units of the
    // passes before it, with `left` passes of its length to go, this one
    // included (they score the same frames). A retry's count follows the
    // passes before it, so the task never goes from 100% back to 0%.
    ProgressCallback pass_progress(std::size_t slot, long long done, int left) {
        return [this, slot, done, left](long long current, long long total, double fps) {
            reached_[slot] = current;
            hooks_.on_progress(done + current, done + left * total, fps);
        };
    }

    const PerceptualRequest request_;
    std::vector<std::string> keys_;
    const VshipDevice& device_;
    std::optional<CropBox> source_crop_;
    std::optional<CropBox> distorted_crop_;
    bool together_;
    const PerceptualHooks& hooks_;
    const CancelToken& cancel_;
    VshipBuild build_;
    MetricResultSet metrics_;
    PerceptualFailures failures_;
    std::vector<std::exception_ptr> errors_;
    long long frames_ = 0;
    std::vector<long long> reached_;
};

}  // namespace

// ----------------------------------------------------------------- public

bool is_perceptual_metric(std::string_view key) {
    return std::find(vship_metrics.begin(), vship_metrics.end(), key) != vship_metrics.end();
}

VshipRanges vship_ranges(const VmafOptions& options, const VideoInfo& source, const VideoInfo& distorted, int step,
                         bool with_cvvdp) {
    // Each video's lead (frame_range.h's with_leads): the frames stay the reference's, the test video's moved by the
    // leads.
    const auto [source_lead, test_lead] = leads(options);
    const ComparedRange compared = options.compared_range();
    // CVVDP looks at the frames before the one it scores.
    FrameRange pass = frame_range(compared, source.fps, step, with_cvvdp);
    FrameRange cvvdp = pass;
    if (with_cvvdp && !compared.in_seconds()) {
        // CVVDP scores whole seconds: those nearest a range of frames, decoded with the frames the others compare.
        cvvdp = frame_range(cvvdp_seconds(compared, source.fps, pair_frames(options, source, distorted)), source.fps,
                            step, true);
        pass = union_of(pass, cvvdp);
    }
    return {with_leads(pass, source_lead, test_lead, step), with_leads(cvvdp, source_lead, test_lead, step)};
}

std::vector<std::vector<std::string>> vship_passes(const std::vector<std::string>& keys, int n_subsample,
                                                   bool together) {
    std::vector<std::vector<std::string>> passes;
    if (!together) {
        for (const std::string& key : keys) {
            passes.push_back({key});
        }
        return passes;
    }
    // One per set of frames scored, in the order each set first appears.
    std::vector<int> steps;
    for (const std::string& key : keys) {
        const int step = perceptual_step(key, n_subsample);
        const auto at = std::find(steps.begin(), steps.end(), step);
        if (at == steps.end()) {
            steps.push_back(step);
            passes.push_back({key});
        } else {
            passes[static_cast<std::size_t>(at - steps.begin())].push_back(key);
        }
    }
    return passes;
}

namespace {

// Calculates a task's SSIMULACRA2, Butteraugli and CVVDP each where it is
// set to run (the Python app's _MetricRouting). What Vship-fast fails on the
// GPU is calculated again with stock Vship 5.1.2 where it is bundled, and
// what that fails too moves to the CPU, whatever the video's length.
class MetricRouting {
public:
    MetricRouting(const PerceptualRequest& request, const std::vector<std::string>& keys, bool together,
                  const PerceptualHooks& hooks, const CancelToken& cancel, const PerceptualRoutes& routes)
        : request_(request), keys_(keys), together_(together), hooks_(hooks), cancel_(cancel), routes_(routes) {
        for (const std::string& key : keys) {
            (request.backend_of(key) == "gpu" ? gpu_ : cpu_).push_back(key);
            if (key == "cvvdp") {
                gpu_only_.push_back(key);
            } else {
                retryable_.push_back(key);  // what may be calculated on the CPU
            }
        }
    }

    PerceptualTaskOutput run() {
        // A choice of the CPU alone does not probe Vship or touch a GPU.
        if (gpu_.empty()) {
            return on_cpu(cpu_, {}, std::nullopt);
        }
        // The video's Vship build: stock Vship 5.1.2's device runs every
        // metric on 5.1.2, as one only 5.1.2 found for Vship-fast does, and
        // has nothing to fall back to but the CPU.
        const auto [device, reason] = routes_.find_gpu(request_.options.vship_build, cancel_);
        if (!device) {
            return without_gpu(reason);
        }
        device_ = *device;
        if (device_->build == VshipBuild::stock && !device_->fast_failure.empty() && hooks_.on_status) {
            // Vship-fast failed its check on this GPU, where stock Vship
            // 5.1.2 passed: a fallback, slower, said as the GPU's failures are.
            // The window names the builds "GPU" and "Vship Vulkan" (stock).
            hooks_.on_status({"VideoMetricsLab's own Vship could not use the GPU (" + device_->fast_failure +
                                  "); calculating " + metric_labels(gpu_, " and ") + " with stock Vship\xE2\x80\xA6",
                              StatusKind::gpu_perceptual_failed});
        }
        const CropPair crops = routes_.find_crops(request_, hooks_.on_status, cancel_);
        refuse_too_small(request_, keys_, crops);  // before any GPU work; CPU metrics too
        PerceptualTaskOutput gpu_output;
        gpu_started_ = true;
        try {
            gpu_output = run_gpu_alone_if_shared(crops);
        } catch (const ComparisonCutShortError&) {
            // A video cut short (one that ends early) is not retried with
            // stock Vship or on the CPU: it would stop as short, after hours
            // instead of the GPU's minutes.
            throw;
        } catch (const std::exception& error) {
            if (ends_the_run(error)) {
                throw;  // not retried with stock Vship or on the CPU either
            }
            if (cancel_.cancelled()) {
                throw Cancelled();
            }
            return after_vship_fast_failure(error, crops);
        }
        return after_gpu(std::move(gpu_output), crops, true);
    }

private:
    // What tells the run line that `metrics` run again on the GPU on their own (gpu_retry_alone's `on_retry`).
    std::function<void(bool waits)> say_retry(const std::vector<std::string>& metrics) const {
        return [this, metrics](bool waits) {
            if (hooks_.on_status) {
                hooks_.on_status(gpu_retry_alone_status(metrics, waits));
            }
        };
    }

    // Vship-fast's run of the GPU's metrics. What fails while other GPU tasks run beside it (gpu_share.h) runs
    // once more on the GPU alone (gpu_retry_alone) before stock Vship or the CPU, whose scores differ: running side
    // by side must never change a score.
    PerceptualTaskOutput run_gpu_alone_if_shared(const CropPair& crops) {
        // The passes it reported (its last count): a retry of only the failed metrics is numbered after them, so that
        // the run line keeps those done.
        int passes_reported = 0;
        PerceptualHooks counted = hooks_;
        counted.on_pass = [&passes_reported, report = hooks_.on_pass](int number, int count,
                                                              const std::vector<std::string>& keys) {
            passes_reported = count;
            if (report) {
                report(number, count, keys);
            }
        };
        PerceptualTaskOutput output;
        try {
            output = routes_.run_gpu(request_, gpu_, *device_, crops, together_, counted, cancel_);
        } catch (const ComparisonCutShortError&) {
            throw;
        } catch (const std::exception& error) {
            if (ends_the_run(error) || cancel_.cancelled() || !gpu_retry_alone(cancel_, say_retry(gpu_))) {
                throw;
            }
            logger.warning("Vship's metrics failed on the GPU beside other GPU tasks; running them again alone: " +
                           std::string(error.what()));
            return routes_.run_gpu(request_, gpu_, *device_, crops, together_, hooks_, cancel_);
        }
        std::vector<std::string> failed;
        std::copy_if(gpu_.begin(), gpu_.end(), std::back_inserter(failed),
                     [&output](const std::string& key) { return failure_of(output.failures, key) != nullptr; });
        if (failed.empty() || !gpu_retry_alone(cancel_, say_retry(failed))) {
            return output;
        }
        logger.warning("Vship's " + metric_labels(failed, " and ") +
                       " failed on the GPU beside other GPU tasks; running them again alone");
        PerceptualHooks after = hooks_;
        after.on_pass = [before = passes_reported, report = hooks_.on_pass](int number, int count,
                                                                   const std::vector<std::string>& keys) {
            if (report) {
                report(before + number, before + count, keys);
            }
        };
        PerceptualTaskOutput again;
        try {
            again = routes_.run_gpu(request_, failed, *device_, crops, together_, after, cancel_);
        } catch (const ComparisonCutShortError&) {
            throw;
        } catch (const std::exception& error) {
            if (ends_the_run(error) || cancel_.cancelled()) {
                throw;
            }
            return output;  // the first failures stand, for the fallbacks (after_gpu)
        }
        for (const std::string& key : failed) {
            if (again.metrics.has(key)) {
                output.metrics.copy_from(again.metrics, key);
                std::erase_if(output.failures, [&key](const auto& failure) { return failure.first == key; });
            } else if (const std::string* reason = failure_of(again.failures, key)) {
                set_failure(output.failures, key, *reason);
            }
        }
        output.compared_frame_count = std::max(output.compared_frame_count, again.compared_frame_count);
        return output;
    }

    // ------------------------------------------------------------ the CPU

    // Calculates `keys` on the CPU, each in a pass of its own: there SSIMULACRA2 and Butteraugli are each heavy in
    // CPU time and memory (2,345 and 2,478 MB at 4K on the Core Ultra 9 285K), and PCs without a GPU tend to have
    // little memory (plan_tasks keeps such metrics apart for the same reason). The task's progress runs over the
    // passes, the window is told of each where no GPU pass came before, and each pass's scores before the last
    // are shown as soon as they are done.
    PerceptualTaskOutput run_on_cpu(const std::vector<std::string>& keys, const std::optional<CropPair>& crops) {
        if (keys.size() <= 1) {
            return routes_.run_cpu(request_, keys, crops, hooks_.on_progress, hooks_.on_status, cancel_);
        }
        PerceptualTaskOutput all;
        const int count = static_cast<int>(keys.size());
        long long done = 0;  // the passes before's progress units
        for (int number = 0; number < count; ++number) {
            const std::vector<std::string> pass{keys[static_cast<std::size_t>(number)]};
            if (hooks_.on_pass && !gpu_started_) {
                hooks_.on_pass(number + 1, count, pass);
            }
            std::atomic<long long> reached{0};
            ProgressCallback progress;
            if (hooks_.on_progress) {
                // The passes left, this one included, score as many frames as it does.
                progress = [this, done, left = count - number, &reached](long long current, long long total,
                                                                          double fps) {
                    reached = current;
                    hooks_.on_progress(done + current, done + left * total, fps);
                };
            }
            PerceptualTaskOutput output = routes_.run_cpu(request_, pass, crops, progress, hooks_.on_status, cancel_);
            done += reached;
            if (number == 0) {
                all.source_crop = output.source_crop;
                all.distorted_crop = output.distorted_crop;
                all.compared_frame_count = output.compared_frame_count;
            }
            all.metrics.add_all(output.metrics);
            for (const auto& [key, reason] : output.failures) {
                set_failure(all.failures, key, reason);
            }
            if (hooks_.on_pass_done && number + 1 < count && !output.metrics.empty()) {
                hooks_.on_pass_done(output);
            }
        }
        return all;
    }

    // Reports the metrics the CPU is about to calculate (on_cpu).
    void announce_cpu(const std::vector<std::string>& handed) {
        if (hooks_.on_cpu && !handed.empty()) {
            hooks_.on_cpu(handed);
        }
    }

    // Calculates `keys` on the CPU, with `failures` added to the output.
    PerceptualTaskOutput on_cpu(const std::vector<std::string>& keys, const PerceptualFailures& failures,
                                const std::optional<CropPair>& crops) {
        announce_cpu(keys);
        PerceptualTaskOutput output = run_on_cpu(keys, crops);
        for (const auto& [key, reason] : failures) {
            set_failure(output.failures, key, reason);
        }
        return output;
    }

    // ------------------------------------------------------------ when the GPU cannot

    // The failures of the GPU-only metrics (CVVDP), or, when nothing else
    // was asked for, the PerceptualRunError with them. `no_gpu` means no
    // usable GPU was found. Otherwise the GPU pass itself failed, possibly
    // for a reason that has nothing to do with the GPU (the two videos'
    // frame rates differing, say), so the message does not blame the GPU,
    // which would send people looking for the wrong problem. `reasons` are
    // each metric's own, where the passes gave them.
    PerceptualFailures gpu_only_failed(const std::string& reason, bool no_gpu,
                                       const PerceptualFailures* reasons = nullptr) {
        PerceptualFailures messages;
        std::string lines;
        for (const std::string& key : gpu_only_) {
            const std::string* found = reasons != nullptr ? failure_of(*reasons, key) : nullptr;
            const std::string& own = found != nullptr ? *found : reason;
            const std::string message = no_gpu ? label_of(key) + " needs a GPU that Vship can use, and could not use one: " + own
                                               : label_of(key) + " could not be calculated: " + own;
            set_failure(messages, key, message);
            lines += (lines.empty() ? "" : "\n") + message;
        }
        if (retryable_.empty()) {
            throw PerceptualRunError(lines);
        }
        return messages;
    }

    // Calculates on the CPU what can be, when no usable GPU was found: a
    // fallback, said as the GPU's failures are, where a check of the GPU
    // failed rather than finding none.
    PerceptualTaskOutput without_gpu(const std::string& reason) {
        const PerceptualFailures failures = gpu_only_.empty() ? PerceptualFailures{} : gpu_only_failed(reason, true);
        if (hooks_.on_status) {
            const bool failed = routes_.gpu_check_failed && routes_.gpu_check_failed(request_.options.vship_build);
            hooks_.on_status({"Vship GPU unavailable (" + reason + "); using CPU reference metrics\xE2\x80\xA6",
                              failed ? StatusKind::gpu_perceptual_failed : StatusKind::step});
        }
        return on_cpu(retryable_, failures, std::nullopt);
    }

    // ------------------------------------------------------------ stock Vship 5.1.2

    // The metrics of `keys` that stock Vship 5.1.2 calculates again after
    // Vship-fast failed them: none where it is not bundled or is what failed
    // them (on a GPU only 5.1.2 found), and none refused for the size
    // compared at, which hung the GPU with it (size_refusal).
    std::vector<std::string> for_vship51(const std::vector<std::string>& keys, const CropPair& crops) const {
        if (!routes_.run_vship51 || keys.empty() || device_->build != VshipBuild::fast) {
            return {};
        }
        const PerceptualFailures refused = size_refusals(request_, keys, *device_, crops.first, crops.second);
        std::vector<std::string> kept;
        std::copy_if(keys.begin(), keys.end(), std::back_inserter(kept),
                     [&refused](const std::string& key) { return failure_of(refused, key) == nullptr; });
        return kept;
    }

    // After Vship-fast's task failed: its metrics again with stock Vship
    // 5.1.2, then on the CPU what that fails too (after_gpu); or, where Vship
    // 5.1.2 cannot take them or fails them all, on the CPU.
    PerceptualTaskOutput after_vship_fast_failure(const std::exception& error, const CropPair& crops) {
        forget_gpu_checks();  // the saved check said this GPU works: check it again next start
        const std::vector<std::string> keys = for_vship51(gpu_, crops);
        if (keys.empty()) {
            return after_gpu_failure(error, crops);
        }
        logger.warning("Vship-fast failed (" + std::string(error.what()) + "); calculating " +
                       metric_labels(keys, ", ") + " with Vship 5.1.2");
        if (hooks_.on_status) {
            hooks_.on_status({"VideoMetricsLab's own Vship failed (" + std::string(without_full_stop(error.what())) +
                                  "); calculating " +
                                  metric_labels(keys, " and ") + " with stock Vship\xE2\x80\xA6",
                              StatusKind::gpu_perceptual_failed});
        }
        PerceptualTaskOutput output;
        try {
            output = routes_.run_vship51(request_, keys, *device_, crops, together_, hooks_, cancel_);
        } catch (const ComparisonCutShortError&) {
            throw;
        } catch (const std::exception& again) {
            if (ends_the_run(again)) {
                throw;
            }
            if (cancel_.cancelled()) {
                throw Cancelled();
            }
            return after_gpu_failure(again, crops);
        }
        // A metric not retried keeps Vship-fast's reason.
        const auto* passes = dynamic_cast<const VshipPassesFailedError*>(&error);
        for (const std::string& key : gpu_) {
            if (std::find(keys.begin(), keys.end(), key) == keys.end()) {
                const std::string* own = passes != nullptr ? failure_of(passes->failures(), key) : nullptr;
                set_failure(output.failures, key, own != nullptr ? *own : std::string(error.what()));
            }
        }
        return after_gpu(std::move(output), crops, false);
    }

    // ------------------------------------------------------------ the CPU after the GPU

    // Calculates every metric that can be on the CPU after the GPU task
    // failed.
    PerceptualTaskOutput after_gpu_failure(const std::exception& error, const CropPair& crops) {
        forget_gpu_checks();  // the saved check said this GPU works: check it again next start
        const auto* passes = dynamic_cast<const VshipPassesFailedError*>(&error);
        const PerceptualFailures failures =
            gpu_only_.empty() ? PerceptualFailures{}
                              : gpu_only_failed(error.what(), false, passes != nullptr ? &passes->failures() : nullptr);
        if (hooks_.on_status) {
            hooks_.on_status({"Vship GPU compute failed (" + std::string(without_full_stop(error.what())) +
                                  "); using CPU reference metrics\xE2\x80\xA6",
                              StatusKind::gpu_perceptual_failed});
        }
        // After a GPU failure, all metrics run together on the CPU, so that
        // the frames are extracted only once and the result stays whole.
        return on_cpu(retryable_, failures, crops);
    }

    // ------------------------------------------------------------ after the GPU task

    // A metric of Vship-fast's `gpu_output` that failed while the others
    // finished, calculated again with stock Vship 5.1.2, CVVDP too: its
    // scores join the output's, or its new reason replaces Vship-fast's.
    void retry_with_vship51(PerceptualTaskOutput& gpu_output, const CropPair& crops) {
        std::vector<std::string> failed;
        for (const std::string& key : gpu_) {
            if (failure_of(gpu_output.failures, key) != nullptr) {
                failed.push_back(key);
            }
        }
        const std::vector<std::string> keys = for_vship51(failed, crops);
        if (keys.empty()) {
            return;
        }
        logger.warning(metric_labels(keys, ", ") + " failed with Vship-fast; calculating it with Vship 5.1.2");
        if (hooks_.on_status) {
            hooks_.on_status({metric_labels(keys, " and ") + " failed on the GPU; calculating it with stock Vship\xE2\x80\xA6",
                              StatusKind::gpu_perceptual_failed});
        }
        PerceptualTaskOutput again;
        try {
            again = routes_.run_vship51(request_, keys, *device_, crops, together_, hooks_, cancel_);
        } catch (const Cancelled&) {
            throw;
        } catch (const ComparisonCutShortError&) {
            throw;
        } catch (const VideoSizeChanged&) {
            throw;
        } catch (const FilmGrainRefusal& refusal) {
            // Final for these metrics, which the CPU is not asked for
            // either (after_gpu); what Vship-fast scored stays.
            for (const std::string& key : keys) {
                set_failure(gpu_output.failures, key, refusal.what());
                refused_.insert(key);
            }
            return;
        } catch (const std::exception& error) {
            if (cancel_.cancelled()) {
                throw Cancelled();
            }
            logger.error("Vship 5.1.2 failed too: " + std::string(error.what()));
            const auto* passes = dynamic_cast<const VshipPassesFailedError*>(&error);
            for (const std::string& key : keys) {
                const std::string* own = passes != nullptr ? failure_of(passes->failures(), key) : nullptr;
                set_failure(gpu_output.failures, key, own != nullptr ? *own : std::string(error.what()));
            }
            return;
        }
        for (const std::string& key : keys) {
            if (again.metrics.has(key)) {
                gpu_output.metrics.copy_from(again.metrics, key);
                std::erase_if(gpu_output.failures, [&key](const auto& failure) { return failure.first == key; });
            } else if (const std::string* reason = failure_of(again.failures, key)) {
                set_failure(gpu_output.failures, key, *reason);
            }
        }
        gpu_output.compared_frame_count = std::max(gpu_output.compared_frame_count, again.compared_frame_count);
    }

    // Calculates the CPU's metrics once the GPU task is done, with any metric
    // that failed on the GPU (after Vship 5.1.2 too, with `vship51_next`),
    // and combines the two.
    PerceptualTaskOutput after_gpu(PerceptualTaskOutput gpu_output, const CropPair& crops, bool vship51_next) {
        if (std::any_of(gpu_.begin(), gpu_.end(), [&](const std::string& key) {
                return failure_of(gpu_output.failures, key) != nullptr && !refused_.contains(key);
            })) {
            forget_gpu_checks();  // a metric failed on the GPU: check it again next start
        }
        if (vship51_next) {
            retry_with_vship51(gpu_output, crops);
        }
        // A metric that failed on the GPU while the others finished is
        // retried on the CPU, as a failed pass is, whatever the video's length.
        PerceptualFailures failures = gpu_output.failures;
        std::vector<std::string> gpu_failed;
        for (const std::string& key : gpu_) {
            if (key != "cvvdp" && failure_of(failures, key) != nullptr && !refused_.contains(key)) {
                gpu_failed.push_back(key);
            }
        }
        // Kept for the message if the CPU retry fails too: the GPU failure is
        // the first cause, and without it a GPU user would be sent to fix a
        // CPU tool.
        PerceptualFailures gpu_reasons;
        for (const std::string& key : gpu_failed) {
            gpu_reasons.emplace_back(key, *failure_of(failures, key));
            std::erase_if(failures, [&key](const auto& failure) { return failure.first == key; });
        }
        std::vector<std::string> cpu_keys = cpu_;
        append(cpu_keys, gpu_failed);
        if (cpu_keys.empty()) {
            gpu_output.failures = failures;
            return gpu_output;
        }
        announce_cpu(cpu_keys);
        if (hooks_.on_status && gpu_failed.empty()) {
            hooks_.on_status({"Calculating the selected perceptual metrics on the CPU\xE2\x80\xA6"});
        } else if (hooks_.on_status) {
            hooks_.on_status({metric_labels(gpu_failed, " and ") + " failed on the GPU; calculating it on the CPU\xE2\x80\xA6",
                              StatusKind::gpu_perceptual_failed});
        }
        // A CPU failure's message, with the GPU failure first if there was one.
        const auto failed_on_cpu = [&gpu_reasons](const std::string& key, const std::string& reason) {
            const std::string* gpu_reason = failure_of(gpu_reasons, key);
            return gpu_reason != nullptr
                       ? "GPU scoring failed (" + std::string(without_full_stop(*gpu_reason)) +
                             "); the CPU retry failed too: " + reason
                       : reason;
        };
        // The GPU pass has finished, so a CPU failure from here on fails only
        // the CPU metrics, and does not throw away what the GPU scored (a
        // finished CVVDP pass lost to a missing libjxl tool, say). The
        // progress from here is a stage of its own, from 0 (on_cpu).
        PerceptualTaskOutput cpu_output;
        try {
            cpu_output = run_on_cpu(cpu_keys, crops);
        } catch (const Cancelled&) {
            throw;
        } catch (const VideoSizeChanged&) {
            throw;  // the whole task is made again, the video scaled first
        } catch (const FilmGrainRefusal& refusal) {
            // Final for the CPU's metrics, as any failure from here is.
            if (gpu_output.metrics.empty()) {
                throw;
            }
            for (const std::string& key : cpu_keys) {
                set_failure(failures, key, failed_on_cpu(key, refusal.what()));
            }
            gpu_output.failures = failures;
            return gpu_output;
        } catch (const std::exception& error) {
            if (cancel_.cancelled()) {
                throw Cancelled();
            }
            if (gpu_output.metrics.empty()) {
                if (dynamic_cast<const ComparisonCutShortError*>(&error) != nullptr) {
                    throw;  // the video's fault, which no route mends: said as it is
                }
                if (!gpu_reasons.empty()) {
                    throw PerceptualRunError(failed_on_cpu(cpu_keys.back(), error.what()));
                }
                throw;
            }
            for (const std::string& key : cpu_keys) {
                set_failure(failures, key, failed_on_cpu(key, error.what()));
            }
            gpu_output.failures = failures;
            return gpu_output;
        }
        return combined(gpu_output, cpu_output, failures);
    }

    // The GPU's and the CPU's scores as one output. Each metric keeps its own
    // frames: Vship and the CPU tools can end a frame apart (each stops where
    // the shorter video's pictures do), so a difference must not throw the
    // CPU's finished scores away.
    PerceptualTaskOutput combined(const PerceptualTaskOutput& gpu_output, const PerceptualTaskOutput& cpu_output,
                                  const PerceptualFailures& failures) const {
        PerceptualTaskOutput output{{}, gpu_output.source_crop, gpu_output.distorted_crop,
                                    std::max(gpu_output.compared_frame_count, cpu_output.compared_frame_count),
                                    failures};
        for (const std::string& key : keys_) {
            if (failure_of(failures, key) != nullptr) {
                continue;
            }
            const MetricResultSet& found = gpu_output.metrics.has(key) ? gpu_output.metrics : cpu_output.metrics;
            if (const FrameMetricResult* frame = found.frame(key)) {
                output.metrics.add(*frame);
            } else if (const SequenceMetricResult* sequence = found.sequence(key)) {
                output.metrics.add(*sequence);
            } else {
                throw PerceptualRunError("Selected backend did not produce " + key + ".");
            }
        }
        return output;
    }

    const PerceptualRequest& request_;
    const std::vector<std::string>& keys_;
    bool together_;
    const PerceptualHooks& hooks_;
    const CancelToken& cancel_;
    const PerceptualRoutes& routes_;
    std::optional<VshipDevice> device_;   // the GPU Vship runs on, once found
    std::vector<std::string> gpu_;        // the metrics set to run on the GPU
    std::vector<std::string> cpu_;        // the metrics set to run on the CPU
    std::vector<std::string> gpu_only_;   // the GPU's metrics that run on no CPU (CVVDP)
    std::vector<std::string> retryable_;  // the metrics the CPU can take over
    std::set<std::string> refused_;       // refused for the film grain: tried nowhere else
    bool gpu_started_ = false;            // whether Vship's GPU passes began (the window was told of them)
};

}  // namespace

PerceptualRoutes app_perceptual_routes() {
    PerceptualRoutes routes;
    routes.find_gpu = [](VshipBuild build, const CancelToken& cancel) {
        forget_failed_vship_probe();
        return detect_vship_device(build, cancel);
    };
    routes.gpu_check_failed = vship_check_failed;
    routes.find_crops = [](const PerceptualRequest& request, const StatusCallback& on_status,
                           const CancelToken& cancel) {
        return perceptual_crops(request, on_status, cancel);
    };
    routes.run_gpu = [](const PerceptualRequest& request, const std::vector<std::string>& keys,
                        const VshipDevice& device, const CropPair& crops, bool together, const PerceptualHooks& hooks,
                        const CancelToken& cancel) {
        return VshipTask(request, keys, device, crops.first, crops.second, together, hooks, cancel).run();
    };
    if (vship_build_bundled(VshipBuild::stock)) {
        routes.run_vship51 = [](const PerceptualRequest& request, const std::vector<std::string>& keys,
                                const VshipDevice& device, const CropPair& crops, bool together,
                                const PerceptualHooks& hooks, const CancelToken& cancel) {
            return VshipTask(request, keys, device, crops.first, crops.second, together, hooks, cancel,
                             VshipBuild::stock)
                .run();
        };
    }
    routes.run_cpu = [](const PerceptualRequest& request, const std::vector<std::string>& keys,
                        const std::optional<CropPair>& crops, const ProgressCallback& on_progress,
                        const StatusCallback& on_status, const CancelToken& cancel) {
        return run_cpu_perceptual_task(request, keys, crops, on_progress, on_status, cancel);
    };
    return routes;
}

PerceptualTaskOutput run_perceptual_task(const PerceptualRequest& request, const std::vector<std::string>& keys,
                                         bool together, const PerceptualHooks& hooks, const CancelToken& cancel,
                                         const PerceptualRoutes& routes) {
    PerceptualRequest scored = request;
    if (scored.options.resample_test) {
        // Every scaling of the test with its own scaling algorithm, as resample_test_run's
        scored.options.scale_algorithm = scored.options.resample_test->scaler;
        if (scored.source.scaled_to) {
            throw PerceptualRunError(size_change_in_resample_test);
        }
    }
    SizeChangeMarks marks(scored.source, scored.distorted);
    // The task's scores may come from the GPU's pictures: its Vship passes decode where run_pass plans it, and its
    // black bars may be a box found from them (another task's)
    const auto from_gpu = [&scored] {
        return detects_black_bars(scored.options.crop_mode) ||
               (scored.options.gpu_decode && plan_hardware_decoding(scored.environment.decoding,
                                                                    scored.options.gpu_vendor, scored.source,
                                                                    scored.distorted, MacGpuDecoding::on)
                                                 .uses_gpu());
    };
    // Where the GPU's video decoding was found wrong (gpu_decoding_distrusted, as ffmpeg_run.cpp's run_vmaf): the
    // task decodes on the CPU, its black-bar answers found again, and the video is noted
    const auto decode_on_cpu = [&scored, &hooks](const std::string& reason) {
        scored.options.gpu_decode = false;
        forget_crop_answer(scored.source);
        forget_crop_answer(scored.distorted);
        if (hooks.on_status) {
            hooks.on_status(gpu_decoding_off_status(reason));
        }
    };
    bool off = false;  // decoding on the CPU already, the GPU's having been found wrong
    while (true) {
        if (const std::optional<std::string> distrusted = gpu_decoding_distrusted(); !off && distrusted && from_gpu()) {
            decode_on_cpu(*distrusted);
            off = true;
        }
        // Made again if the GPU's decoding is found wrong while it runs
        const bool watched = !off && from_gpu();
        try {
            PerceptualTaskOutput output = MetricRouting(scored, keys, together, hooks, cancel, routes).run();
            if (!watched || !gpu_decoding_distrusted()) {
                marks.finished();
                return output;
            }
        } catch (const VideoSizeChanged& changed) {
            cancel.throw_if_cancelled();  // not made again after a Cancel
            if (scored.options.resample_test) {
                throw PerceptualRunError(size_change_in_resample_test);
            }
            if (!marks.after(changed, scored.options.scale_algorithm)) {
                throw PerceptualRunError(size_change_unfixed);
            }
            continue;
        } catch (const Cancelled&) {
            throw;
        } catch (const std::exception&) {
            // Its failure may come from the GPU's wrong pictures: made again on the CPU where they were found wrong
            if (!watched || !gpu_decoding_distrusted()) {
                throw;
            }
        }
        // Found wrong while it ran, maybe by another video: scored again on the CPU
        cancel.throw_if_cancelled();
        decode_on_cpu(*gpu_decoding_distrusted());
        off = true;
    }
}

PerceptualTaskOutput remade_vship_pass(const std::function<PerceptualTaskOutput(bool native)>& attempt,
                                       const StatusCallback& on_status, const CancelToken& cancel, bool native_first) {
    bool native = native_first;
    bool input_retried = false;
    bool vvdec_retried = false;
    while (true) {
        try {
            return attempt(native);
        } catch (const VshipInputError& error) {
            // A failure of the input alone, such as an FFmpeg that ended
            // partway through a frame, may not come again; stock Vship 5.1.2
            // would read the same frames, and score them otherwise.
            if (input_retried || cancel.cancelled()) {
                throw;
            }
            logger.warning(std::string("Vship pass: ") + error.what() + " It is made again.");
            if (on_status) {
                on_status({"Reading the videos failed (" + std::string(without_full_stop(error.what())) +
                           "); trying again\xE2\x80\xA6"});
            }
            input_retried = true;
        } catch (const SeekRefused& error) {
            turn_off_range_seek(error.what());
        } catch (const GpuDecodeFailedError& error) {
            if (!native || (error.backend() == vvdec_decoder && vvdec_retried)) {
                throw VshipUnavailableError(error.what());
            }
            if (error.backend() == vvdec_decoder) {
                // vvdec-vulkan failed: off for the run, and the pass made again with VVC decoded by the app's VVdeC
                // on the CPU and the other video by the decoder it had (the other GPU decoders stay trusted)
                logger.warning("vvdec-vulkan failed in the Vship pass; decoding with VVdeC on the CPU instead: " +
                               std::string(error.what()));
                if (on_status) {
                    on_status({decoding_failed_status(error, "with VVdeC on the CPU"), StatusKind::decoder_fallback});
                }
                turn_off_vvdec(error.what(), on_status);
                vvdec_retried = true;
                continue;
            }
            // The pass made again decodes the videos through FFmpeg (VVC with the app's VVdeC, open_stream)
            logger.warning("Decoding in the Vship pass failed; decoding through FFmpeg instead: " +
                           std::string(error.what()));
            if (on_status) {
                on_status({decoding_failed_status(error, "through FFmpeg"), StatusKind::decoder_fallback});
            }
            distrust_failed_decoder(error, on_status);
            native = false;
        }
    }
}

nlohmann::json vship_pass_task(const nlohmann::json& request, const std::filesystem::path& folder) {
    PerceptualRequest perceptual;
    perceptual.environment.ffmpeg = request.at("ffmpeg").get<std::string>();
    perceptual.environment.ffprobe = request.at("ffprobe").get<std::string>();
    perceptual.source = video_from(request.at("source"));
    perceptual.distorted = video_from(request.at("distorted"));
    perceptual.options = options_from(request.at("options"));
    request.at("backends").get_to(perceptual.backends);
    perceptual.cvvdp = CvvdpSettings::from_parameters(request.at("cvvdp"));
    PassPlan plan;
    request.at("keys").get_to(plan.keys);
    plan.device = vship_device_from(request.at("device")).value();
    plan.source_crop = crop_from(request.at("source_crop"));
    plan.distorted_crop = crop_from(request.at("distorted_crop"));
    const nlohmann::json& decoding = request.at("decoding");
    plan.decoding.source =
        decoding.at("source").is_null() ? std::nullopt : std::optional(decoding.at("source").get<std::string>());
    plan.decoding.distorted = decoding.at("distorted").is_null()
                                  ? std::nullopt
                                  : std::optional(decoding.at("distorted").get<std::string>());
    // VideoToolbox's set-up while the pass plans and opens its videos, where its decoder decodes one.
    const std::future<void> apple_warmup = warm_apple_decoder(plan.decoding);
    plan.build = vship_build_from(request.value("vship_build", std::string()));
    try {
        const PerceptualTaskOutput output = score_vship_pass(
            perceptual, plan,
            [](long long done, long long whole, double fps) {
                send_isolated_message({{"progress", {done, whole, fps}}});
            },
            [](const RunStatus& status) { send_isolated_message({{"status", status_json(status)}}); },
            CancelToken());  // the parent cancels by ending this process
        return perceptual_output_json(output, folder);
    } catch (const ComparisonCutShortError& error) {
        return {{"cut_short", error.what()}};
    }
}

}  // namespace vml
