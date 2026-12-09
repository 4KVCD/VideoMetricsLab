// What the files of gpu_frames (gpu_frames.h) share: gpu_frames.cpp, which
// plans the decoding and runs a stream's decoder (GpuFrameStream), and the
// files its work is split into: decoder_library.cpp (the decoder libraries,
// loaded and closed), packet_reader.cpp (a stream's packets, as FFmpeg
// copies them out of the file), keyframe_previews.cpp (the software
// decoder's keyframe previews and packet listing) and range_seek_proof.cpp
// (whether a range may be read from a seek). Private to vml_core: in a
// namespace of its own, so that no name here meets another file's own
// helper of the same name. What is used for every packet (DecoderLibrary,
// PacketReader and its helpers) is whole here, its bodies inline.
#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <charconv>
#include <chrono>
#include <climits>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <exception>
#include <filesystem>
#include <limits>
#include <mutex>
#include <numeric>
#include <optional>
#include <regex>
#include <string>
#include <string_view>
#include <system_error>
#include <thread>
#include <vector>

#include "vml/app_log.h"
#include "vml/ffmpeg_log.h"
#include "vml/gpu_decoders.h"
#include "vml/gpu_frames.h"
#include "vml/platform/library.h"
#include "vml/platform/pipe.h"
#include "vml/platform/process.h"
#include "vml/platform/system.h"
#include "vml/python_text.h"

namespace vml::frames_parts {

// What the decoder libraries answer (native/gpu_frames.h).
constexpr int nvf_frame = 1, nvf_end = 0, nvf_aborted = -2, nvf_timeout = 2;
// Packet flags (AV_PKT_FLAG_*), and the reader's own: a packet the decoder
// is given but makes no picture of (LeadingPictures' hide).
constexpr int key_flag = 0x1, discard_flag = 0x4, no_picture_flag = 0x10000;
// The timestamp FFmpeg writes for none (AV_NOPTS_VALUE).
constexpr long long no_pts = std::numeric_limits<long long>::min();
// How much the pipes of FFmpeg's packets and of its listing hold.
constexpr std::size_t packet_pipe_bytes = 8 * 1024 * 1024;
constexpr std::size_t listing_pipe_bytes = 1024 * 1024;
// How long a decoder library may take to close a decoder. It normally takes
// milliseconds, but AMD's can fail to return: on a Radeon 780M, closing a
// decoder while Vulkan is in use in the same process can stop part-way.
constexpr std::chrono::seconds close_timeout(10);

// The decoding's log, one for all the files of gpu_frames (its name a constant: no state).
inline const app_log::Logger logger("vml.gpu_frames");

// ------------------------------------------------------------------ binding

// The decoder libraries' Params and Info (native/gpu_frames.h), field for
// field.
struct NativeParams {
    int device;
    int codec;
    int bit_depth;
    int width;
    int height;
    int crop_x;
    int crop_y;
    int crop_w;
    int crop_h;
    int shift;
    int luma_only;
    int pool;
    const unsigned char* extradata;
    int extradata_size;
    int out_w;
    int out_h;
    int scaler;
    int widen;
    int cpu_scaling;
    int handover;
    int film_grain;
    int film_grain_kinds;
    int via_w;
    int via_h;
    int rounding;
};
// The layout above, and nvf_set_libraries with an AV2 decoder: a library
// that says another is refused (DecoderLibrary). (A software decoder built
// for dav2d, given splot, refuses AV2 videos: it finds no dav2d_ functions.)
constexpr int native_params_version = 6;

// A function of `library` that some builds of it lack: nullptr where it has
// none.
template <typename F>
F optional_function(const platform::DynamicLibrary& library, const char* name) {
    return reinterpret_cast<F>(library.find(name));
}

// A decoder library and the functions of it the app calls.
struct DecoderLibrary {
    // The Apple decoder is VideoToolbox's engine in the software decoder's
    // library (native/videotoolbox_frames.h), opened and asked by names of
    // its own; the rest of its calls are the library's.
    DecoderLibrary(const std::filesystem::path& path, std::string_view backend)
        : library(path),
          open(library.function<decltype(open)>(backend == apple_decoder ? "nvf_open_videotoolbox" : "nvf_open")),
          push(library.function<decltype(push)>("nvf_push")),
          finish(library.function<decltype(finish)>("nvf_finish")),
          pop(library.function<decltype(pop)>("nvf_pop")),
          download(library.function<decltype(download)>("nvf_download")),
          copy_luma(library.function<decltype(copy_luma)>("nvf_copy_luma")),
          release(library.function<decltype(release)>("nvf_release")),
          abort(library.function<decltype(abort)>("nvf_abort")),
          close(library.function<decltype(close)>("nvf_close")),
          error(library.function<decltype(error)>("nvf_error")),
          supports(library.function<decltype(supports)>(backend == apple_decoder ? "nvf_supports_videotoolbox"
                                                                                 : "nvf_supports")) {
        const bool amd = backend == amd_decoder || backend == media_foundation_decoder;
        if (backend == nvidia_decoder || amd) {  // pictures handed over with no CPU copy
            unimport = library.function<decltype(unimport)>("nvf_unimport");
            pin = library.function<decltype(pin)>("nvf_pin");
            unpin = library.function<decltype(unpin)>("nvf_unpin");
            download_planes = library.function<decltype(download_planes)>("nvf_download_planes");
            copy_planes = library.function<decltype(copy_planes)>("nvf_copy_planes");
            // NVIDIA's CUDA imports any export; AMD's Vulkan only one from its
            // own GPU and driver.
            if (amd) {
                import_vulkan = library.function<decltype(import_vulkan)>("nvf_import_vulkan");
            } else {
                import_memory = library.function<decltype(import_memory)>("nvf_import");
            }
        } else if (backend == vvdec_decoder) {
            // Copied on the GPU: the luma into Vulkan VMAF's memory, the whole picture into Vship's (pinned);
            // the planes into VMAF v1's, where the library has that (older builds of it do not: VMAF v1's
            // pictures then go through system memory).
            unimport = library.function<decltype(unimport)>("nvf_unimport");
            import_vulkan = library.function<decltype(import_vulkan)>("nvf_import_vulkan");
            pin = library.function<decltype(pin)>("nvf_pin");
            unpin = library.function<decltype(unpin)>("nvf_unpin");
            copy_planes = optional_function<decltype(copy_planes)>(library, "nvf_copy_planes");
        }
        // AMD's: copies the engine waits for, rather than this thread; and a slot's
        // picture in place (Windows' decoder).
        timeline = optional_function<decltype(timeline)>(library, "nvf_timeline");
        copy_luma_async = optional_function<decltype(copy_luma_async)>(library, "nvf_copy_luma_async");
        copy_planes_async = optional_function<decltype(copy_planes_async)>(library, "nvf_copy_planes_async");
        slot_texture = optional_function<decltype(slot_texture)>(library, "nvf_slot_texture");
        if (backend == software_decoder || backend == apple_decoder) {
            set_libraries = library.function<decltype(set_libraries)>("nvf_set_libraries");
            libraries_error = library.function<decltype(libraries_error)>("nvf_libraries_error");
            slot_planes = library.function<decltype(slot_planes)>("nvf_slot_planes");
            set_demuxer = optional_function<decltype(set_demuxer)>(library, "nvf_set_demuxer");
            keyframe_luma = optional_function<decltype(keyframe_luma)>(library, "nvf_keyframe_luma");
            frames_luma = optional_function<decltype(frames_luma)>(library, "nvf_frames_luma");
            list_packets = optional_function<decltype(list_packets)>(library, "nvf_list_packets");
        }
        if (backend == intel_decoder || amd) {
            scale_note = library.function<decltype(scale_note)>("nvf_scale_note");
        }
    }

    platform::DynamicLibrary library;
    void* (*open)(const NativeParams* params, char* error, int error_size);
    int (*push)(void* decoder, const unsigned char* data, int size, long long pts);
    int (*finish)(void* decoder);
    int (*pop)(void* decoder, int timeout_ms, int* slot, long long* pts);
    int (*download)(void* decoder, int slot, void* host);
    int (*copy_luma)(void* decoder, int slot, unsigned long long address, long long pitch);
    void (*release)(void* decoder, int slot);
    void (*abort)(void* decoder);
    void (*close)(void* decoder);
    int (*error)(void* decoder, char* out, int size);
    int (*supports)(int device, int codec, int bit_depth, int width, int height, char* error, int error_size);
    // NVIDIA's and AMD's, whose pictures can stay on the GPU: GPU memory
    // another API allocated, as memory copy_luma writes into (NVIDIA's
    // through CUDA, AMD's through a Vulkan device of its own, which must be
    // the exporter's GPU and driver); memory of this process page-locked for
    // its copies; a picture's planes copied each to its own place, in this
    // process's memory or in imported GPU memory.
    int (*import_memory)(void* decoder, void* handle, unsigned long long bytes, int dedicated,
                         unsigned long long* address, void** memory) = nullptr;
    int (*import_vulkan)(void* decoder, void* handle, unsigned long long bytes, unsigned memory_type,
                         const unsigned char* device_uuid, const unsigned char* driver_uuid,
                         unsigned long long* address, void** memory) = nullptr;
    void (*unimport)(void* decoder, void* memory) = nullptr;
    int (*pin)(void* decoder, void* host, unsigned long long bytes) = nullptr;
    int (*unpin)(void* decoder, void* host) = nullptr;
    int (*download_planes)(void* decoder, int slot, void* const* planes, const long long* pitches) = nullptr;
    int (*copy_planes)(void* decoder, int slot, const unsigned long long* addresses, const long long* pitches) = nullptr;
    // AMD's: the timeline semaphore its copies signal, and the copies that
    // give the value it reaches once they are done instead of waiting; a
    // slot's picture in place, as a texture (Windows' decoder only).
    int (*timeline)(void* decoder, void** win32) = nullptr;
    int (*copy_luma_async)(void* decoder, int slot, unsigned long long address, long long pitch,
                           unsigned long long* value) = nullptr;
    int (*copy_planes_async)(void* decoder, int slot, const unsigned long long* addresses, const long long* pitches,
                             unsigned long long* value) = nullptr;
    int (*slot_texture)(void* decoder, int slot, void** texture, unsigned* width, unsigned* height, int* x,
                        int* y) = nullptr;
    // The software decoder's: the libraries it decodes with (their handles),
    // and why it cannot use one of them; a slot's picture in place, in
    // system memory.
    int (*set_libraries)(void* avutil, void* avcodec, void* dav1d, void* splot) = nullptr;
    int (*libraries_error)(char* out, int size) = nullptr;
    int (*slot_planes)(void* decoder, int slot, const void** planes, long long* pitches) = nullptr;
    // Its black-bar keyframe previews (software_keyframe_luma): libavformat
    // handed over too, and a keyframe's luma decoded. Not in older builds.
    int (*set_demuxer)(void* avutil, void* avcodec, void* avformat, char* error, int error_size) = nullptr;
    int (*keyframe_luma)(const char* path, long long start_us, int (*stop)(void*),
                         unsigned char* (*target)(void*, int, int, const char*), void* context, char* error,
                         int error_size) = nullptr;
    // A preview's own frames' lumas (software_frames_luma). Not in older builds.
    int (*frames_luma)(const char* path, long long start_us, int count, int threads, int (*stop)(void*),
                       unsigned char* (*target)(void*, int, int, const char*), void* context, char* error,
                       int error_size) = nullptr;
    // A video's packets as ffprobe lists them (software_list_packets). Not in
    // older builds.
    int (*list_packets)(const char* path, const char* format_name, const PacketQuery* query, int (*stop)(void*),
                        int (*sink)(void*, const PacketFacts*, int), void* context, char* error,
                        int error_size) = nullptr;
    // Intel's and AMD's, which scale the pictures on the GPU when they can:
    // why they were scaled on the CPU instead.
    int (*scale_note)(void* decoder, char* out, int size) = nullptr;
};

// decoder_library.cpp: text a library wrote into a buffer of ours
// (buffer_text); whether the software decoder is turned off
// (software_decode_off); a decoder library's file (library_path); a
// decoder library loaded once, for the life of the process (load_decoder);
// a decoder library kept loaded, with the libraries it was handed, to the
// process's very end, for a thread left running in it: not unloaded as the
// program's statics end (keep_decoder_loaded); a decoder closed on a thread
// of its own, waited for only so long (close_decoder).
std::string buffer_text(const char* buffer, std::size_t size);
bool software_decode_off();
std::filesystem::path library_path(std::string_view backend);
const DecoderLibrary& load_decoder(std::string_view backend);
void keep_decoder_loaded(const DecoderLibrary& library);
bool close_decoder(const DecoderLibrary& library, void* handle);

// The software decoder's libraries: FFmpeg's libavutil and libavcodec with
// only the decoders it needs (LGPL, built by
// scripts/build_ffmpeg_decoders.ps1, build_ffmpeg_decoders_macos.sh), dav1d
// for AV1 (dav1d_library_path, built by scripts/build_dav1d.ps1,
// build_dav1d_macos.sh) and splot for AV2 (splot_library_path, built by
// scripts/build_splot.ps1, build_splot_macos.sh), all beside each other.
// Without dav1d, FFmpeg decodes the AV1 videos FFmpeg would decode in
// software; without splot, no AV2 video is decoded.
std::filesystem::path software_folder();
#ifdef __APPLE__
constexpr std::array<const char*, 2> ffmpeg_libraries{"libavutil.61.dylib", "libavcodec.63.dylib"};
constexpr const char* demuxer_library = "libavformat.63.dylib";
#else
constexpr std::array<const char*, 2> ffmpeg_libraries{"avutil-61.dll", "avcodec-63.dll"};
constexpr const char* demuxer_library = "avformat-63.dll";  // for keyframe previews (software_keyframe_luma)
#endif

// ------------------------------------------------------------- the packets

// A whole number in base 16 as Python's int(text, 16) reads FFmpeg's flags
// ("0x4"): its "0x" is optional.
inline std::optional<long long> hex_int(std::string_view text) {
    text = python_strip(text);
    if (text.starts_with("0x") || text.starts_with("0X")) {
        text.remove_prefix(2);
    }
    long long value = 0;
    const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), value, 16);
    if (text.empty() || error != std::errc() || end != text.data() + text.size()) {
        return std::nullopt;
    }
    return value;
}

inline long long listing_int(std::string_view text) {
    if (const std::optional<long long> value = python_int(text)) {
        return *value;
    }
    throw std::invalid_argument("invalid literal for int() with base 10: '" + std::string(text) + "'");
}

// Where a stream's packets come from, in decode order, for the feeding
// thread: FFmpeg copying them out of the file (PacketReader), or the app's
// own reader of a codec FFmpeg cannot read (Av2PacketSource).
class PacketSource {
public:
    virtual ~PacketSource() = default;
    // Starts reading. Throws platform::ProcessError.
    virtual void start() = 0;
    // The next packet to decode: its bytes into `data`, its timestamp and its
    // flags (key_flag, discard_flag, no_picture_flag). False at the end.
    // Throws GpuDecodeFailedError.
    virtual bool next(std::vector<std::uint8_t>& data, long long& pts, int& flags) = 0;
    // Stops reading; callable from another thread than next()'s, and twice.
    // next() then ends without an error.
    virtual void close() = 0;
    // The packets' time base: nothing where it is not known (after a minute
    // at most). Throws Cancelled.
    virtual std::optional<Rational> wait_time_base(const CancelToken& cancel) = 0;
};

// packet_reader.cpp: the video stream's configuration as ffprobe shows it
// (extradata); whether it is Annex B units (is_annex_b); whether a packet
// holds both an SPS and a PPS (has_parameter_sets); the configuration's
// parameter sets as Annex B units (annex_b_parameter_sets); the part of it
// a decoder is given besides the packets (configuration).
std::vector<unsigned char> extradata(const std::string& ffprobe, const std::filesystem::path& video);
bool is_annex_b(const std::vector<unsigned char>& extradata);
bool has_parameter_sets(std::string_view codec, const std::vector<std::uint8_t>& packet);
std::vector<unsigned char> annex_b_parameter_sets(std::string_view codec, const std::vector<unsigned char>& extradata);
std::vector<unsigned char> configuration(const std::string& ffprobe, const std::filesystem::path& video,
                                         std::string_view codec);

// An FFmpeg that copies the video's first video stream out of its
// container. It writes the packets to its standard output (-f data), and
// each packet's timestamp and size to a framecrc listing on a pipe served
// here. A thread reads the listing as it arrives, so neither of FFmpeg's
// outputs waits for the other.
class PacketReader : public PacketSource {
public:
    // `untimed`: a raw stream, read with `input_options` (DecodePlan::untimed).
    PacketReader(const std::string& ffmpeg, const std::filesystem::path& video, std::string_view codec,
                 const std::vector<std::string>& input_options = {}, bool untimed = false)
        : listing_pipe_("gpu-frames", listing_pipe_bytes),
          command_(packet_reader_command(ffmpeg, video, codec, listing_pipe_.path(), input_options)),
          video_(video),
          codec_(codec),
          file_name_(platform::path_text(video.filename())),
          leading_(codec),
          untimed_(untimed) {}

    // For a reader whose packets are decoded: the decoder gets the parameter
    // sets FFmpeg's own decoding uses, which starts from the stream's
    // configuration and then keeps the newest in-band ones (issue #23).
    // `ffprobe` reads the configuration where that needs it
    // (keep_stream_parameter_sets).
    void decode_with_stream_parameter_sets(const std::string& ffprobe) { ffprobe_ = ffprobe; }

    ~PacketReader() override {
        close();
        if (listing_thread_.joinable()) {
            listing_thread_.join();
        }
    }

    PacketReader(const PacketReader&) = delete;
    PacketReader& operator=(const PacketReader&) = delete;

    // Starts FFmpeg, and the thread that reads its listing. Throws
    // platform::ProcessError.
    void start() override {
        platform::ProcessOptions options;
        options.output_pipe_bytes = packet_pipe_bytes;
        options.on_error_line = [this](std::string_view line) { note_error_line(line); };
        // (Nothing once close() has said no writer will come.)
        if (const int writer = listing_pipe_.take_writer(); writer >= 0) {
            options.inherited_descriptors.push_back(writer);
        }
        ffmpeg_.emplace(platform::ChildProcess::start(command_, options));
        listing_thread_ = std::thread([this] { read_listing(); });
    }

    // start(), with FFmpeg ended or paused by `cancel`, for a read that nothing
    // else stops. next() then fails: the caller asks `cancel` why.
    void start_within(const CancelToken& cancel) {
        start();
        within_run_.emplace(cancel.attach(*ffmpeg_));
    }

    // How many packets next() has passed over or hidden (LeadingPictures).
    int leading_passed_over() const { return leading_.skipped(); }

    // The next packet to decode, in decode order: its bytes into `data`, its
    // timestamp and its flags. The leading pictures FFmpeg's decoding drops
    // are passed over (LeadingPictures). False at the end, once FFmpeg has
    // succeeded without rewriting any timestamp. Throws GpuDecodeFailedError.
    bool next(std::vector<std::uint8_t>& data, long long& pts, int& flags) override {
        while (const std::optional<Listed> item = next_listed()) {
            read_packet(*item, data);  // a packet passed over is read too, keeping the two outputs in step
            const LeadingPictures::Verdict verdict = leading_verdict(data);
            if (verdict == LeadingPictures::Verdict::skip) {
                continue;
            }
            const long long time = untimed_ ? untimed_time_ : item->pts;
            if (untimed_) {
                if (item->duration <= 0) {
                    throw GpuDecodeFailedError("a packet of the raw stream has no duration");
                }
                untimed_time_ += item->duration;
            } else if (item->pts == no_pts) {
                throw GpuDecodeFailedError("a packet has no timestamp");
            }
            if (first_ && !(item->flags & key_flag)) {
                throw GpuDecodeFailedError("the video does not start with a keyframe");
            }
            if (const std::optional<std::string> warning = timestamp_warning()) {
                throw GpuDecodeFailedError("FFmpeg rewrote the video's timestamps: " + *warning);
            }
            if (!ffprobe_.empty()) {
                keep_stream_parameter_sets(data);
            }
            first_ = false;
            pts = time;
            flags = item->flags;
            if (verdict == LeadingPictures::Verdict::hide) {
                flags |= no_picture_flag;  // decoded for what it carries; no picture expected of it
            }
            return true;
        }
        return end_of_packets();
    }

    // Ends FFmpeg, and with it the listing's thread; callable from another
    // thread than next()'s, and twice. next() then ends without an error.
    void close() override {
        closed_ = true;
        if (ffmpeg_) {
            ffmpeg_->terminate();
            ffmpeg_->wait_for(std::chrono::seconds(10));
        }
        listing_pipe_.no_writer_will_come();  // releases a listing thread still waiting for an FFmpeg
    }

    // The packets' time base, once the listing has said it: nothing when it
    // ended without saying it, or after a minute. Throws Cancelled.
    std::optional<Rational> wait_time_base(const CancelToken& cancel) override {
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(60);
        std::unique_lock lock(mutex_);
        while (!time_base_ && !listing_ended_ && std::chrono::steady_clock::now() < deadline) {
            if (!listed_.wait_for(lock, std::chrono::milliseconds(100),
                                  [this] { return time_base_.has_value() || listing_ended_; })) {
                // As in next(): FFmpeg may have ended without opening a named
                // pipe for its listing.
                lock.unlock();
                cancel.throw_if_cancelled();
                if (ffmpeg_ && ffmpeg_->wait_for(std::chrono::milliseconds(0))) {
                    listing_pipe_.no_writer_will_come();
                }
                lock.lock();
            }
        }
        return time_base_;
    }

private:
    struct Listed {
        long long pts;
        long long duration;
        long long size;
        int flags;
    };

    // The configuration the bitstream filters give the packets, as the
    // listing's header says it: "#extradata 0:       84, 0x31ed0d9d".
    struct ListedConfiguration {
        std::size_t size;
        std::uint32_t adler;  // its Adler-32, started from 0 as framecrc does
    };

    // decode_with_stream_parameter_sets's work on the packet next() returns.
    // A first packet without SPS or PPS gets the configuration's: an H.264
    // stream cut at a recovery point (mp4toannexb adds them only before an
    // IDR), or a raw or MPEG-TS stream cut where it does not repeat them.
    // HEVC and VVC from a configuration record: mp4toannexb puts the
    // configuration before every random access picture, where it would
    // replace newer in-band parameter sets the packet does not repeat; after
    // the first packet that copy is taken out again.
    void keep_stream_parameter_sets(std::vector<std::uint8_t>& data) {
        if (first_) {
            if ((codec_ == "h264" || codec_ == "hevc" || codec_ == "vvc") && !has_parameter_sets(codec_, data)) {
                const std::vector<unsigned char> sets = annex_b_parameter_sets(codec_, extradata(ffprobe_, video_));
                data.insert(data.begin(), sets.begin(), sets.end());
            }
            return;
        }
        if (codec_ != "hevc" && codec_ != "vvc") {
            return;
        }
        std::optional<ListedConfiguration> listed;
        {
            const std::lock_guard lock(mutex_);
            listed = listed_configuration_;
        }
        if (!listed || configuration_inserted_ == false) {
            return;
        }
        const std::optional<std::pair<std::size_t, std::size_t>> copy =
            find_inserted_configuration(data, codec_, listed->size, listed->adler);
        if (!copy) {
            return;
        }
        if (!configuration_inserted_) {
            // The filters insert it only from a configuration record (hvcC,
            // vvcC); an Annex B stream's passes through, and a match is then
            // the stream's own parameter sets.
            const std::vector<unsigned char> source = extradata(ffprobe_, video_);
            configuration_inserted_ = !source.empty() && !is_annex_b(source);
            if (!*configuration_inserted_) {
                return;
            }
        }
        data.erase(data.begin() + static_cast<std::ptrdiff_t>(copy->first),
                   data.begin() + static_cast<std::ptrdiff_t>(copy->second));
    }

    // The listing's next packet, waited for; nothing at its end. Throws
    // GpuDecodeFailedError when reading the listing failed.
    std::optional<Listed> next_listed() {
        std::unique_lock lock(mutex_);
        while (listing_.empty() && !listing_ended_) {
            if (!listed_.wait_for(lock, std::chrono::milliseconds(200),
                                  [this] { return !listing_.empty() || listing_ended_; })) {
                // If FFmpeg ended without opening a named pipe for its
                // listing, it is opened here, so that the wait for it ends.
                // (A socket pair's end went with FFmpeg: this does nothing.)
                lock.unlock();
                if (ffmpeg_ && ffmpeg_->wait_for(std::chrono::milliseconds(0))) {
                    listing_pipe_.no_writer_will_come();
                }
                lock.lock();
            }
        }
        if (!listing_.empty()) {
            const Listed item = listing_.front();
            listing_.pop_front();
            return item;
        }
        if (listing_error_) {
            try {
                std::rethrow_exception(listing_error_);
            } catch (const GpuDecodeFailedError&) {
                throw;
            } catch (const std::exception& error) {
                throw GpuDecodeFailedError(std::string("reading FFmpeg's packet list failed: ") + error.what());
            }
        }
        return std::nullopt;
    }

    // Reads `item`'s bytes from FFmpeg's packets into `data`.
    void read_packet(const Listed& item, std::vector<std::uint8_t>& data) {
        if (item.size < 0 || item.size > INT_MAX) {
            throw GpuDecodeFailedError("FFmpeg listed a packet of " + std::to_string(item.size) + " bytes");
        }
        data.resize(static_cast<std::size_t>(item.size));
        for (std::size_t filled = 0; filled < data.size();) {
            const std::size_t count = ffmpeg_->read(data.data() + filled, data.size() - filled);
            if (count == 0) {
                throw GpuDecodeFailedError("FFmpeg's packets ended before its packet list");
            }
            filled += count;
        }
    }

    // What becomes of the packet `data` (LeadingPictures): fed, passed over
    // as one of the leading pictures FFmpeg's decoding drops, or fed to give
    // no picture (hide). Throws GpuDecodeFailedError for one it refuses.
    LeadingPictures::Verdict leading_verdict(const std::vector<std::uint8_t>& data) {
        const LeadingPictures::Verdict verdict = leading_.take(data);
        if ((verdict == LeadingPictures::Verdict::skip || verdict == LeadingPictures::Verdict::hide) &&
            leading_.skipped() == 1) {
            logger.info(file_name_ + ": the RASL pictures after the random access picture it starts with are " +
                        (verdict == LeadingPictures::Verdict::skip ? "not decoded" : "decoded but not shown") +
                        ", as FFmpeg's decoding drops them");
        }
        if (verdict == LeadingPictures::Verdict::refuse) {
            throw GpuDecodeFailedError(
                "a video starting at a picture whose leading pictures are not followed here (an HEVC RASL picture "
                "with parameter sets, or a VVC gradual decoding refresh)");
        }
        return verdict;
    }

    // The listing's thread: reads each packet's timestamp, size and flags,
    // and checks that the decode times go up.
    void read_listing() {
        try {
            listing_pipe_.connect();
            std::optional<long long> last_dts;
            std::string unread;
            std::vector<char> buffer(64 * 1024);
            while (true) {
                const std::size_t count = listing_pipe_.read(buffer.data(), buffer.size());
                unread.append(buffer.data(), count);
                std::size_t start = 0;
                for (std::size_t end = unread.find('\n'); end != std::string::npos; end = unread.find('\n', start)) {
                    take_listing_line(std::string_view(unread).substr(start, end - start), last_dts);
                    start = end + 1;
                }
                unread.erase(0, start);
                if (count == 0) {
                    if (!unread.empty()) {
                        take_listing_line(unread, last_dts);  // a last line without its line ending
                    }
                    break;
                }
            }
        } catch (...) {  // passed on to next(), which throws it
            const std::lock_guard lock(mutex_);
            listing_error_ = std::current_exception();
        }
        listing_pipe_.close();
        const std::lock_guard lock(mutex_);
        listing_ended_ = true;
        listed_.notify_all();
    }

    // One line of the listing: "stream, dts, pts, duration, size, crc", then
    // the packet's flags ("F=0x4") when they are not just "keyframe".
    void take_listing_line(std::string_view line, std::optional<long long>& last_dts) {
        line = python_strip(line);
        if (line.starts_with('#')) {
            take_header_line(line);
            return;
        }
        std::vector<std::string_view> fields;
        for (std::size_t start = 0;;) {
            const std::size_t comma = line.find(',', start);
            fields.push_back(python_strip(line.substr(start, comma == std::string_view::npos ? comma : comma - start)));
            if (comma == std::string_view::npos) {
                break;
            }
            start = comma + 1;
        }
        if (fields.size() < 6 || fields[0].empty() ||
            !std::all_of(fields[0].begin(), fields[0].end(), [](char c) { return c >= '0' && c <= '9'; })) {
            return;
        }
        int flags = key_flag;
        const auto printed = std::find_if(fields.begin() + 6, fields.end(),
                                          [](std::string_view field) { return field.starts_with("F="); });
        if (printed != fields.end()) {
            const std::optional<long long> value = hex_int(printed->substr(2));
            if (!value) {
                throw std::invalid_argument("invalid literal for int() with base 16: '" +
                                            std::string(printed->substr(2)) + "'");
            }
            flags = static_cast<int>(*value);
        }
        // A decode time that does not go up is one FFmpeg's muxer rewrote (to
        // the previous one, and the presentation time with it). It is caught
        // here, with the packet, because FFmpeg's warning about it can come
        // only after a run that stopped early has already used the packet.
        // Codecs copied with made-up decode times (setts: H.264, HEVC, VVC) never
        // have one.
        const long long dts = listing_int(fields[1]);
        if (dts != no_pts) {
            if (last_dts && dts <= *last_dts) {
                throw GpuDecodeFailedError("the video's decode timestamps do not go up");
            }
            last_dts = dts;
        }
        const Listed listed{listing_int(fields[2]), listing_int(fields[3]), listing_int(fields[4]), flags};
        const std::lock_guard lock(mutex_);
        listing_.push_back(listed);
        listed_.notify_all();
    }

    // A line of the listing's header: "#tb 0: 1/1000" says the time base of
    // the packets' timestamps, "#extradata 0: 84, 0x31ed0d9d" the size and
    // Adler-32 of their configuration (ListedConfiguration).
    void take_header_line(std::string_view line) {
        static const std::regex configuration_line(R"(#extradata 0: *(\d+), *0x([0-9a-f]+))");
        static const std::regex time_base_line(R"(#tb 0: (\d+)/(\d+))");
        std::match_results<std::string_view::const_iterator> match;
        if (std::regex_search(line.begin(), line.end(), match, configuration_line,
                              std::regex_constants::match_continuous)) {
            const std::optional<long long> size = python_int(match.str(1));
            const std::optional<long long> adler = hex_int(match.str(2));
            if (size && adler && *size > 0 && *adler >= 0 && *adler <= 0xFFFFFFFFLL) {
                const std::lock_guard lock(mutex_);
                listed_configuration_ =
                    ListedConfiguration{static_cast<std::size_t>(*size), static_cast<std::uint32_t>(*adler)};
            }
            return;
        }
        if (!std::regex_search(line.begin(), line.end(), match, time_base_line,
                               std::regex_constants::match_continuous)) {
            return;
        }
        const std::optional<long long> numerator = python_int(match.str(1));
        const std::optional<long long> denominator = python_int(match.str(2));
        if (!numerator || !denominator || *denominator == 0) {
            throw GpuDecodeFailedError("FFmpeg reported a time base of " + match.str(1) + "/" + match.str(2));
        }
        const long long divisor = std::gcd(*numerator, *denominator);
        const std::lock_guard lock(mutex_);
        time_base_ = Rational{*numerator / divisor, *denominator / divisor};
        listed_.notify_all();
    }

    // FFmpeg's error output, as its thread reads it: its start is kept for
    // messages, and its first warning about timestamps noted.
    void note_error_line(std::string_view written) {
        const std::string text = replace_invalid_utf8(written);
        // Without its context's address or a pipe's process number, which
        // differ from run to run (repeatable_ffmpeg_text): the line can end up
        // in a video's notes, which two runs must give alike.
        const std::string line = repeatable_ffmpeg_text(python_rstrip(text));
        const std::lock_guard lock(mutex_);
        if (error_lines_.size() < 50) {
            error_lines_.push_back(line);
        }
        if (!timestamp_warning_ && warns_of_changed_timestamps(line)) {
            timestamp_warning_ = line;
        }
    }

    std::optional<std::string> timestamp_warning() {
        const std::lock_guard lock(mutex_);
        return timestamp_warning_;
    }

    // The end of the start of FFmpeg's error output, for messages.
    std::string error_text() {
        const std::lock_guard lock(mutex_);
        std::string joined;
        for (std::size_t i = 0; i < error_lines_.size(); ++i) {
            joined += (i > 0 ? "\n" : "") + error_lines_[i];
        }
        return last_characters(std::string(python_strip(joined)), 500);
    }

    // After the listing's last packet: checks that FFmpeg succeeded and did
    // not rewrite any timestamps.
    bool end_of_packets() {
        const int code = ffmpeg_ ? ffmpeg_->wait() : 0;
        if (ffmpeg_) {
            ffmpeg_->standard_error();  // waits for its error output to end, so that every warning has been read
        }
        if (closed_) {
            return false;
        }
        if (const std::optional<std::string> warning = timestamp_warning()) {
            throw GpuDecodeFailedError("FFmpeg rewrote the video's timestamps: " + *warning);
        }
        if (code != 0 || first_) {
            // No packets at all is a failure too: FFmpeg can exit with 0 when
            // it refused to open an output.
            const std::string errors = error_text();
            throw GpuDecodeFailedError("FFmpeg failed copying the video's packets (exit code " + platform::exit_code_text(code) +
                                       ")" + (errors.empty() ? "" : ": " + errors));
        }
        return false;
    }

    platform::InboundPipe listing_pipe_;
    std::vector<std::string> command_;
    std::mutex mutex_;
    std::condition_variable listed_;
    std::deque<Listed> listing_;
    bool listing_ended_ = false;
    std::optional<Rational> time_base_;  // once the listing's header has said it
    std::exception_ptr listing_error_;
    std::vector<std::string> error_lines_;
    std::optional<std::string> timestamp_warning_;
    bool first_ = true;
    std::filesystem::path video_;
    std::string codec_;
    std::string ffprobe_;  // decode_with_stream_parameter_sets: empty when not asked
    std::optional<ListedConfiguration> listed_configuration_;  // the listing's "#extradata" line
    std::optional<bool> configuration_inserted_;  // whether the filter put it in, once a copy is found
    std::string file_name_;  // for the log
    LeadingPictures leading_;  // what of the video's start is passed over
    bool untimed_ = false;
    long long untimed_time_ = 0;  // an untimed stream's next packet's time: the durations so far
    std::atomic<bool> closed_{false};
    // After what its error thread uses (note_error_line), so that it goes first.
    std::optional<platform::ChildProcess> ffmpeg_;
    std::optional<CancelToken::Attached> within_run_;  // after FFmpeg, so that it goes first
    std::thread listing_thread_;
};

}  // namespace vml::frames_parts
