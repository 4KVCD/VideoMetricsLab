#include "vml/gpu_frames.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <charconv>
#include <chrono>
#include <climits>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <deque>
#include <exception>
#include <future>
#include <limits>
#include <map>
#include <sstream>
#include <mutex>
#include <new>
#include <numeric>
#include <regex>
#include <set>
#include <system_error>
#include <thread>
#include <tuple>

#include <miniz.h>

#include "vml/app_log.h"
#include "vml/append.h"
#include "vml/av2_stream.h"
#include "vml/ffmpeg_log.h"
#include "vml/ffmpeg_tools.h"
#include "vml/ffprobe.h"
#include "vml/film_grain_detect.h"
#include "vml/film_grain_scoring.h"
#include "vml/grain_feed.h"
#include "vml/frame_sync.h"
#include "vml/hevc.h"
#include "vml/model_select.h"
#include "vml/number_format.h"
#include "vml/packet_listing.h"
#include "vml/platform/library.h"
#include "vml/platform/pipe.h"
#include "vml/platform/process.h"
#include "vml/platform/system.h"
#include "vml/python_text.h"
#include "vml/size_changes.h"
#include "vml/vmaf_cuda.h"
#include "scale_filter.h"

namespace vml {

namespace {

// For each codec FFmpeg names: the decoders' number for it (NVIDIA's
// cudaVideoCodec; for VVC and FFV1, which NVIDIA's decoder does not have,
// the app's own), the bitstream filters that turn the container's packets
// into what the decoder's parser reads, and whether the GPUs' decoders are
// used for it (NVIDIA's would take VP9, but it is untried; MPEG-2 is decoded
// in software, gpu_decodes_exactly). Apple's decoder takes VP9 as well
// (decodes_codec).
//
// H.264, HEVC and VVC get Annex B start codes (mp4toannexb), and the
// decoder the parameter sets FFmpeg's own decoding uses: the stream's
// configuration first, then the newest in-band ones. The configuration put
// before every keyframe (dump_extra, and HEVC's and VVC's mp4toannexb)
// replaced a newer in-band PPS where a keyframe does not repeat it (a
// Blu-ray stream's changing PPS, issue #23), and the pictures up to the next
// parameter sets were decoded wrongly. PacketReader takes those copies out
// again, and gives a first packet without parameter sets the
// configuration's (decode_with_stream_parameter_sets). AV1's packets are
// already in its low-overhead OBU format, and its sequence header goes to
// the parser separately. MPEG-2's sequence header, which a container may
// keep only in its configuration, is put before every keyframe too. VP9's
// packets need nothing, and FFV1's configuration goes to its decoder
// separately (configuration()).
//
// H.264's, HEVC's and VVC's packets are given decode times that count up from far
// below any presentation time (setts). Matroska stores presentation times
// only, and FFmpeg's demuxer gives most of a VVC stream's packets decode
// times equal to their presentation times, out of order, and the rest none;
// an HEVC stream copy cut at an open-GOP random access point starts with
// leading pictures that have no times at all. FFmpeg's stream copy then
// "repairs" the times by overwriting the presentation times of the pictures
// after them, but the packet listing needs those as they are. The decoders
// are given presentation times only; the listing's check that decode times
// go up (take_listing_line) always passes these made-up ones.
struct Codec {
    std::string_view name;
    int number;
    std::string_view filters;
    bool gpu;
};
constexpr Codec codecs[] = {
    {"h264", 4, "h264_mp4toannexb,setts=pts=PTS:dts=N-1000000000", true},
    {"hevc", 8, "hevc_mp4toannexb,setts=pts=PTS:dts=N-1000000000", true},
    {"av1", 11, "", true},
    {"vvc", 100, "vvc_mp4toannexb,setts=pts=PTS:dts=N-1000000000", false},
    {"vp9", 10, "", false},
    {"mpeg2video", 1, "dump_extra=freq=keyframe", false},
    {"ffv1", 101, "", false},
    {"av2", 102, "", false},  // read by the app's own AV2 reader (av2_stream.h), FFmpeg having no AV2
};

const Codec* find_codec(std::string_view name) {
    const auto found =
        std::find_if(std::begin(codecs), std::end(codecs), [&](const Codec& codec) { return codec.name == name; });
    return found == std::end(codecs) ? nullptr : found;
}

// The bit depths of the pixel formats FFmpeg decodes these codecs to: 4:2:0
// only, as 4:2:2 and 4:4:4 are not decoded here. 0 for any other.
int depth_of(std::string_view pix_fmt) {
    if (pix_fmt == "yuv420p" || pix_fmt == "yuvj420p") {
        return 8;
    }
    if (pix_fmt == "yuv420p10le" || pix_fmt == "yuv420p10be") {
        return 10;
    }
    return 0;
}

// The app's scaling algorithms, as the decoders' filters number them
// (native/scale/scale_filter.h).
int scaler_number(std::string_view algorithm) {
    if (algorithm == "bilinear") {
        return 0;
    }
    if (algorithm == "lanczos") {
        return 2;
    }
    if (algorithm == "spline") {
        return 3;
    }
    return 1;  // bicubic
}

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
// How long closing a stream waits for its feeding thread to stop.
constexpr std::chrono::seconds feeder_timeout(30);

std::atomic<int> stuck_closes{0};

const app_log::Logger logger("vml.gpu_frames");

// ------------------------------------------------------------------ scaling

// The scale check's picture, and the sizes it is scaled to: up (the widest)
// and down. Each makes bicubic row filters of another tap count (4, 8, 12),
// the counts FFmpeg's arm64 builds pick their row code by. All even, so
// their chroma planes stack whole.
constexpr int check_width = 96, check_height = 64;
constexpr std::array<std::pair<int, int>, 3> check_sizes{{{150, 100}, {52, 34}, {40, 26}}};
constexpr int stack_width = check_sizes[0].first;
constexpr int stack_height = check_height + check_sizes[0].second + check_sizes[1].second + check_sizes[2].second;

// FFmpeg's own made-up 4:2:0 picture at `depth` bits and the check sizes'
// scales of it, as `ffmpeg`'s scale filter makes them, in one frame, one
// above the other, each padded to the widest; nothing if FFmpeg did not
// make it (`why` says why). The picture is left-sited, as H.264's and
// HEVC's are by default: FFmpeg 9's scale filter scales chroma centred
// whatever the siting (it sets each picture's to its in_chroma_loc option,
// unspecified), as the decoders do, while an FFmpeg that kept the siting
// would scale it otherwise and fail the check.
std::optional<std::string> check_picture(const std::string& ffmpeg, const std::string& algorithm, int depth,
                                         std::string& why) {
    const std::string format = depth > 8 ? "yuv420p10le" : "yuv420p";
    const std::string top = std::to_string(1 << depth);  // every value, with hard steps between them
    const auto size = [](int width, int height) { return std::to_string(width) + ":" + std::to_string(height); };
    const std::string flags = ":flags=" + algorithm;
    std::string graph =
        "color=c=black:s=" + std::to_string(check_width) + "x" + std::to_string(check_height) + ":r=1:d=1,format=" +
        format + ",geq=lum='mod(X*X*7+Y*13+X*Y*3," + top + ")':cb='mod(X*29+Y*Y*5," + top + ")':cr='mod((X+Y)*(X+3)," +
        top + ")',setparams=chroma_location=left,split=" + std::to_string(check_sizes.size() + 1) + "[in]";
    std::string stack = "[in]pad=" + size(stack_width, check_height) + "[in2];";
    std::string stacked = "[in2]";
    for (std::size_t i = 0; i < check_sizes.size(); ++i) {
        const auto [width, height] = check_sizes[i];
        const std::string name = "s" + std::to_string(i);
        graph += "[" + name + "]";
        stack += "[" + name + "]scale=" + size(width, height) + flags + ",pad=" + size(stack_width, height) + "[" +
                 name + "p];";
        stacked += "[" + name + "p]";
    }
    graph += ";" + stack + stacked + "vstack=" + std::to_string(check_sizes.size() + 1) + "[out]";
    // The picture as the bytes FFmpeg writes (run_program reads lines), read
    // on a thread of its own, as run_program reads.
    platform::ChildProcess child = platform::ChildProcess::start(
        {ffmpeg, "-hide_banner", "-nostdin", "-v", "error", "-filter_complex", graph, "-map", "[out]", "-frames:v", "1",
         "-f", "rawvideo", "-pix_fmt", format, "pipe:1"});
    std::string made;
    std::thread reader([&child, &made] { made = platform::read_to_end(child); });
    if (!child.wait_for(std::chrono::seconds(30))) {
        child.terminate();
    }
    const int exit_code = child.wait();
    reader.join();
    const std::size_t luma = static_cast<std::size_t>(stack_width) * stack_height * bytes_per_sample(depth);
    if (exit_code != 0 || made.size() != luma * 3 / 2) {
        why = "FFmpeg did not make the check's picture (" + std::to_string(made.size()) + " bytes, exit code " +
              platform::exit_code_text(exit_code) + "): " + repeatable_ffmpeg_text(child.standard_error());
        return std::nullopt;
    }
    return made;
}

// Whether `made`, check_picture's frame at `depth` bits, holds the pictures
// the decoders' scaler makes with `algorithm`, rounded as `rounding` says
// (scale_filter.h). `why` says where they first differ.
bool scaled_as_decoders(const std::string& made, const std::string& algorithm, int depth, Rounding rounding,
                        std::string& why) {
    const std::size_t sample = bytes_per_sample(depth);
    const std::size_t luma = static_cast<std::size_t>(stack_width) * stack_height * sample;
    const auto* frame = reinterpret_cast<const std::uint8_t*>(made.data());
    const int scaler = scaler_number(algorithm);
    for (int plane = 0; plane < 3; ++plane) {
        const bool chroma = plane > 0;
        const int sub = chroma ? 1 : 0;
        const std::size_t pitch = static_cast<std::size_t>(stack_width >> sub) * sample;
        const std::uint8_t* start = frame + (plane == 0 ? 0 : luma + (plane - 1) * luma / 4);
        const int width = check_width >> sub, height = check_height >> sub;
        int row = height;
        for (const auto& [out_w, out_h] : check_sizes) {
            const int ow = (out_w + sub) >> sub, oh = (out_h + sub) >> sub;
            const Filter along = plane_filter(width, ow, scaler, false), down = plane_filter(height, oh, scaler, true);
            std::vector<std::uint8_t> ours(static_cast<std::size_t>(ow) * oh * sample);
            ScaleScratch scratch;
            scale_plane(start, pitch, sample, depth > 8, 0, WIDEN_NONE, width, height, along, down,
                        plane_rounding(rounding, out_h, chroma), ours.data(), ow, oh, 0, scratch);
            for (int y = 0; y < oh; ++y) {
                const std::uint8_t* theirs = start + static_cast<std::size_t>(row + y) * pitch;
                if (std::memcmp(theirs, ours.data() + static_cast<std::size_t>(y) * ow * sample, ow * sample) != 0) {
                    why = std::to_string(depth) + "-bit " + "YUV"[plane] + " plane scaled to " +
                          std::to_string(out_w) + "x" + std::to_string(out_h) + ", from row " + std::to_string(y);
                    return false;
                }
            }
            row += oh;
        }
    }
    return true;
}

// How `ffmpeg`'s scale filter rounds the pictures the decoders give when
// they scale with `algorithm` (native/scale/scale_filter.h: swscale's own
// arithmetic, as FFmpeg 9's x86 and arm64 builds and its C code run it); nothing where
// it scales otherwise, say a later version whose scaler changed: FFmpeg then
// scales. Found once for each FFmpeg and algorithm, at 8 and 10 bits.
std::optional<Rounding> ffmpeg_column_rounding(const std::string& ffmpeg, const std::string& algorithm) {
    static std::mutex mutex;
    static std::map<std::pair<std::string, std::string>, std::optional<Rounding>> found;
    const std::lock_guard<std::mutex> lock(mutex);
    const auto key = std::pair(ffmpeg, algorithm);
    if (const auto known = found.find(key); known != found.end()) {
        return known->second;
    }
    std::string why;
    std::optional<Rounding> rounding;
    try {
        if (const std::optional<std::string> eight = check_picture(ffmpeg, algorithm, 8, why)) {
            std::string why_not_c;
            if (scaled_as_decoders(*eight, algorithm, 8, ROUNDING_X86, why)) {
                rounding = ROUNDING_X86;
            } else if (scaled_as_decoders(*eight, algorithm, 8, ROUNDING_C, why_not_c)) {
                rounding = ROUNDING_C;  // or arm64's, the same at 8 bits
            }
        }
        if (rounding) {
            const std::optional<std::string> ten = check_picture(ffmpeg, algorithm, 10, why);
            std::string why_not_arm64;
            if (!ten) {
                rounding.reset();
            } else if (!scaled_as_decoders(*ten, algorithm, 10, *rounding, why)) {
                if (rounding == ROUNDING_C && scaled_as_decoders(*ten, algorithm, 10, ROUNDING_ARM64, why_not_arm64)) {
                    rounding = ROUNDING_ARM64;
                } else {
                    rounding.reset();
                }
            }
        }
    } catch (const platform::ProcessError& error) {
        rounding.reset();
        why = error.what();
    }
    if (rounding == ROUNDING_X86) {
        logger.info("The decoders scale as this FFmpeg's scale filter does (" + algorithm + ")");
    } else if (rounding == ROUNDING_C) {
        logger.info("The decoders scale as this FFmpeg's scale filter does (" + algorithm +
                    ", 8-bit pictures rounded as swscale's C code rounds them)");
    } else if (rounding == ROUNDING_ARM64) {
        logger.info("The decoders scale as this FFmpeg's scale filter does (" + algorithm +
                    ", pictures rounded as swscale's arm64 code rounds them)");
    } else {
        logger.warning("This FFmpeg's scale filter scales differently from the decoders (" + algorithm + ": " + why +
                       "), so it scales the videos the decoders would");
    }
    found.emplace(key, rounding);
    return rounding;
}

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

// Text a library wrote into a buffer of ours, up to its terminating zero.
std::string buffer_text(const char* buffer, std::size_t size) {
    const char* const end = std::find(buffer, buffer + size, '\0');
    return replace_invalid_utf8(std::string_view(buffer, static_cast<std::size_t>(end - buffer)));
}

bool software_decode_off() {
    return ascii_lower(platform::environment_variable(software_decode_variable).value_or("")) == "ffmpeg";
}

std::filesystem::path library_path(std::string_view backend) {
    const std::string_view name = backend == media_foundation_decoder ? "mf_frames" : gpu_decoder(backend).library;
    if (name.empty()) {
        throw std::invalid_argument("there is no decoder " + std::string(backend));
    }
    return resource_folder() / "native" / platform::shared_library_name(std::string(name));
}

// The software decoder's libraries: FFmpeg's libavutil and libavcodec with
// only the decoders it needs (LGPL, built by
// scripts/build_ffmpeg_decoders.ps1, build_ffmpeg_decoders_macos.sh), dav1d
// for AV1 (dav1d_library_path, built by scripts/build_dav1d.ps1,
// build_dav1d_macos.sh) and splot for AV2 (splot_library_path, built by
// scripts/build_splot.ps1, build_splot_macos.sh), all beside each other.
// Without dav1d, FFmpeg decodes the AV1 videos FFmpeg would decode in
// software; without splot, no AV2 video is decoded.
std::filesystem::path software_folder() { return resource_folder() / "tools" / "ffmpeg"; }
#ifdef __APPLE__
constexpr std::array<const char*, 2> ffmpeg_libraries{"libavutil.61.dylib", "libavcodec.63.dylib"};
constexpr const char* demuxer_library = "libavformat.63.dylib";
#else
constexpr std::array<const char*, 2> ffmpeg_libraries{"avutil-61.dll", "avcodec-63.dll"};
constexpr const char* demuxer_library = "avformat-63.dll";  // for keyframe previews (software_keyframe_luma)
#endif

// Loads a decoder library once, and keeps it for the life of the process.
// Throws GpuDecodeUnavailableError when it is not bundled or will not load.
const DecoderLibrary& load_decoder(std::string_view backend) {
    static std::mutex mutex;
    static std::map<std::string, std::unique_ptr<DecoderLibrary>, std::less<>> loaded;
    // The libraries the software decoder is given, kept loaded with it. Each
    // is loaded by its path, which finds the libraries it needs beside it.
    // Loaded once: the Apple decoder, which shares its library, is given the
    // same.
    static std::vector<platform::DynamicLibrary> software_libraries;
    static std::optional<std::array<void*, 4>> software_handles;
    const std::lock_guard lock(mutex);
    if (const auto found = loaded.find(backend); found != loaded.end()) {
        return *found->second;
    }
    if (backend == software_decoder && software_decode_off()) {
        throw GpuDecodeUnavailableError(std::string(software_decode_variable) + " is set to ffmpeg");
    }
    const std::filesystem::path path = library_path(backend);
    std::error_code ignored;
    if (!std::filesystem::is_regular_file(path, ignored)) {
        throw GpuDecodeUnavailableError("the frame decoder (" + platform::path_text(path.filename()) +
                                        ") is not bundled");
    }
    std::unique_ptr<DecoderLibrary> library;
    try {
        library = std::make_unique<DecoderLibrary>(path, backend);
    } catch (const platform::LibraryError& error) {
        throw GpuDecodeUnavailableError(std::string("the GPU frame decoder could not be loaded: ") + error.what());
    }
    // One built for another Params layout would read the fields it is given
    // as other ones: one older than the film grain fields would never read
    // them, and add the grain whatever the video is scored with.
    if (const auto version = optional_function<int (*)()>(library->library, "nvf_params_version");
        version == nullptr || version() != native_params_version) {
        throw GpuDecodeUnavailableError("the frame decoder (" + platform::path_text(path.filename()) +
                                        ") is out of date: build it again (scripts/build_gpu_frames.ps1)");
    }
    if (backend == software_decoder || backend == apple_decoder) {
        if (!software_handles) {
            software_libraries.reserve(4);  // never moved: the decoder keeps their handles
            std::array<void*, 4> handles{};
            const std::array<std::filesystem::path, 4> paths{software_folder() / ffmpeg_libraries[0],
                                                             software_folder() / ffmpeg_libraries[1],
                                                             dav1d_library_path(), splot_library_path()};
            for (std::size_t i = 0; i < paths.size(); ++i) {
                if (std::filesystem::is_regular_file(paths[i], ignored)) {
                    try {
                        software_libraries.emplace_back(paths[i]);
                        handles[i] = software_libraries.back().native_handle();
                    } catch (const platform::LibraryError& error) {
                        // The decoder then refuses what it would need it for (nvf_supports).
                        logger.info("The software decoder cannot use " + platform::path_text(paths[i].filename()) +
                                    ": " + error.what());
                    }
                }
            }
            software_handles = handles;
        }
        const std::array<void*, 4>& handles = *software_handles;
        // What it cannot use, it refuses. (The library binds them once, for
        // both decoders.)
        if (library->set_libraries(handles[0], handles[1], handles[2], handles[3]) != 0) {
            std::array<char, 512> said{};
            library->libraries_error(said.data(), static_cast<int>(said.size()));
            logger.info("The software decoder: " + buffer_text(said.data(), said.size()));
        }
    }
    return *loaded.emplace(std::string(backend), std::move(library)).first->second;
}

// The plan as the decoder libraries take it, `rounding` how the FFmpeg the
// app runs rounds a scaled picture; `handover` asks AMD's decoder to keep
// its pictures on the GPU (NVIDIA's always does).
NativeParams native_params(const DecodePlan& plan, Rounding rounding, int device, int pool,
                           const std::vector<unsigned char>& extradata, bool handover = false) {
    const auto [out_w, out_h] = plan.output_size();
    return NativeParams{device,
                        find_codec(plan.codec)->number,
                        plan.bit_depth,
                        plan.width,
                        plan.height,
                        plan.crop_x,
                        plan.crop_y,
                        plan.crop_w,
                        plan.crop_h,
                        plan.shift,
                        plan.luma_only ? 1 : 0,
                        pool,
                        extradata.empty() ? nullptr : extradata.data(),
                        static_cast<int>(extradata.size()),
                        out_w,
                        out_h,
                        scaler_number(plan.scaler),
                        plan.widen,
                        0,  // cpu_scaling: Intel's and AMD's tests only
                        handover ? 1 : 0,
                        plan.film_grain,
                        static_cast<int>(plan.film_grain_kinds),
                        plan.via_w,
                        plan.via_h,
                        rounding};
}

// Closes a decoder on a thread of its own, waited for only so long: a close
// that never returned would hang the whole run at its end, scores and all
// (AMD's decoder did, after failing on 10-bit H.264, which it is no longer
// given). A decoder that does not close is left open, and counted. Whether
// it closed.
bool close_decoder(const DecoderLibrary& library, void* handle) {
    struct Closing {
        std::mutex mutex;
        std::condition_variable closed_signal;
        bool closed = false;
    };
    const auto closing = std::make_shared<Closing>();
    std::thread closer([&library, handle, closing] {
        library.close(handle);
        const std::lock_guard lock(closing->mutex);
        closing->closed = true;
        closing->closed_signal.notify_all();
    });
    std::unique_lock lock(closing->mutex);
    const bool closed = closing->closed_signal.wait_for(lock, close_timeout, [&] { return closing->closed; });
    lock.unlock();
    if (closed) {
        closer.join();
    } else {
        closer.detach();  // the library stays loaded, so the thread may go on
        ++stuck_closes;
    }
    return closed;
}

// ------------------------------------------------------------- the packets

// A whole number in base 16 as Python's int(text, 16) reads FFmpeg's flags
// ("0x4"): its "0x" is optional.
std::optional<long long> hex_int(std::string_view text) {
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

long long listing_int(std::string_view text) {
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

std::vector<unsigned char> extradata(const std::string& ffprobe, const std::filesystem::path& video);

// Whether a stream's configuration (extradata) is Annex B units, as a raw or
// MPEG-TS stream's is, rather than a configuration record (avcC, hvcC, vvcC).
bool is_annex_b(const std::vector<unsigned char>& extradata) {
    return extradata.size() >= 4 && extradata[0] == 0 && extradata[1] == 0 &&
           (extradata[2] == 1 || (extradata[2] == 0 && extradata[3] == 1));
}

// Whether an H.264, HEVC or VVC packet in Annex B form holds both an SPS and
// a PPS.
bool has_parameter_sets(std::string_view codec, const std::vector<std::uint8_t>& packet) {
    const auto [sps_type, pps_type] = codec == "h264" ? std::pair{7, 8} : codec == "hevc" ? std::pair{33, 34}
                                                                                          : std::pair{15, 16};
    bool sps = false;
    bool pps = false;
    // Each unit starts after a 00 00 01 start code (a 4-byte one ends the same way).
    for (std::size_t at = 0; at + 4 < packet.size(); ++at) {
        if (packet[at] == 0 && packet[at + 1] == 0 && packet[at + 2] == 1) {
            const int type = codec == "h264"   ? packet[at + 3] & 0x1F
                             : codec == "hevc" ? hevc_unit::type_of(packet[at + 3])
                                               : packet[at + 4] >> 3;
            sps = sps || type == sps_type;
            pps = pps || type == pps_type;
            at += 2;
        }
    }
    return sps && pps;
}

// The parameter sets of a stream's configuration (`extradata`) as Annex B
// units, for a first packet without them: H.264's (h264_parameter_sets),
// or HEVC's and VVC's when they are Annex B already (from a raw or MPEG-TS
// stream). A configuration record of HEVC or VVC gives nothing: from one,
// mp4toannexb puts the configuration before the first random access picture
// itself.
std::vector<unsigned char> annex_b_parameter_sets(std::string_view codec, const std::vector<unsigned char>& extradata) {
    if (codec == "h264") {
        return h264_parameter_sets(extradata);
    }
    return is_annex_b(extradata) ? extradata : std::vector<unsigned char>();
}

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

// The video stream's configuration (FFmpeg's extradata), as ffprobe shows
// it; empty when there is none or it cannot be read.
std::vector<unsigned char> extradata(const std::string& ffprobe, const std::filesystem::path& video) {
    std::vector<std::string> command = ffprobe_command_start(ffprobe);
    command.insert(command.end(), {"-select_streams", std::string(video_stream), "-show_entries", "stream=extradata",
                                   "-show_data", "-of", "default=noprint_wrappers=1", input_path(video)});
    const std::optional<platform::ProcessOutput> output =
        platform::finished_program(command, std::chrono::seconds(60));
    if (!output) {
        return {};
    }
    const auto is_hex = [](char c) { return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'); };
    const auto nibble = [](char c) { return c <= '9' ? c - '0' : c - 'a' + 10; };
    std::vector<unsigned char> data;
    for (const std::string_view listed : python_splitlines(output->standard_output)) {
        // A line of the dump: "00000010: 0160 0000 0300 0000  .`......".
        const std::string_view line = python_strip(listed);
        if (line.size() < 10 || !std::all_of(line.begin(), line.begin() + 8, is_hex) || line.substr(8, 2) != ": ") {
            continue;
        }
        std::string hex;
        for (std::size_t at = 10;;) {
            std::size_t run = 0;
            while (run < 4 && at + run < line.size() && is_hex(line[at + run])) {
                ++run;
            }
            if (run < 2) {
                break;
            }
            hex.append(line.substr(at, run));
            at += run;
            if (at < line.size() && line[at] == ' ') {
                ++at;
            }
        }
        for (std::size_t i = 0; i + 1 < hex.size(); i += 2) {
            data.push_back(static_cast<unsigned char>(nibble(hex[i]) * 16 + nibble(hex[i + 1])));
        }
    }
    return data;
}

// The part of the stream's configuration a decoder is given besides the
// packets: AV1's sequence header OBUs (its av1C box without the box's own
// 4-byte header, as FFmpeg's NVDEC decoder gives them to NVIDIA's parser),
// or FFV1's configuration record (which a version 3 stream needs to read its
// frames).
std::vector<unsigned char> configuration(const std::string& ffprobe, const std::filesystem::path& video,
                                         std::string_view codec) {
    if (codec == "av1") {
        std::vector<unsigned char> data = extradata(ffprobe, video);
        if (data.size() > 4 && (data[0] & 0x80)) {
            return std::vector<unsigned char>(data.begin() + 4, data.end());
        }
        return {};
    }
    return codec == "ffv1" ? extradata(ffprobe, video) : std::vector<unsigned char>();
}

}  // namespace

std::string decoding_failed_status(const GpuDecodeFailedError& error, std::string_view instead) {
    const std::string what = error.backend() == software_decoder ? "Decoding in VideoMetricsLab" : "GPU decoding";
    return what + " failed (" + std::string(without_full_stop(error.what())) + "); decoding " + std::string(instead) +
           " instead…";
}

namespace {

// distrust_gpu_decoding's state: the first reason, once tripped; and whether vvdec-vulkan was turned off
// (turn_off_vvdec_vulkan)
std::mutex distrust_mutex;
std::optional<std::string> distrust_reason;
bool vvdec_off = false;
bool range_seek_off = false;

}  // namespace

bool vvdec_wanted(bool gpu_decode, bool vvc_on_gpu) {
    return gpu_decode && vvc_on_gpu && !vvdec_turned_off();
}

void turn_off_vvdec_vulkan(const std::string& reason) {
    const std::lock_guard lock(distrust_mutex);
    if (!vvdec_off) {
        vvdec_off = true;
        logger.warning("vvdec-vulkan, the GPU's VVC decoder, refused or failed (" + reason +
                       "): the rest of this run decodes VVC with VVdeC on the CPU");
    }
}

bool vvdec_turned_off() {
    const std::lock_guard lock(distrust_mutex);
    return vvdec_off;
}

bool vvdec_vulkan_bundled() {
    std::error_code missing;
    return std::filesystem::is_regular_file(library_path(vvdec_decoder), missing);
}

void distrust_gpu_decoding(const std::string& reason) {
    const std::lock_guard lock(distrust_mutex);
    if (!distrust_reason) {
        distrust_reason = reason;
        logger.warning("The GPU's video decoding failed (" + reason + "): nothing more of this run decodes on the GPU");
    }
}

std::optional<std::string> gpu_decoding_distrusted() {
    const std::lock_guard lock(distrust_mutex);
    return distrust_reason;
}

void trust_gpu_decoding() {
    const std::lock_guard lock(distrust_mutex);
    distrust_reason.reset();
    vvdec_off = false;
    range_seek_off = false;
}

bool range_seek_turned_off() {
    if (platform::environment_variable("VML_RANGE_SEEK").value_or("") == "0") {
        return true;
    }
    const std::lock_guard lock(distrust_mutex);
    return range_seek_off;
}

void turn_off_range_seek(const std::string& reason) {
    logger.info("Ranges are decoded from the video's start for the rest of this run: " + reason);
    const std::lock_guard lock(distrust_mutex);
    range_seek_off = true;
}

std::size_t DecodePlan::frame_bytes() const {
    const auto [columns, rows] = output_size();
    const auto sample = static_cast<std::size_t>(bytes_per_sample());
    const auto w = static_cast<std::size_t>(columns), h = static_cast<std::size_t>(rows);
    const std::size_t luma = w * h * sample;
    if (luma_only) {
        return luma;
    }
    return luma + 2 * ((w + 1) / 2) * ((h + 1) / 2) * sample;
}

DecodePlan plan_decode(const VideoInfo& info, const std::optional<CropBox>& crop, int shift, bool luma_only,
                       const std::optional<std::pair<int, int>>& size, const std::string& algorithm) {
    const std::string codec = ascii_lower(info.codec_name);
    if (find_codec(codec) == nullptr) {
        throw GpuDecodeUnavailableError((info.codec_name.empty() ? "this codec" : info.codec_name) +
                                        " is decoded by FFmpeg");
    }
    const FilmGrainScoring grain = effective_film_grain(info);
    const bool software_only = only_the_app_adds(grain);
    if (info.is_raw_stream() && !decoded_by_the_app(info)) {
        // A raw stream's packets have no timestamps to check the pictures
        // by, only their count (DecodePlan::untimed); FFmpeg decodes it,
        // but VVC, which VVdeC decodes.
        throw GpuDecodeUnavailableError("a raw stream is decoded by FFmpeg");
    }
    const int depth = depth_of(ascii_lower(info.pix_fmt));
    if (depth == 0) {
        throw GpuDecodeUnavailableError((info.pix_fmt.empty() ? "this pixel format" : info.pix_fmt) +
                                        " is decoded by FFmpeg");
    }
    if (info.width <= 0 || info.height <= 0) {
        throw GpuDecodeUnavailableError("the video's size is unknown");
    }
    if (info.width % 2 != 0 || info.height % 2 != 0) {
        // The decoders refuse it only once started (NVIDIA's decodes to an
        // even size), so the pass would start, fail and be made again.
        throw GpuDecodeUnavailableError("an odd-sized video is decoded by FFmpeg");
    }
    DecodePlan plan;
    plan.codec = codec;
    plan.bit_depth = depth;
    plan.width = info.width;
    plan.height = info.height;
    if (!crop || crop->is_noop(info.width, info.height)) {
        plan.crop_w = info.width;
        plan.crop_h = info.height;
    } else {
        // FFmpeg's crop filter keeps a 4:2:0 crop on whole chroma samples:
        // its left and top edges move to the even sample at or before them,
        // and an odd width or height loses its last column or row.
        plan.crop_x = crop->x & ~1;
        plan.crop_y = crop->y & ~1;
        plan.crop_w = crop->w & ~1;
        plan.crop_h = crop->h & ~1;
    }
    if (plan.crop_w <= 0 || plan.crop_h <= 0 || plan.crop_x + plan.crop_w > info.width ||
        plan.crop_y + plan.crop_h > info.height) {
        throw GpuDecodeUnavailableError("the crop is outside the picture");
    }
    std::tie(plan.out_w, plan.out_h) = size.value_or(std::pair(plan.crop_w, plan.crop_h));
    if (plan.out_w <= 0 || plan.out_h <= 0) {
        throw GpuDecodeUnavailableError("the size it is scaled to is empty");
    }
    if (info.resample_via) {
        std::tie(plan.via_w, plan.via_h) = *info.resample_via;
        if (plan.via_w <= 0 || plan.via_h <= 0) {
            throw GpuDecodeUnavailableError("the size it is scaled to first is empty");
        }
        // The decoders keep a crop on even samples; FFmpeg scales back to the crop's own size.
        if (crop && !crop->is_noop(info.width, info.height) && ((crop->x | crop->y | crop->w | crop->h) & 1) != 0) {
            throw GpuDecodeUnavailableError("a resolution test with an odd crop is scaled by FFmpeg");
        }
    }
    plan.shift = depth > 8 ? shift : 0;
    plan.luma_only = luma_only;
    plan.scaler = is_scaler(algorithm) ? algorithm : std::string(default_scaler);
    plan.film_grain = decoder_film_grain(grain);
    plan.film_grain_kinds = grain.kinds;
    plan.software_only = software_only;
    plan.untimed = info.is_raw_stream();
    return plan;
}

// VP9 is Apple's too: VideoToolbox decodes it where the Mac's hardware does
// (the library asks it), through libavcodec's vp9 decoder with its
// videotoolbox hwaccel, as `-hwaccel videotoolbox` does.
bool decodes_codec(std::string_view codec, std::string_view backend) {
    const Codec* found = find_codec(codec);
    return found != nullptr &&
           (backend == software_decoder || found->gpu || (backend == vvdec_decoder && codec == "vvc") ||
            (backend == apple_decoder && codec == "vp9"));
}

bool software_decoder_bundled() {
    std::error_code ignored;
    if (software_decode_off() || !std::filesystem::is_regular_file(library_path(software_decoder), ignored)) {
        return false;
    }
    return std::all_of(ffmpeg_libraries.begin(), ffmpeg_libraries.end(), [&](const char* name) {
        return std::filesystem::is_regular_file(software_folder() / name, ignored);
    });
}

namespace {

// The software decoder's library, given libavformat for keyframe previews
// on first use (not before: the scoring processes, which load the library
// too, never need it); null with why where it cannot be.
const DecoderLibrary* keyframe_library(std::string& why) {
    static std::mutex mutex;
    static std::vector<platform::DynamicLibrary> libraries;  // kept loaded with it
    static const DecoderLibrary* ready = nullptr;
    static std::optional<std::string> refusal;
    const std::lock_guard lock(mutex);
    if (!ready && !refusal) {
        try {
            const DecoderLibrary& library = load_decoder(software_decoder);
            if (library.set_demuxer == nullptr || library.keyframe_luma == nullptr) {
                refusal = "the software decoder is out of date: build it again (scripts/build_gpu_frames.ps1)";
            } else {
                // Loaded again by their paths, which hands back the modules already loaded
                libraries.reserve(3);
                for (const char* name : {ffmpeg_libraries[0], ffmpeg_libraries[1], demuxer_library}) {
                    libraries.emplace_back(software_folder() / name);
                }
                std::array<char, 512> said{};
                if (library.set_demuxer(libraries[0].native_handle(), libraries[1].native_handle(),
                                        libraries[2].native_handle(), said.data(), static_cast<int>(said.size())) == 0) {
                    ready = &library;
                } else {
                    refusal = buffer_text(said.data(), said.size());
                }
            }
        } catch (const GpuDecodeUnavailableError& error) {
            refusal = error.what();
        } catch (const platform::LibraryError& error) {
            refusal = std::string("FFmpeg's libavformat could not be loaded: ") + error.what();
        }
    }
    if (refusal) {
        why = *refusal;
    }
    return ready;
}

// software_keyframe_luma's callbacks, as the library calls them: no
// exception may leave them.
struct KeyframeCalls {
    const std::function<bool()>& stop;
    const std::function<unsigned char*(int, int, std::string_view)>& target;
};

int keyframe_stop(void* context) {
    try {
        return static_cast<const KeyframeCalls*>(context)->stop() ? 1 : 0;
    } catch (...) {
        return 1;
    }
}

unsigned char* keyframe_target(void* context, int width, int height, const char* pix_fmt) {
    try {
        return static_cast<const KeyframeCalls*>(context)->target(width, height, pix_fmt);
    } catch (...) {
        return nullptr;
    }
}

// What nvf_keyframe_luma's or nvf_frames_luma's status means
KeyframeLuma keyframe_luma_result(int status) {
    switch (status) {
    case nvf_frame:
        return KeyframeLuma::picture;
    case nvf_end:
        return KeyframeLuma::none;
    case nvf_aborted:
        return KeyframeLuma::stopped;
    default:
        return KeyframeLuma::refused;
    }
}

// software_list_packets' callbacks, as the library calls them: no
// exception may leave them (one stops the read, which ffprobe then does).
struct PacketCalls {
    const std::function<bool()>& stop;
    const std::function<bool(const PacketFacts*, int)>& sink;
};

int packets_stop(void* context) {
    try {
        return static_cast<const PacketCalls*>(context)->stop() ? 1 : 0;
    } catch (...) {
        return 1;
    }
}

int packets_sink(void* context, const PacketFacts* packets, int count) {
    try {
        return static_cast<const PacketCalls*>(context)->sink(packets, count) ? 0 : 1;
    } catch (...) {
        return 1;
    }
}

// The last closed-loop keyframe of AV2 video `video` at or before picture
// `picture` (a unit's number, av2_stream.h): where a decoding that must give
// that picture starts. No form indexes its keyframes: av2::closed_keyframes
// scans for them. The units come in decoding order, but a closed-loop
// keyframe's picture is shown before any later unit's, so its number is its
// picture's. Nothing where none is; throws GpuDecodeFailedError where the
// video cannot be read.
std::optional<av2::TemporalUnit> av2_keyframe_at_or_before(const std::filesystem::path& video, long long picture) {
    std::shared_ptr<const std::vector<av2::TemporalUnit>> keyframes;
    try {
        keyframes = av2::closed_keyframes(video);
    } catch (const av2::Av2StreamError& error) {
        throw GpuDecodeFailedError(std::string("the AV2 video could not be read: ") + error.what());
    }
    const auto after =
        std::upper_bound(keyframes->begin(), keyframes->end(), picture,
                         [](long long number, const av2::TemporalUnit& unit) { return number < unit.number; });
    if (after == keyframes->begin()) {
        return std::nullopt;
    }
    return *std::prev(after);
}

// A software decoder closed (close_decoder) when it goes, the picture it
// lent given back first.
class OpenDecoder {
public:
    OpenDecoder(const DecoderLibrary& library, void* handle) : library_(library), handle_(handle) {}
    ~OpenDecoder() {
        if (slot_) {
            library_.release(handle_, *slot_);
        }
        close_decoder(library_, handle_);
    }
    OpenDecoder(const OpenDecoder&) = delete;
    OpenDecoder& operator=(const OpenDecoder&) = delete;

    void* handle() const { return handle_; }
    void lent(int slot) { slot_ = slot; }
    std::string error() const {
        std::array<char, 512> said{};
        library_.error(handle_, said.data(), static_cast<int>(said.size()));
        const std::string text = buffer_text(said.data(), said.size());
        return text.empty() ? "the software decoder failed" : text;
    }

private:
    const DecoderLibrary& library_;
    void* handle_;
    std::optional<int> slot_;
};

// Writes the luma plane `plane` (rows `pitch` bytes apart) of a picture of
// `depth` bits into `luma` at 8 bits, as the software decoder's FFmpeg writes
// a keyframe's (write_plane_luma in native/software_frames.cpp): deeper
// samples (16-bit words, the value in the low bits) shifted down.
void write_luma_bytes(const std::uint8_t* plane, std::ptrdiff_t pitch, int width, int height, int depth,
                      unsigned char* luma) {
    const auto row_samples = static_cast<std::size_t>(width);
    for (int row = 0; row < height; ++row) {
        const std::uint8_t* const source = plane + static_cast<std::ptrdiff_t>(row) * pitch;
        unsigned char* const out = luma + static_cast<std::size_t>(row) * row_samples;
        if (depth == 8) {
            std::memcpy(out, source, row_samples);
            continue;
        }
        for (std::size_t at = 0; at < row_samples; ++at) {
            const unsigned value = source[2 * at] | (unsigned{source[2 * at + 1]} << 8);
            out[at] = static_cast<unsigned char>(value >> (depth - 8));
        }
    }
}

// av2_keyframe_luma's work, which may throw what plan_decode, the AV2
// reader and the decoder throw.
KeyframeLuma decode_av2_keyframe(const VideoInfo& info, double start, const std::function<bool()>& stop,
                                 const std::function<unsigned char*(int, int, std::string_view)>& target,
                                 std::string& why) {
    const Rational rate = frame_rate(info);
    const long long picture =
        std::llround(start * static_cast<double>(rate.numerator) / static_cast<double>(rate.denominator));
    const std::optional<av2::TemporalUnit> keyframe = av2_keyframe_at_or_before(info.path, picture);
    if (!keyframe) {
        return KeyframeLuma::none;
    }
    // The coded picture, without its grain, at the video's own size: as the
    // previews fed to the decoder were (run_fed_previews), and in the layout
    // the scorer's planes are lent in (shift 6: 10 bits in the low bits)
    VideoInfo coded = info;
    coded.with_film_grain = false;
    coded.resample_via.reset();
    const DecodePlan plan = plan_decode(coded, std::nullopt, 6, true, std::nullopt, "");
    const DecoderLibrary& library = load_decoder(software_decoder);
    av2::Reader reader(info.path);
    reader.seek(*keyframe);  // the settings it carries put in after its sequence header
    const std::optional<av2::TemporalUnit> unit = reader.next();
    if (!unit) {
        why = "its keyframe could not be read";
        return KeyframeLuma::refused;
    }
    if (stop()) {
        return KeyframeLuma::stopped;
    }
    // Two slots: the picture is queued by finish, on this thread, before any is taken
    const NativeParams params = native_params(plan, ROUNDING_X86, 0, 2, {});
    std::array<char, 1024> said{};
    void* const handle = library.open(&params, said.data(), static_cast<int>(said.size()));
    if (handle == nullptr) {
        why = buffer_text(said.data(), said.size());
        return KeyframeLuma::refused;
    }
    OpenDecoder decoder(library, handle);
    if (library.push(handle, unit->data.data(), static_cast<int>(unit->data.size()), 0) != 0 ||
        library.finish(handle) != 0) {
        why = decoder.error();
        return KeyframeLuma::refused;
    }
    int slot = 0;
    long long pts = 0;
    int code = 0;
    while ((code = library.pop(handle, 100, &slot, &pts)) == nvf_timeout) {
        if (stop()) {
            return KeyframeLuma::stopped;
        }
    }
    if (code != nvf_frame) {
        why = code == nvf_end ? "its keyframe gave no picture to show" : decoder.error();
        return KeyframeLuma::refused;
    }
    decoder.lent(slot);
    std::array<const void*, 3> planes{};
    std::array<long long, 3> pitches{};
    if (library.slot_planes(handle, slot, planes.data(), pitches.data()) != 0) {
        why = decoder.error();
        return KeyframeLuma::refused;
    }
    const auto [width, height] = plan.output_size();
    unsigned char* const luma = target(width, height, plan.bit_depth > 8 ? "yuv420p10le" : "yuv420p");
    if (luma == nullptr) {
        why = "its luma is not taken as it is";
        return KeyframeLuma::refused;
    }
    write_luma_bytes(static_cast<const std::uint8_t*>(planes[0]), static_cast<std::ptrdiff_t>(pitches[0]), width,
                     height, plan.bit_depth, luma);
    return KeyframeLuma::picture;
}

}  // namespace

PacketsRead software_list_packets(const std::filesystem::path& path, const std::string& format_name,
                                  const PacketQuery& query, const std::function<bool()>& stop,
                                  const std::function<bool(const PacketFacts*, int)>& sink, std::string& why) {
    const DecoderLibrary* library = keyframe_library(why);
    if (library == nullptr) {
        return PacketsRead::refused;
    }
    if (library->list_packets == nullptr) {
        why = "the software decoder is out of date: build it again (scripts/build_gpu_frames.ps1)";
        return PacketsRead::refused;
    }
    PacketCalls calls{stop, sink};
    std::array<char, 512> said{};
    const int result =
        library->list_packets(platform::path_text(path).c_str(), format_name.c_str(), &query, packets_stop,
                              packets_sink, &calls, said.data(), static_cast<int>(said.size()));
    why = buffer_text(said.data(), said.size());
    switch (result) {
    case nvf_end:
        return PacketsRead::read;
    case nvf_aborted:
        return PacketsRead::stopped;
    default:
        return PacketsRead::refused;
    }
}

KeyframeLuma software_keyframe_luma(const std::filesystem::path& path, long long start_us,
                                    const std::function<bool()>& stop,
                                    const std::function<unsigned char*(int, int, std::string_view)>& target,
                                    std::string& why) {
    const DecoderLibrary* library = keyframe_library(why);
    if (library == nullptr) {
        return KeyframeLuma::refused;
    }
    KeyframeCalls calls{stop, target};
    std::array<char, 512> said{};
    const int result = library->keyframe_luma(platform::path_text(path).c_str(), start_us, keyframe_stop,
                                              keyframe_target, &calls, said.data(), static_cast<int>(said.size()));
    why = buffer_text(said.data(), said.size());
    return keyframe_luma_result(result);
}

KeyframeLuma software_frames_luma(const std::filesystem::path& path, long long start_us, int count, int threads,
                                  const std::function<bool()>& stop,
                                  const std::function<unsigned char*(int, int, std::string_view)>& target,
                                  std::string& why) {
    const DecoderLibrary* library = keyframe_library(why);
    if (library == nullptr) {
        return KeyframeLuma::refused;
    }
    if (library->frames_luma == nullptr) {
        why = "the software decoder is out of date: build it again (scripts/build_gpu_frames.ps1)";
        return KeyframeLuma::refused;
    }
    KeyframeCalls calls{stop, target};
    std::array<char, 512> said{};
    const int result = library->frames_luma(platform::path_text(path).c_str(), start_us, count, threads, keyframe_stop,
                                            keyframe_target, &calls, said.data(), static_cast<int>(said.size()));
    why = buffer_text(said.data(), said.size());
    return keyframe_luma_result(result);
}

KeyframeLuma av2_keyframe_luma(const VideoInfo& info, double start, const std::function<bool()>& stop,
                               const std::function<unsigned char*(int, int, std::string_view)>& target,
                               std::string& why) {
    try {
        return decode_av2_keyframe(info, start, stop, target, why);
    } catch (const GpuDecodeUnavailableError& error) {  // a layout, depth or size the decoder does not take
        why = error.what();
    } catch (const GpuDecodeFailedError& error) {
        why = error.what();
    } catch (const av2::Av2StreamError& error) {
        why = std::string("the AV2 video could not be read: ") + error.what();
    }
    return KeyframeLuma::refused;
}

bool decoder_available(std::string_view backend) { return !decoder_unavailable_reason(backend); }

std::optional<std::string> decoder_unavailable_reason(std::string_view backend) {
    try {
        load_decoder(backend);
        return std::nullopt;
    } catch (const GpuDecodeUnavailableError& error) {
        return error.what();
    }
}

bool can_hand_over(const DecodePlan& plan, std::string_view backend) {
    const HandOver hand_over = gpu_decoder(backend).hand_over;
    return hand_over == HandOver::always || (hand_over == HandOver::when_unscaled && !plan.scaled() && plan.widen == 0);
}

bool vvdec_takes(const DecodePlan& plan) {
    const unsigned grain_not_h274 = plan.film_grain_kinds & ~unsigned(film_grain_h274 | film_grain_h274_model_1);
    return plan.codec == "vvc" && can_hand_over(plan, vvdec_decoder) && !(plan.film_grain != 0 && grain_not_h274);
}

bool vvdec_chosen(const DecodePlan& plan, bool wanted) {
    return wanted && vvdec_takes(plan) && decoder_available(vvdec_decoder);
}

VvdecUse vvdec_use(bool test_chosen, bool reference_chosen, bool cpu_metrics_beside) {
    return {test_chosen, reference_chosen, test_chosen && !reference_chosen && !cpu_metrics_beside};
}

bool can_lend_planes(const DecodePlan& plan, std::string_view backend) {
    // native/software_frames.cpp's nvf_slot_planes: the pictures nvf_download copies as they are.
    return backend == software_decoder && !plan.scaled() && plan.widen == 0 && (plan.bit_depth <= 8 || plan.shift != 0);
}

bool hands_over_textures(std::string_view backend) {
    if (backend != amd_decoder) {
        return false;
    }
    try {
        return load_decoder(media_foundation_decoder).slot_texture != nullptr;
    } catch (const GpuDecodeUnavailableError&) {
        return false;
    }
}

std::pair<std::vector<std::string>, std::string> software_codecs() { return decoder_codecs(software_decoder); }

std::pair<std::vector<std::string>, std::string> decoder_codecs(std::string_view backend) {
    const DecoderLibrary* library = nullptr;
    try {
        library = &load_decoder(backend);
    } catch (const GpuDecodeUnavailableError& error) {
        return {{}, error.what()};
    }
    std::vector<std::string> decodes;
    std::string why;
    for (const Codec& codec : codecs) {
        if (!decodes_codec(codec.name, backend)) {
            continue;
        }
        std::array<char, 512> error{};
        if (library->supports(0, codec.number, 8, 64, 64, error.data(), static_cast<int>(error.size())) != 0) {
            decodes.emplace_back(codec.name);
        } else if (why.empty()) {
            why = buffer_text(error.data(), error.size());
        }
    }
    return {decodes, decodes.empty() ? why : std::string()};
}

std::filesystem::path dav1d_library_path() {
#ifdef __APPLE__
    return software_folder() / "libdav1d.dylib";  // scripts/build_dav1d_macos.sh
#else
    return software_folder() / "dav1d.dll";
#endif
}

std::filesystem::path splot_library_path() {
#ifdef __APPLE__
    return software_folder() / "libsplot.dylib";  // scripts/build_splot_macos.sh
#else
    static const bool v3 = platform::cpu_runs_x86_64_v3();
    return software_folder() / (v3 ? "splot.dll" : "splot-x86-64-v2.dll");
#endif
}

std::pair<bool, std::string> decoder_supports(int device, const DecodePlan& plan, std::string_view backend) {
    if (!decodes_codec(plan.codec, backend)) {
        return {false, plan.codec + " is not decoded by the " + std::string(backend) + " decoder"};
    }
    if (plan.software_only && backend != software_decoder && backend != vvdec_decoder) {
        return {false, "only VideoMetricsLab's VVC decoders add the H.274 film grain the video is scored with"};
    }
    if (plan.via_w > 0 && !gpu_decoder(backend).scales_in_two_steps) {
        return {false, "this decoder does not scale in two steps; FFmpeg scales it"};
    }
    const DecoderLibrary* library = nullptr;
    try {
        library = &load_decoder(backend);
    } catch (const GpuDecodeUnavailableError& error) {
        return {false, error.what()};
    }
    if (backend == nvidia_decoder && !chosen_cuda_device()) {
        return {false, "the GPU chosen is not one CUDA lists"};
    }
    // A decoder's yes holds while the process runs, and asking costs: AMD's opens a decoder session and Windows' own
    // an MFT each time, NVIDIA's builds its CUDA context the first time (70-90 ms on an RTX 5090). Each video's pass
    // asks for both of its videos. A no is asked again, as a driver's passing failure may give one.
    using Question = std::tuple<std::string, int, std::string, int, int, int>;
    static std::mutex asked_mutex;
    static std::set<Question> answered_yes;
    const int library_device = decoder_device(backend, device);
    const Question question{std::string(backend), library_device, plan.codec, plan.bit_depth, plan.width, plan.height};
    {
        const std::lock_guard lock(asked_mutex);
        if (answered_yes.contains(question)) {
            return {true, {}};
        }
    }
    std::array<char, 512> error{};
    const int ok = library->supports(library_device, find_codec(plan.codec)->number, plan.bit_depth, plan.width,
                                     plan.height, error.data(), static_cast<int>(error.size()));
    if (ok != 0) {
        const std::lock_guard lock(asked_mutex);
        answered_yes.insert(question);
    }
    return {ok != 0, buffer_text(error.data(), error.size())};
}

int decoder_device(std::string_view backend, int device) {
    if (backend == amd_decoder || backend == media_foundation_decoder) {
        const std::optional<unsigned> adapter = d3d11va_adapter_used();
        return adapter ? static_cast<int>(*adapter) : -1;
    }
    if (backend == nvidia_decoder) {
        return chosen_cuda_device().value_or(-1);  // the GPU chosen, as for libvmaf's CUDA code
    }
    return device;
}

bool nvidia_decodes_10bit_h264() {
    DecodePlan plan;
    plan.codec = "h264";
    plan.bit_depth = 10;
    plan.width = 1920;
    plan.height = 1080;
    return decoder_supports(0, plan, nvidia_decoder).first;
}

std::optional<std::string> scaling_refusal(const DecodePlan& plan, const std::string& ffmpeg) {
    if (!plan.scaled()) {
        return std::nullopt;
    }
    // The filters the decoders would make for each step (luma along and
    // down, then chroma); none where swscale would cascade.
    const int scaler = scaler_number(plan.scaler);
    std::vector<std::pair<int, int>> sizes{{plan.crop_w, plan.crop_h}};
    if (plan.via_w > 0) {
        sizes.emplace_back(plan.via_w, plan.via_h);
    }
    sizes.push_back(plan.output_size());
    for (std::size_t step = 0; step + 1 < sizes.size(); ++step) {
        const auto [w, h] = sizes[step];
        const auto [out_w, out_h] = sizes[step + 1];
        const std::array<std::array<int, 3>, 4> filters{{{w, out_w, 0},
                                                         {h, out_h, 1},
                                                         {(w + 1) / 2, (out_w + 1) / 2, 0},
                                                         {(h + 1) / 2, (out_h + 1) / 2, 1}}};
        for (const auto& [from, to, vertical] : filters) {
            if (plane_filter(from, to, scaler, vertical != 0).taps == 0) {
                return "so large a downscale is left to FFmpeg, which makes it in two steps";
            }
        }
    }
    if (!ffmpeg_column_rounding(ffmpeg, plan.scaler)) {
        return "this FFmpeg's scale filter scales differently from the decoders";
    }
    return std::nullopt;
}

std::optional<std::string> decoder_here(const std::optional<std::string>& hwaccel) {
    if (!hwaccel) {
        return software_decoder_bundled() ? std::optional(std::string(software_decoder)) : std::nullopt;
    }
    const GpuDecoder* decoder = decoder_of_hwaccel(*hwaccel);
    return decoder && !decoder->library.empty() ? std::optional(std::string(decoder->name)) : std::nullopt;
}

std::future<void> warm_apple_decoder(std::string_view decoder) {
    if (decoder != apple_decoder) {
        return {};
    }
    return std::async(std::launch::async, [] { warm_video_toolbox(); });
}

std::future<void> warm_apple_decoder(const HardwareDecoding& decoding) {
    const bool apple =
        decoder_here(decoding.source) == apple_decoder || decoder_here(decoding.distorted) == apple_decoder;
    return warm_apple_decoder(apple ? apple_decoder : std::string_view());
}

namespace {

std::mutex refused_mutex;
std::set<std::pair<std::filesystem::path, std::filesystem::path>>& refused_pairs() {
    static std::set<std::pair<std::filesystem::path, std::filesystem::path>> pairs;
    return pairs;
}

}  // namespace

namespace {

std::mutex repeats_mutex;
std::map<std::filesystem::path, bool>& repeats_known() {
    static std::map<std::filesystem::path, bool> known;
    return known;
}

}  // namespace

std::optional<bool> timestamps_repeat_known(const std::filesystem::path& file) {
    const std::lock_guard lock(repeats_mutex);
    const auto found = repeats_known().find(file);
    return found == repeats_known().end() ? std::nullopt : std::optional(found->second);
}

void note_timestamps_repeat(const std::filesystem::path& file, bool repeats) {
    const std::lock_guard lock(repeats_mutex);
    repeats_known()[file] = repeats;
}

bool timestamps_repeat_early(const std::string& ffprobe, const std::filesystem::path& file,
                             const std::function<bool()>& stop) {
    std::mutex& mutex = repeats_mutex;
    std::map<std::filesystem::path, bool>& known = repeats_known();
    {
        const std::lock_guard lock(mutex);
        if (const auto found = known.find(file); found != known.end()) {
            return found->second;
        }
    }
    // A file that is not there has no answer either: no process is started to find that out (each would take
    // ~15 ms, and the failure is not remembered).
    if (std::error_code missing; !std::filesystem::exists(file, missing)) {
        return false;
    }
    // ffprobe's packet listing, of the times as stored. Given FFmpeg (Video Compare and stills have only it),
    // the ffprobe beside it; with none there, FFmpeg's framecrc of a stream copy ("stream, dts, pts, duration,
    // size, crc" a packet), whose muxing may have mended some of them. The video stream the app reads (V: not
    // cover art).
    std::string tool = ffprobe;
    const std::filesystem::path given = platform::path_from_text(ffprobe);
    const std::string program = ascii_lower(platform::path_text(given.stem()));
    if (program.find("ffprobe") == std::string::npos && program.find("ffmpeg") != std::string::npos) {
        std::string stem = platform::path_text(given.stem());
        stem.replace(ascii_lower(stem).find("ffmpeg"), 6, "ffprobe");
        const std::filesystem::path beside =
            given.parent_path() / platform::path_from_text(stem + platform::path_text(given.extension()));
        std::error_code missing;
        if (given.has_parent_path() ? std::filesystem::exists(beside, missing)
                                    : platform::find_on_path(platform::path_text(beside)).has_value()) {
            tool = platform::path_text(beside);
        }
    }
    const bool probe = ascii_lower(platform::path_text(platform::path_from_text(tool).stem())).find("ffprobe") !=
                       std::string::npos;
    const std::vector<std::string> command =
        probe ? std::vector<std::string>{tool, "-v", "error", "-select_streams", std::string(video_stream),
                                         "-read_intervals", "%+#240", "-show_entries", "packet=pts", "-of", "csv=p=0",
                                         input_path(file)}
              : std::vector<std::string>{tool, "-v", "error", "-nostdin", "-i", input_path(file), "-map",
                                         "0:" + std::string(video_stream), "-c", "copy", "-frames:v", "240", "-f",
                                         "framecrc", "-"};
    // ffprobe's listing in this process where FFmpeg here reads the file as it does (list_packets_here)
    std::optional<std::string> listed;
    if (probe) {
        PacketListing listing;
        listing.film_grain_option = false;
        listing.read_intervals = "%+#240";
        listing.entries = {"pts"};
        listed = packets_listed_here(file, {}, listing, [&stop] { return stop && stop(); });
        if (!listed && stop && stop()) {
            return false;  // stopped: no answer
        }
    }
    if (!listed) {
        std::optional<platform::ProcessOutput> output;
        try {
            platform::ProcessOutput read = platform::run_program(command, std::chrono::seconds(20), {}, stop);
            if (!read.timed_out && !read.stopped) {
                output = std::move(read);
            }
        } catch (const platform::ProcessError&) {
            // not started: no answer
        }
        if (!output || output->exit_code != 0) {
            return false;  // no answer: asked again next time, not remembered as one
        }
        listed = std::move(output->standard_output);
    }
    std::vector<long long> times;
    std::istringstream lines(*listed);
    for (std::string line; std::getline(lines, line);) {
        if (!probe) {
            if (line.starts_with("#")) {
                continue;
            }
            // The third field: the packet's presentation time.
            std::size_t at = 0;
            for (int field = 0; field < 2 && at != std::string::npos; ++field) {
                at = line.find(',', at);
                at = at == std::string::npos ? at : at + 1;
            }
            if (at == std::string::npos) {
                continue;
            }
            const std::size_t end = line.find(',', at);
            line = line.substr(at, end == std::string::npos ? std::string::npos : end - at);
        }
        const std::string_view value = python_strip(line);
        if (value.empty() || !std::all_of(value.begin(), value.end(), [](char c) {
                return (c >= '0' && c <= '9') || c == '-';
            })) {
            continue;  // N/A: a raw stream's, or a packet without one
        }
        const long long time = std::stoll(std::string(value));
        if (time != std::numeric_limits<long long>::min()) {  // framecrc's way of saying none
            times.push_back(time);
        }
    }
    // A time repeated where a frame's time is missing beside it: two pictures put on one time and the next
    // time left empty, as a broken stream copy leaves them. Not two fields of a picture coded apart, which
    // share a time with none missing, nor a variable frame rate, which repeats none.
    std::ranges::sort(times);
    bool repeats = false;
    const auto distinct_end = std::unique(times.begin(), times.end());
    const auto repeated = static_cast<long long>(times.size()) - (distinct_end - times.begin());
    if (repeated > 0 && distinct_end - times.begin() >= 3) {
        std::vector<long long> gaps;
        for (auto it = times.begin(); it + 1 != distinct_end; ++it) {
            gaps.push_back(*(it + 1) - *it);
        }
        std::vector<long long> sorted_gaps = gaps;
        std::ranges::nth_element(sorted_gaps, sorted_gaps.begin() + static_cast<std::ptrdiff_t>(sorted_gaps.size() / 2));
        const long long usual = sorted_gaps[sorted_gaps.size() / 2];
        repeats = usual > 0 && std::ranges::any_of(gaps, [usual](long long gap) { return 2 * gap >= 3 * usual; });
    }
    const std::lock_guard lock(mutex);
    known[file] = repeats;
    return repeats;
}

bool says_timestamps_repeat(std::string_view message) {
    return message.find("packets repeat timestamps") != std::string_view::npos;
}

void note_app_decoding_refused(const std::filesystem::path& source, const std::filesystem::path& distorted) {
    const std::lock_guard lock(refused_mutex);
    refused_pairs().emplace(source, distorted);
}

bool app_decoding_refused(const std::filesystem::path& source, const std::filesystem::path& distorted) {
    const std::lock_guard lock(refused_mutex);
    return refused_pairs().contains({source, distorted});
}

std::optional<std::pair<std::string, std::string>> decoders_here(const HardwareDecoding& decoding) {
    std::vector<std::string> decoders;
    for (const std::optional<std::string>& accel : {decoding.source, decoding.distorted}) {
        const std::optional<std::string> decoder = decoder_here(accel);
        if (!decoder) {
            return std::nullopt;
        }
        decoders.push_back(*decoder);
    }
    if (decoders[0] != decoders[1] && decoders[0] != software_decoder && decoders[1] != software_decoder) {
        return std::nullopt;  // two GPU makers' decoders
    }
    return std::pair(decoders[0], decoders[1]);
}

bool downloads_at_once(const std::string& source_decoder, const std::string& test_decoder) {
    return gpu_decoder(source_decoder).streams_share_no_memory && gpu_decoder(test_decoder).streams_share_no_memory;
}

std::vector<unsigned char> h264_parameter_sets(const std::vector<unsigned char>& extradata) {
    if (is_annex_b(extradata)) {
        return extradata;  // a raw or MPEG-TS stream's
    }
    // avcC (ISO 14496-15): version 1, profile, compatibility, level, length
    // size; then a count of SPS (low 5 bits), each a 2-byte length and its
    // bytes; then a count of PPS, each the same.
    if (extradata.size() < 6 || extradata[0] != 1) {
        return {};
    }
    std::vector<unsigned char> sets;
    std::size_t at = 5;
    for (const int count_mask : {0x1F, 0xFF}) {  // the SPS, then the PPS
        if (at >= extradata.size()) {
            return {};
        }
        const int count = extradata[at++] & count_mask;
        for (int i = 0; i < count; ++i) {
            if (at + 2 > extradata.size()) {
                return {};
            }
            const std::size_t size = std::size_t{extradata[at]} << 8 | extradata[at + 1];
            at += 2;
            if (size == 0 || at + size > extradata.size()) {
                return {};
            }
            sets.insert(sets.end(), {0, 0, 0, 1});
            sets.insert(sets.end(), extradata.begin() + static_cast<std::ptrdiff_t>(at),
                        extradata.begin() + static_cast<std::ptrdiff_t>(at + size));
            at += size;
        }
    }
    return sets;
}

std::vector<std::string> packet_reader_command(const std::string& ffmpeg, const std::filesystem::path& video,
                                               std::string_view codec, const std::string& listing_pipe,
                                               const std::vector<std::string>& input_options) {
    const Codec* found = find_codec(codec);
    if (found == nullptr) {
        throw std::invalid_argument(std::string(codec) + " is not decoded here");
    }
    std::vector<std::string> filters;
    if (!found->filters.empty()) {
        filters = {"-bsf:v", std::string(found->filters)};
    }
    const std::string stream = "0:" + std::string(video_stream);
    // -y: the listing's pipe already exists (this process serves it).
    // -copyinkf copies every packet, as a decoder would be given them (the
    // reader checks that the first is a keyframe).
    std::vector<std::string> command{ffmpeg, "-hide_banner", "-nostdin", "-y", "-loglevel", "warning"};
    append(command, input_options);
    command.insert(command.end(), {"-i", input_path(video), "-map", stream, "-c:v", "copy", "-copyinkf"});
    append(command, filters);
    command.insert(command.end(), {"-f", "data", "pipe:1", "-map", stream, "-c:v", "copy", "-copyinkf"});
    append(command, filters);
    command.insert(command.end(), {"-flush_packets", "1", "-f", "framecrc", listing_pipe});
    return command;
}

int stuck_decoders() { return stuck_closes; }

// ------------------------------------------------------------------ checks

namespace {

// VVC's NAL unit types that LeadingPictures tells apart (H.266 Table 5), and
// the last type of a picture's slice.
namespace vvc_unit {
constexpr int radl = 2, rasl = 3, cra = 9, gdr = 10, last_picture = 11;
// A unit's type and layer, from its two header bytes.
constexpr int type_of(std::uint8_t second) { return second >> 3; }
constexpr int layer_of(std::uint8_t first) { return first & 0x3f; }
}  // namespace vvc_unit

// The type of a VVC packet's picture: its first slice on the base layer.
std::optional<int> vvc_picture(const std::vector<std::uint8_t>& packet) {
    for (std::size_t at = 0; at + 4 < packet.size(); ++at) {
        if (packet[at] != 0 || packet[at + 1] != 0 || packet[at + 2] != 1) {
            continue;
        }
        const int type = vvc_unit::type_of(packet[at + 4]);
        if (type <= vvc_unit::last_picture && vvc_unit::layer_of(packet[at + 3]) == 0) {
            return type;
        }
        at += 2;
    }
    return std::nullopt;
}

}  // namespace

std::optional<std::pair<std::size_t, std::size_t>> find_inserted_configuration(const std::vector<std::uint8_t>& packet,
                                                                               std::string_view codec,
                                                                               std::size_t size, std::uint32_t adler) {
    constexpr int vvc_first_irap = 7, vvc_last_irap = 11;  // IDR_W_RADL to RSV_IRAP_11, as the filters count them
    // Where each unit starts, its start code included: the filters write 4-byte ones (00 00 00 01), the copy's
    // included; a packet passed through as it was may have 3-byte ones.
    std::vector<std::size_t> units;
    std::optional<std::size_t> irap;
    for (std::size_t at = 0; at + 4 < packet.size(); ++at) {
        if (packet[at] != 0 || packet[at + 1] != 0 || packet[at + 2] != 1) {
            continue;
        }
        const std::size_t start = at > 0 && packet[at - 1] == 0 ? at - 1 : at;
        const int type = codec == "vvc" ? vvc_unit::type_of(packet[at + 4]) : hevc_unit::type_of(packet[at + 3]);
        if (codec == "vvc" ? type >= vvc_first_irap && type <= vvc_last_irap
                           : type >= hevc_unit::first_random_access && type <= hevc_unit::last_random_access) {
            irap = start;
            break;
        }
        // Any other picture's slice: no copy, and the rest of a large packet is not read. (A VVC picture whose
        // subpictures mix types is taken by its first slice.)
        if (type <= (codec == "vvc" ? vvc_unit::last_picture : hevc_unit::last_picture)) {
            return std::nullopt;
        }
        units.push_back(start);
        at += 2;
    }
    if (!irap || size == 0) {
        return std::nullopt;  // the filters add it only before a random access picture's slices
    }
    for (const std::size_t start : units) {
        const std::size_t end = start + size;
        // A run of whole units: the copy ends where a unit starts.
        if (end > *irap || (end != *irap && !std::binary_search(units.begin(), units.end(), end))) {
            continue;
        }
        if (mz_adler32(0, packet.data() + start, size) == adler) {  // framecrc's, which starts from 0, not 1
            return std::pair{start, end};
        }
    }
    return std::nullopt;
}

LeadingPictures::Verdict LeadingPictures::take(const std::vector<std::uint8_t>& packet) {
    if (!open_) {
        return Verdict::feed;  // past the leading pictures: nothing more is read of the packets
    }
    if (vvc_) {
        const std::optional<int> picture = vvc_picture(packet);
        if (!picture) {
            return Verdict::feed;  // no picture in it: nothing to decide yet
        }
        if (first_) {
            first_ = false;
            if (*picture == vvc_unit::gdr) {
                return Verdict::refuse;  // its pictures until the recovery point: not followed here
            }
            open_ = *picture == vvc_unit::cra;  // only a CRA picture can have RASL pictures after it
            return Verdict::feed;
        }
        if (*picture == vvc_unit::rasl) {
            ++skipped_;
            return Verdict::hide;
        }
        open_ = *picture == vvc_unit::radl;  // shown; more leading pictures may follow it
        return Verdict::feed;
    }
    // The packet's picture (its first slice on the base layer, after the
    // parameter sets, delimiter and SEI that may come first), and whether it
    // carries parameter sets. Each unit follows a 00 00 01 start code.
    std::optional<int> picture;
    bool parameter_sets = false;
    for (std::size_t at = 0; at + 4 < packet.size(); ++at) {
        if (packet[at] != 0 || packet[at + 1] != 0 || packet[at + 2] != 1) {
            continue;
        }
        const int type = hevc_unit::type_of(packet[at + 3]);
        if (type >= hevc_unit::first_parameter_set && type <= hevc_unit::last_parameter_set) {
            parameter_sets = true;
        } else if (type <= hevc_unit::last_picture && !picture &&
                   hevc_unit::layer_of(packet[at + 3], packet[at + 4]) == 0) {
            picture = type;
        }
        at += 2;
    }
    if (!picture) {
        return Verdict::feed;  // no picture in it: nothing to decide yet
    }
    if (first_) {
        // Only a CRA or BLA picture can have RASL pictures after it.
        first_ = false;
        open_ = *picture == hevc_unit::cra ||
                (*picture >= hevc_unit::first_random_access && *picture < hevc_unit::first_idr);
        return Verdict::feed;
    }
    if (*picture == hevc_unit::rasl_n || *picture == hevc_unit::rasl_r) {
        if (parameter_sets) {
            return Verdict::refuse;
        }
        ++skipped_;
        return Verdict::skip;
    }
    // A RADL picture is decoded and shown, and more leading pictures may
    // follow it; any other ends them.
    open_ = *picture == hevc_unit::radl_n || *picture == hevc_unit::radl_r;
    return Verdict::feed;
}

bool warns_of_changed_timestamps(std::string_view line) {
    static const std::regex warning(R"(timestamp|\bdts\b|\bpts\b|monoton)",
                                    std::regex::ECMAScript | std::regex::icase);
    // framecrc's note for each packet with no timestamps: the reader refuses
    // such a packet itself, unless it passes it over. The MP4 reader's notes
    // as it reads an edit list into its index (a VVenC MP4's: its first
    // keyframe is shown after leading pictures): they change what the
    // listing and FFmpeg's decoding both read, alike, not the copy.
    return std::regex_search(line.begin(), line.end(), warning) &&
           line.find("Timestamps are unset in a packet") == std::string_view::npos &&
           line.find("Missing key frame while searching for timestamp") == std::string_view::npos &&
           line.find("Cannot find an index entry before timestamp") == std::string_view::npos;
}

namespace {

// `failure`, with why when the video's packets repeat timestamps
// (`repeat_involved`: the failure is over one of them).
std::string failed(const std::string& failure, bool repeat_involved) {
    if (!repeat_involved) {
        return failure;
    }
    // No timestamp named: these are on the decoder's own timeline (a seek's
    // start is its zero), which is not the file's.
    return failure +
           ": the video's packets repeat timestamps, so its pictures cannot be matched to them. Its file's "
           "timestamps are broken, as a stream copy can leave them: cut it again from the original";
}

}  // namespace

void PictureChecks::fed(long long pts, bool discard, bool optional) {
    const std::lock_guard lock(mutex_);
    if (waiting_.contains(pts)) {
        repeated_.insert(pts);
    }
    waiting_.insert(pts);
    ++fed_count_;
    if (discard) {
        discard_.insert(pts);
    }
    if (optional) {
        optional_.insert(pts);
    }
}

bool PictureChecks::take(long long pts) {
    bool discarded = false;
    {
        const std::lock_guard lock(mutex_);
        if (last_shown_ && pts <= *last_shown_) {
            throw GpuDecodeFailedError(failed(decoder_ + " gave pictures out of order",
                                              repeated_.contains(pts) || repeated_.contains(*last_shown_)));
        }
        // A repeated timestamp at or below this picture's is still waiting
        // (the second picture of one fails above), so it is why the
        // pictures and packets part.
        const bool repeat_involved = !repeated_.empty() && *repeated_.begin() <= pts;
        // Optional pictures stamped before this one that didn't come won't: passed over.
        while (!waiting_.empty() && *waiting_.begin() < pts && optional_.contains(*waiting_.begin())) {
            optional_.erase(optional_.find(*waiting_.begin()));
            waiting_.erase(waiting_.begin());
            ++dropped_count_;
        }
        // An earlier-stamped packet is waiting only if it was fed, so its
        // picture was due before this one. A packet fed after this picture
        // came out would come out of order, which fails above.
        if (!waiting_.empty() && *waiting_.begin() < pts) {
            throw GpuDecodeFailedError(failed(decoder_ + " gave " + std::to_string(shown_count_) + " pictures for " +
                                                  std::to_string(shown_count_ + 1) + " packets",
                                              repeat_involved));
        }
        if (waiting_.empty() || *waiting_.begin() != pts) {
            throw GpuDecodeFailedError(failed(decoder_ + " gave pictures the packets do not have", repeat_involved));
        }
        waiting_.erase(waiting_.begin());  // one of them: erase(pts) would take every packet of a repeated one
        if (const auto found = optional_.find(pts); found != optional_.end()) {
            optional_.erase(found);
        }
        discarded = discard_.contains(pts);
    }
    ++shown_count_;
    last_shown_ = pts;
    return discarded;
}

std::optional<long long> PictureChecks::earliest_waiting() {
    const std::lock_guard lock(mutex_);
    return waiting_.empty() ? std::nullopt : std::optional(*waiting_.begin());
}

void PictureChecks::check_end() {
    const std::lock_guard lock(mutex_);
    // Optional pictures still waiting at the end never came: as many as are left.
    if (shown_count_ + dropped_count_ + static_cast<long long>(optional_.size()) != fed_count_) {
        // A repeated timestamp's packets cannot all have had their pictures
        // (the second fails take), so one is among those missing.
        throw GpuDecodeFailedError(failed(decoder_ + " gave " + std::to_string(shown_count_) + " pictures for " +
                                              std::to_string(fed_count_) + " packets",
                                          !repeated_.empty()));
    }
}

// -------------------------------------------------------------- range seeks

namespace {

// How many packets to read for a video's first shown picture: past its leading
// pictures and its reordering.
constexpr int packets_for_first_picture = 64;
constexpr const char* tail_seconds = "-10";  // back from the video's end, for its last picture

// A file's pictures, as proved to lie on its frame rate's grid.
struct PictureGrid {
    long long first_pts = 0;
    Rational time_base;
};

// The lowest shown timestamp among the packets `reader` gives, up to `limit`, as
// the reader gives them: its packets come in decode order. Nothing without one,
// and nothing for a file whose packets are marked to be discarded (an MP4 cut
// mid-GOP by stream copy, whose edit list hides the pictures before the cut): a
// run from the start never hands them out, so counting from them would number
// every picture after a seek too high.
std::optional<long long> lowest_pts(PacketReader& reader, int limit) {
    std::optional<long long> lowest;
    std::vector<std::uint8_t> data;
    long long pts = 0;
    int flags = 0;
    for (int read = 0; read < limit && reader.next(data, pts, flags); ++read) {
        if (flags & discard_flag) {
            return std::nullopt;
        }
        if (!(flags & no_picture_flag) && (!lowest || pts < *lowest)) {
            lowest = pts;
        }
    }
    return lowest;
}

std::optional<long long> highest_pts_to_the_end(PacketReader& reader) {
    std::optional<long long> highest;
    std::vector<std::uint8_t> data;
    long long pts = 0;
    int flags = 0;
    while (reader.next(data, pts, flags)) {
        if (!(flags & no_picture_flag) && (!highest || pts > *highest)) {
            highest = pts;
        }
    }
    return highest;
}

// The packets of the file's video: stated, or counted where `may_count` and that pays.
std::optional<long long> packets_in_file(const VideoInfo& info, long long decode_start, bool may_count,
                                         const std::string& ffprobe, const CancelToken& cancel) {
    if (const std::optional<long long> stated = stated_frame_count(info.path, ffprobe, cancel)) {
        return stated;
    }
    std::error_code size_error;
    const auto bytes = static_cast<long long>(std::filesystem::file_size(info.path, size_error));
    if (!may_count || size_error || !counting_packets_pays(bytes, decode_start)) {
        return std::nullopt;
    }
    const long long counted = count_video_packets(info.path, ffprobe, cancel);
    return counted > 0 ? std::optional(counted) : std::nullopt;
}

// Reads the file's first and last pictures and compares them with its count.
std::optional<PictureGrid> prove_whole_file(const VideoInfo& info, std::string_view codec, long long decode_start,
                                            bool may_count, const std::string& ffmpeg, const std::string& ffprobe,
                                            const CancelToken& cancel) {
    const std::optional<long long> packets = packets_in_file(info, decode_start, may_count, ffprobe, cancel);
    if (!packets) {
        return std::nullopt;
    }
    PacketReader start(ffmpeg, info.path, codec, {"-copyts"});
    start.start_within(cancel);
    const std::optional<Rational> time_base = start.wait_time_base(cancel);
    const std::optional<long long> first = lowest_pts(start, packets_for_first_picture);
    PacketReader tail(ffmpeg, info.path, codec, {"-copyts", "-sseof", tail_seconds});
    tail.start_within(cancel);
    const std::optional<long long> last = highest_pts_to_the_end(tail);
    if (!time_base || !first || !last ||
        !pictures_fill_grid(*first, *last, *packets - start.leading_passed_over(), *time_base, frame_rate(info))) {
        return std::nullopt;
    }
    return PictureGrid{*first, *time_base};
}

// Reads the file from its start only as far as PicturesBeforeRange needs (range_seek.h), with the reader the
// decoding uses: the same packets, the same leading pictures passed over. Reading packets costs a fraction of
// decoding them, in every pass of a run (an FFmpeg-made Matroska film's default metric set, 1440 pictures in:
// started 1.5 s sooner, RTX 5090).
std::optional<PictureGrid> prove_to_the_range(const VideoInfo& info, std::string_view codec, long long decode_start,
                                              const std::string& ffmpeg, const CancelToken& cancel) {
    PacketReader reader(ffmpeg, info.path, codec, {"-copyts"});
    reader.start_within(cancel);
    const std::optional<Rational> time_base = reader.wait_time_base(cancel);
    if (!time_base) {
        return std::nullopt;
    }
    PicturesBeforeRange proof(decode_start, *time_base, frame_rate(info), packets_for_first_picture);
    std::vector<std::uint8_t> data;
    long long pts = 0;
    int flags = 0;
    PicturesBeforeRange::Verdict verdict = PicturesBeforeRange::Verdict::reading;
    while (verdict == PicturesBeforeRange::Verdict::reading) {
        if (!reader.next(data, pts, flags)) {
            verdict = proof.end();
        } else if (flags & discard_flag) {
            return std::nullopt;  // pictures a run from the start never hands out (lowest_pts)
        } else {
            verdict = proof.add(pts, !(flags & no_picture_flag));
        }
    }
    if (verdict != PicturesBeforeRange::Verdict::proved) {
        return std::nullopt;
    }
    return PictureGrid{proof.origin(), *time_base};
}

// How far a file's pictures must be proved to have the numbers their timestamps give.
enum class GridReach {
    whole_file,    // FFmpeg's graph, which cuts the range by time at both ends
    to_the_range,  // a decoded stream, which pairs the pictures in the range by their order
};

// The proof `reach` asks for. To the range: the whole-file proof where the file states its count (two short
// reads), else, or where that fails, the read to the range.
std::optional<PictureGrid> prove_picture_grid(const VideoInfo& info, std::string_view codec, long long decode_start,
                                              GridReach reach, const std::string& ffmpeg, const std::string& ffprobe,
                                              const CancelToken& cancel) {
    const bool whole_file = reach == GridReach::whole_file;
    if (std::optional<PictureGrid> grid =
            prove_whole_file(info, codec, decode_start, whole_file, ffmpeg, ffprobe, cancel);
        grid || whole_file) {
        return grid;
    }
    return prove_to_the_range(info, codec, decode_start, ffmpeg, cancel);
}

// A file as its proofs read it (RangeProofFile), ordered for the maps below.
using FileKey = std::tuple<std::filesystem::path, std::uintmax_t, long long, std::string, long long, long long>;

FileKey key_of(const RangeProofFile& file) {
    return {file.path, file.bytes, file.time, file.codec, file.frame_rate.numerator, file.frame_rate.denominator};
}

RangeProofFile file_of(const FileKey& key) {
    const auto& [path, bytes, time, codec, numerator, denominator] = key;
    return {path, bytes, time, codec, Rational{numerator, denominator}};
}

// `info`'s file as it is now, read by `codec`. A file that cannot be read has no size or time, and fails to prove.
FileKey file_as_it_is(const VideoInfo& info, std::string_view codec) {
    std::error_code ignored;
    const std::uintmax_t bytes = std::filesystem::file_size(info.path, ignored);
    const long long time = std::filesystem::last_write_time(info.path, ignored).time_since_epoch().count();
    const Rational rate = frame_rate(info);
    return {info.path, bytes, time, std::string(codec), rate.numerator, rate.denominator};
}

// Where a seek lands (landing_of): why it is not used, as the log says it, or the film grain messages (kinds) of
// the access unit it lands on.
struct Landing {
    std::optional<std::string> refusal;
    unsigned grain = 0;
    double seconds = 0;    // the aim that landed (seek_aims)
    long long landed = 0;  // the number of the picture it landed on
};

// A process's proofs: its own, and those another process of the run handed it (note_range_proofs). A pass of each
// metric's task asks for the same files. The whole-file proofs are kept apart by whether counting the packets pays,
// which depends on the range: a range near the start gets none for a file without a stated count, and a range
// further in still gets its own. A proof to the range is kept by the picture it reached.
struct Proofs {
    using GridAsked = std::tuple<FileKey, GridReach, long long>;  // the file, the reach, proof_of
    std::mutex mutex;
    std::map<GridAsked, std::optional<PictureGrid>> grids;
    std::map<std::pair<FileKey, long long>, Landing> landings;  // by decode start
};

Proofs& proofs() {
    static Proofs kept;
    return kept;
}

// The grid known for `asked` (under the lock): its own answer, or to the range, a proof to a later picture: proved
// to D, the pictures are numbered up to any picture before D too (PicturesBeforeRange reads the same packets and
// checks more). A file not proved to D says nothing of a picture before D.
std::optional<std::optional<PictureGrid>> known_grid(const Proofs& kept, const Proofs::GridAsked& asked) {
    if (const auto found = kept.grids.find(asked); found != kept.grids.end()) {
        return found->second;
    }
    const FileKey& file = std::get<0>(asked);
    if (std::get<1>(asked) != GridReach::to_the_range) {
        return std::nullopt;
    }
    for (auto later = kept.grids.upper_bound(asked); later != kept.grids.end() &&
                                                      std::get<0>(later->first) == file &&
                                                      std::get<1>(later->first) == GridReach::to_the_range;
         ++later) {
        if (later->second) {
            return later->second;
        }
    }
    return std::nullopt;
}

// The proof `reach` asks for, once a process for each file (as it is), codec, rate and reach (`known`: whether it
// was known already, made here before or handed to this process).
std::optional<PictureGrid> picture_grid(const VideoInfo& info, std::string_view codec, long long decode_start,
                                        GridReach reach, const std::string& ffmpeg, const std::string& ffprobe,
                                        const CancelToken& cancel, bool& known) {
    const FileKey file = file_as_it_is(info, codec);
    const long long proof_of = reach == GridReach::whole_file
                                   ? counting_packets_pays(static_cast<long long>(std::get<1>(file)), decode_start)
                                   : decode_start;
    const Proofs::GridAsked asked{file, reach, proof_of};
    Proofs& kept = proofs();
    {
        const std::lock_guard lock(kept.mutex);
        if (std::optional<std::optional<PictureGrid>> grid = known_grid(kept, asked)) {
            known = true;
            return *grid;
        }
    }
    known = false;
    // Not under the lock: it reads the file, and two videos are asked at once.
    std::optional<PictureGrid> grid;
    try {
        grid = prove_picture_grid(info, codec, decode_start, reach, ffmpeg, ffprobe, cancel);
    } catch (const Cancelled&) {
        throw;
    } catch (const std::exception& error) {
        cancel.throw_if_cancelled();
        logger.info(platform::path_text(info.path.filename()) + ": no seek to the range: " + error.what());
    }
    // A Cancel ended the reading: that says nothing about the file, so it is not kept.
    cancel.throw_if_cancelled();
    const std::lock_guard lock(kept.mutex);
    return kept.grids.try_emplace(asked, grid).first->second;
}

// An H.264 NAL unit's payload (after its header byte) with its emulation prevention bytes taken out.
std::vector<std::uint8_t> rbsp_of(const std::uint8_t* data, std::size_t size) {
    std::vector<std::uint8_t> out;
    out.reserve(size);
    int zeros = 0;
    for (std::size_t i = 0; i < size; ++i) {
        if (zeros >= 2 && data[i] == 3) {
            zeros = 0;  // 00 00 03: the 03 is not the stream's
            continue;
        }
        zeros = data[i] == 0 ? zeros + 1 : 0;
        out.push_back(data[i]);
    }
    return out;
}

// Reads an RBSP's bits: fixed-width and Exp-Golomb. Past the end, reads fail (ok() false).
class BitReader {
public:
    explicit BitReader(const std::vector<std::uint8_t>& bytes) : bytes_(bytes) {}
    std::uint32_t bit() {
        if (at_ >= bytes_.size() * 8) {
            failed_ = true;
            return 0;
        }
        const std::uint32_t value = (bytes_[at_ / 8] >> (7 - at_ % 8)) & 1U;
        ++at_;
        return value;
    }
    std::uint32_t ue() {
        int zeros = 0;
        while (bit() == 0) {
            if (failed_ || ++zeros > 31) {
                failed_ = true;
                return 0;
            }
        }
        std::uint32_t value = 0;
        for (int i = 0; i < zeros; ++i) {
            value = (value << 1) | bit();
        }
        return (1U << zeros) - 1 + value;
    }
    bool ok() const { return !failed_; }

private:
    const std::vector<std::uint8_t>& bytes_;
    std::size_t at_ = 0;
    bool failed_ = false;
};

// The NAL units of an Annex B packet: each one's start (its header byte) and size.
std::vector<std::pair<std::size_t, std::size_t>> nal_units(const std::vector<std::uint8_t>& packet) {
    std::vector<std::size_t> starts;
    for (std::size_t at = 0; at + 3 <= packet.size(); ++at) {
        if (packet[at] == 0 && packet[at + 1] == 0 && packet[at + 2] == 1) {
            starts.push_back(at + 3);
            at += 2;
        }
    }
    std::vector<std::pair<std::size_t, std::size_t>> units;
    for (std::size_t i = 0; i < starts.size(); ++i) {
        std::size_t end = i + 1 < starts.size() ? starts[i + 1] - 3 : packet.size();
        while (end > starts[i] && packet[end - 1] == 0) {
            --end;  // the next start code's leading zero (00 00 00 01), or trailing zeros
        }
        if (end > starts[i]) {
            units.emplace_back(starts[i], end - starts[i]);
        }
    }
    return units;
}

}  // namespace

bool h264_exact_recovery_point(const std::vector<std::uint8_t>& packet) {
    constexpr int sei = 6, recovery_point = 6, h264_slice = 1, h264_idr = 5;
    for (const auto& [start, size] : nal_units(packet)) {
        const int type = packet[start] & 0x1f;
        if (type == h264_slice || type == h264_idr) {
            return false;  // only an SEI before the picture's first slice is its own
        }
        if (type != sei) {
            continue;
        }
        const std::vector<std::uint8_t> rbsp = rbsp_of(packet.data() + start + 1, size - 1);
        std::size_t at = 0;
        while (at < rbsp.size() && rbsp[at] != 0x80) {  // 0x80: the RBSP's trailing bits
            int payload_type = 0;
            while (at < rbsp.size() && rbsp[at] == 0xff) {
                payload_type += 255;
                ++at;
            }
            if (at >= rbsp.size()) {
                break;
            }
            payload_type += rbsp[at++];
            std::size_t payload_size = 0;
            while (at < rbsp.size() && rbsp[at] == 0xff) {
                payload_size += 255;
                ++at;
            }
            if (at >= rbsp.size()) {
                break;
            }
            payload_size += rbsp[at++];
            if (payload_size > rbsp.size() - at) {
                break;
            }
            if (payload_type == recovery_point) {
                const std::vector<std::uint8_t> payload(rbsp.begin() + static_cast<std::ptrdiff_t>(at),
                                                        rbsp.begin() + static_cast<std::ptrdiff_t>(at + payload_size));
                BitReader bits(payload);
                const std::uint32_t frames = bits.ue();
                const std::uint32_t exact = bits.bit();
                const std::uint32_t broken = bits.bit();
                return bits.ok() && frames == 0 && exact == 1 && broken == 0;
            }
            at += payload_size;
        }
    }
    return false;
}

std::string keyframe_kind(std::string_view codec, const std::vector<std::uint8_t>& packet) {
    if (codec != "h264" && codec != "hevc" && codec != "vvc") {
        return "keyframe";
    }
    for (const auto& [start, size] : nal_units(packet)) {
        if (codec == "h264") {
            const int type = packet[start] & 0x1f;
            if (type == 5) {
                return "idr";
            }
            if (type == 1) {  // the picture's first slice, not IDR
                return h264_opens_cleanly(packet) ? "recovery_point" : "other";
            }
        } else if (codec == "hevc") {
            const int type = (packet[start] >> 1) & 0x3f;
            if (type < 32) {  // the picture's first slice (VCL NAL unit)
                return type >= 16 && type <= 18   ? "bla"
                       : type == 19 || type == 20 ? "idr"
                       : type == 21               ? "cra"
                                                  : "other";
            }
        } else if (size >= 2) {  // VVC: the type is in the header's second byte
            const int type = packet[start + 1] >> 3;
            if (type < 12) {  // a slice (VCL NAL unit)
                return type == 7 || type == 8 ? "idr" : type == 9 ? "cra" : type == 10 ? "gdr" : "other";
            }
        }
    }
    return "other";
}

bool h264_opens_cleanly(const std::vector<std::uint8_t>& packet) {
    constexpr int h264_slice = 1, h264_idr = 5;
    for (const auto& [start, size] : nal_units(packet)) {
        const int type = packet[start] & 0x1f;
        if (type == h264_idr) {
            return true;
        }
        if (type == h264_slice) {
            // Its first slice's type (7.3.3: first_mb_in_slice, then slice_type): I (2, 7) or SI (4, 9).
            const std::vector<std::uint8_t> rbsp =
                rbsp_of(packet.data() + start + 1, std::min<std::size_t>(size - 1, 16));
            BitReader bits(rbsp);
            bits.ue();
            const std::uint32_t slice_type = bits.ue();
            const bool intra = bits.ok() && (slice_type % 5 == 2 || slice_type % 5 == 4);
            return intra && h264_exact_recovery_point(packet);
        }
    }
    return false;
}

namespace {

// Whether a packet's picture needs none before it, for the pictures from it on in display order. H.264's: an
// IDR picture, or an I picture with a recovery point that says the pictures from it on in output order decode
// exactly (h264_opens_cleanly: a Blu-ray's keyframes, which are not IDR pictures). The pictures fed after such
// an I picture but shown before it may refer to pictures before it, as an HEVC CRA's RASL pictures do: FFmpeg's
// decoder and the GPU's drop them, and the checks let them (PictureChecks' optional); any that come out are
// before the range, and passed over (skip_after_seek, FFmpeg's trim). HEVC's and VVC's random access pictures
// need none; the leading pictures that follow them come before them, so before the range, and LeadingPictures
// passes them over. AV1's: a shown key frame (a packet is a temporal unit, its pictures in output order).
bool opens_without_earlier_pictures(std::string_view codec, const std::vector<std::uint8_t>& packet) {
    if (codec == "h264") {
        return h264_opens_cleanly(packet);
    }
    if (codec == "av1") {
        return av1_opens_with_shown_key_frame(
            std::string_view(reinterpret_cast<const char*>(packet.data()), packet.size()));
    }
    constexpr int vvc_first_idr = 7;
    if (codec == "vvc") {
        const std::optional<int> picture = vvc_picture(packet);
        return picture && *picture >= vvc_first_idr && *picture <= vvc_unit::cra;
    }
    for (std::size_t at = 0; at + 4 < packet.size(); ++at) {
        if (packet[at] != 0 || packet[at + 1] != 0 || packet[at + 2] != 1) {
            continue;
        }
        {
            const int type = hevc_unit::type_of(packet[at + 3]);
            if (type <= hevc_unit::last_picture && hevc_unit::layer_of(packet[at + 3], packet[at + 4]) == 0) {
                return type >= hevc_unit::first_random_access && type <= hevc_unit::cra;
            }
        }
        at += 2;
    }
    return false;
}

// Where a seek aimed at `seconds` lands, if at or before the range on a picture that needs none before it: the
// picture's number and the film grain messages its access unit carries (film_grain_detect.h's kinds), which restart
// the grain from there (find_range_seek's grain_to_restart). Nothing where it lands past the range, where the
// pictures would be numbered wrongly where nothing checks them one by one (FFmpeg's graph), or on a picture that
// needs earlier ones.
std::optional<Landing> landing_at(const VideoInfo& info, std::string_view codec, double seconds,
                                  long long decode_start, const PictureGrid& grid, const std::string& ffmpeg,
                                  const CancelToken& cancel) {
    PacketReader probe(ffmpeg, info.path, codec, {"-copyts", "-ss", format_fixed(seconds, 9)});
    probe.start_within(cancel);
    std::vector<std::uint8_t> data;
    long long pts = 0;
    int flags = 0;
    if (!probe.next(data, pts, flags)) {
        return std::nullopt;
    }
    const long long landed = picture_number_at(pts, grid.first_pts, grid.time_base, frame_rate(info));
    if (landed < 0 || landed > decode_start || !opens_without_earlier_pictures(codec, data)) {
        return std::nullopt;
    }
    const unsigned grain =
        film_grain_in_annex_b(std::string_view(reinterpret_cast<const char*>(data.data()), data.size()), codec);
    return Landing{std::nullopt, grain, seconds, landed};
}

// Where a seek for a range from `decode_start` lands: the first of seek_aims' aims whose landing is used
// (landing_at), once a process for each file, codec, rate and range. `known` as picture_grid's.
Landing landing_of(const VideoInfo& info, std::string_view codec, long long decode_start, const PictureGrid& grid,
                   const std::string& ffmpeg, const CancelToken& cancel, bool& known) {
    const std::pair asked{file_as_it_is(info, codec), decode_start};
    Proofs& kept = proofs();
    {
        const std::lock_guard lock(kept.mutex);
        if (const auto found = kept.landings.find(asked); found != kept.landings.end()) {
            known = true;
            return found->second;
        }
    }
    known = false;
    Landing landing{"decoded from its start to the range (a seek there lands past it, or on a picture that needs "
                    "earlier ones)"};
    try {
        for (const double seconds : seek_aims(info.start_offset, decode_start, frame_rate(info))) {
            if (std::optional<Landing> found = landing_at(info, codec, seconds, decode_start, grid, ffmpeg, cancel)) {
                landing = *found;
                break;
            }
        }
    } catch (const GpuDecodeFailedError& error) {
        landing.refusal = std::string("no seek to the range: ") + error.what();
    }
    cancel.throw_if_cancelled();  // a read Cancel ended says nothing about the file: not kept
    const std::lock_guard lock(kept.mutex);
    return kept.landings.try_emplace(asked, landing).first->second;
}

// The codecs whose seeks are checked (opens_without_earlier_pictures).
bool codec_seeks(std::string_view codec) {
    return codec == "hevc" || codec == "vvc" || codec == "h264" || codec == "av1";
}

// What decodes a seeked video: the app's decoders (GpuFrameStream), or FFmpeg (ffmpeg_range_seek).
enum class SeekReader { app, ffmpeg };

// Why `info`'s video is decoded from its start to any range whatever its file holds, as the log says it; nothing
// where a seek may be proved (picture_grid, landing_of). One rule for every pass and the proofs made ahead.
std::optional<std::string> seek_refusal(const VideoInfo& info, std::string_view codec, SeekReader reader) {
    if (info.is_raw_stream()) {
        return "a raw stream's pictures have no timestamps to number them by";
    }
    if (!codec_seeks(codec)) {
        return "where a seek lands is not checked in " + std::string(codec);
    }
    if (reader == SeekReader::ffmpeg && (decoded_by_the_app(info) || fed_to_ffmpeg(info))) {
        return "the app's decoder feeds FFmpeg its pictures";
    }
    return std::nullopt;
}

// The film grain kinds a seek must land on a message of, so that the grain from there is a decode from the start's
// (none where the grain is not applied). An H.274 or AFGS1 message's grain carries over to the pictures after it
// until another replaces it; a message in the access unit a seek lands on replaces it there, in the decode from the
// start too, and each picture's seed is its own (order count, slice data). AV1's own grain is sent anew by the shown
// key frame a seek lands on and seeded per frame (av1_opens_with_shown_key_frame).
unsigned grain_a_landing_must_restart(bool grain_applied, unsigned kinds) {
    return grain_applied ? kinds & ~static_cast<unsigned>(film_grain_av1) : 0;
}

// The seek for a range starting at `decode_start`, where the codec and the file allow one. `grain_to_restart`:
// grain_a_landing_must_restart's.
std::optional<RangeSeek> find_range_seek(const VideoInfo& info, std::string_view codec, long long decode_start,
                                         GridReach reach, unsigned grain_to_restart, SeekReader reader,
                                         const std::string& ffmpeg, const std::string& ffprobe,
                                         const CancelToken& cancel) {
    const Rational rate = frame_rate(info);
    if (!range_may_seek(decode_start, rate)) {
        return std::nullopt;
    }
    if (const std::optional<std::string> refusal = seek_refusal(info, codec, reader)) {
        logger.info(platform::path_text(info.path.filename()) + ": decoded from its start to the range (" +
                    *refusal + ")");
        return std::nullopt;
    }
    bool grid_known = false;
    const std::optional<PictureGrid> grid =
        picture_grid(info, codec, decode_start, reach, ffmpeg, ffprobe, cancel, grid_known);
    if (!grid) {
        logger.info(platform::path_text(info.path.filename()) +
                    (reach == GridReach::whole_file
                         ? ": decoded from its start to the range (its pictures' numbers cannot be proved from their "
                           "timestamps without reading it through)"
                         : ": decoded from its start to the range (its pictures' timestamps before the range do not "
                           "give their numbers)"));
        return std::nullopt;
    }
    bool landing_known = false;
    const Landing landing = landing_of(info, codec, decode_start, *grid, ffmpeg, cancel, landing_known);
    if (landing.refusal) {
        logger.info(platform::path_text(info.path.filename()) + ": " + *landing.refusal);
        return std::nullopt;
    }
    if ((grain_to_restart & ~landing.grain) != 0) {
        logger.info(platform::path_text(info.path.filename()) +
                    ": decoded from its start to the range (its film grain carries over from earlier pictures: the "
                    "keyframe a seek there lands on brings no grain message of its own)");
        return std::nullopt;
    }
    logger.info(platform::path_text(info.path.filename()) + ": reading starts near the range, " +
                format_fixed(landing.seconds, 3) + " s in, at picture " + std::to_string(landing.landed) +
                (grid_known && landing_known ? " (proved earlier in the run)" : ""));
    return RangeSeek{landing.seconds, grid->first_pts, grid->time_base, rate, landing.landed};
}

// The proofs started ahead (prove_range_seeks_ahead), by file, until a pass waited for them.
struct ProvingAhead {
    std::mutex mutex;
    std::map<std::filesystem::path, std::shared_future<void>> files;
};

ProvingAhead& proving_ahead() {
    static ProvingAhead running;
    return running;
}

bool done(const std::shared_future<void>& proving) {
    return proving.wait_for(std::chrono::seconds(0)) == std::future_status::ready;
}

}  // namespace

bool range_may_seek(long long decode_start, Rational frame_rate) {
    return !range_seek_turned_off() && seek_is_worthwhile(decode_start, frame_rate);
}

void plan_range_seek(DecodePlan& plan, const VideoInfo& info, long long decode_start, const std::string& ffmpeg,
                     const std::string& ffprobe, const CancelToken& cancel) {
    plan.seek = find_range_seek(info, plan.codec, decode_start, GridReach::to_the_range,
                                grain_a_landing_must_restart(plan.film_grain != 0, plan.film_grain_kinds),
                                SeekReader::app, ffmpeg, ffprobe, cancel);
}

std::optional<RangeSeek> ffmpeg_range_seek(const VideoInfo& info, long long decode_start, const std::string& ffmpeg,
                                           const std::string& ffprobe, const CancelToken& cancel) {
    const FilmGrainScoring grain = effective_film_grain(info);
    return find_range_seek(info, ascii_lower(info.codec_name), decode_start, GridReach::whole_file,
                           grain_a_landing_must_restart(grain.scoring != GrainScoring::without, grain.kinds),
                           SeekReader::ffmpeg, ffmpeg, ffprobe, cancel);
}

void plan_pair_seek(std::vector<DecodePlan>& plans, const VideoInfo& test, const VideoInfo& source,
                    const FrameRange& range, const std::string& ffmpeg, const std::string& ffprobe,
                    const CancelToken& cancel) {
    // The two at once: a proof not made already is a few short reads by FFmpeg, mostly spent waiting for them.
    // (Where the source's throws, the test video's is waited for as its future ends.)
    std::future<void> test_seek = std::async(std::launch::async, [&] {
        plan_range_seek(plans[0], test, test_frames(range).decode_start, ffmpeg, ffprobe, cancel);
    });
    plan_range_seek(plans[1], source, source_frames(range).decode_start, ffmpeg, ffprobe, cancel);
    test_seek.get();
}

RangeProofs range_proofs_of(const std::vector<std::filesystem::path>& files) {
    const auto wanted = [&files](const FileKey& file) {
        return std::find(files.begin(), files.end(), std::get<0>(file)) != files.end();
    };
    RangeProofs out;
    Proofs& kept = proofs();
    const std::lock_guard lock(kept.mutex);
    for (const auto& [asked, grid] : kept.grids) {
        const auto& [file, reach, proof_of] = asked;
        if (wanted(file)) {
            out.grids.push_back({file_of(file), reach == GridReach::whole_file, proof_of,
                                 grid ? std::optional(std::pair(grid->first_pts, grid->time_base)) : std::nullopt});
        }
    }
    for (const auto& [asked, landing] : kept.landings) {
        if (wanted(asked.first)) {
            out.landings.push_back(
                {file_of(asked.first), asked.second, landing.refusal, landing.grain, landing.seconds, landing.landed});
        }
    }
    return out;
}

void note_range_proofs(const RangeProofs& proofs_made) {
    Proofs& kept = proofs();
    const std::lock_guard lock(kept.mutex);
    for (const GridProof& proof : proofs_made.grids) {
        const GridReach reach = proof.whole_file ? GridReach::whole_file : GridReach::to_the_range;
        kept.grids.try_emplace(Proofs::GridAsked{key_of(proof.file), reach, proof.proof_of},
                               proof.grid ? std::optional(PictureGrid{proof.grid->first, proof.grid->second})
                                          : std::nullopt);
    }
    for (const LandingProof& proof : proofs_made.landings) {
        kept.landings.try_emplace(std::pair{key_of(proof.file), proof.decode_start},
                                  Landing{proof.refusal, proof.grain, proof.seconds, proof.landed});
    }
}

void prove_range_seeks_ahead(const VideoInfo& source, const VideoInfo& distorted, const std::vector<FrameRange>& ranges,
                             const std::string& ffmpeg, const std::string& ffprobe, const CancelToken& cancel) {
    for (const auto& [info, is_test] : {std::pair{&source, false}, std::pair{&distorted, true}}) {
        const std::string codec = ascii_lower(info->codec_name);
        const Rational rate = frame_rate(*info);
        long long last_first = 0;  // the latest first frame compared: its proof answers every decode start
        std::set<long long> starts;
        for (const FrameRange& range : ranges) {
            const FrameRange own = is_test ? test_frames(range) : source_frames(range);
            last_first = std::max(last_first, own.start);
            if (range_may_seek(own.decode_start, rate)) {
                starts.insert(own.decode_start);
            }
        }
        if (starts.empty() || seek_refusal(*info, codec, SeekReader::app)) {
            continue;
        }
        ProvingAhead& ahead = proving_ahead();
        const std::lock_guard lock(ahead.mutex);
        if (const auto found = ahead.files.find(info->path); found != ahead.files.end() && !done(found->second)) {
            continue;  // the run's other job of the same video proves it already
        }
        ahead.files[info->path] = std::async(std::launch::async, [video = *info, codec, last_first, starts, ffmpeg,
                                                                  ffprobe, token = cancel.child()] {
            try {
                bool known = false;
                const std::optional<PictureGrid> grid = picture_grid(video, codec, last_first, GridReach::to_the_range,
                                                                     ffmpeg, ffprobe, token, known);
                if (!grid) {
                    return;
                }
                for (const long long start : starts) {
                    static_cast<void>(landing_of(video, codec, start, *grid, ffmpeg, token, known));
                }
            } catch (const std::exception&) {  // Cancelled too: a pass then proves it itself
            }
        }).share();
    }
}

void wait_range_proofs_ahead(const std::vector<std::filesystem::path>& files, const CancelToken& cancel) {
    ProvingAhead& ahead = proving_ahead();
    for (const std::filesystem::path& file : files) {
        std::shared_future<void> proving;
        {
            const std::lock_guard lock(ahead.mutex);
            if (const auto found = ahead.files.find(file); found != ahead.files.end()) {
                proving = found->second;
            }
        }
        if (!proving.valid()) {
            continue;
        }
        while (proving.wait_for(std::chrono::milliseconds(20)) != std::future_status::ready) {
            cancel.throw_if_cancelled();
        }
        const std::lock_guard lock(ahead.mutex);
        if (const auto found = ahead.files.find(file); found != ahead.files.end() && done(found->second)) {
            ahead.files.erase(found);
        }
    }
}

// ----------------------------------------------------------------- streams

// An AV2 video's temporal units, read by the app (av2_stream.h): FFmpeg 9
// names no AV2 codec and marks none of its pictures as a keyframe. Each unit
// decodes one picture and is stamped with its number; the decoder gives the
// k-th picture it shows the k-th smallest stamp (av2/display_order.h), so a
// picture's stamp is its place, timed at the video's frame rate (`frame_time`
// a frame's time, as the time base): avmenc's IVF frames and WebM blocks hold
// several units and time only their first. As FFmpeg's -ss with a stream
// copy gives a window: from the last closed-loop keyframe at or before
// `start`, the units stamped from `start` (those before it below 0).
class Av2PacketSource : public PacketSource {
public:
    Av2PacketSource(const std::filesystem::path& video, Rational frame_time, std::optional<double> start)
        : video_(video), time_base_(frame_time), start_(start) {}

    void start() override {
        try {
            reader_.emplace(video_);
        } catch (const av2::Av2StreamError& error) {
            throw GpuDecodeFailedError(std::string("the AV2 video could not be read: ") + error.what());
        }
        if (start_ && *start_ > 0) {
            seek(*start_);
        }
    }

    bool next(std::vector<std::uint8_t>& data, long long& pts, int& flags) override {
        if (closed_ || !reader_) {
            return false;
        }
        std::optional<av2::TemporalUnit> unit = reader_->next();
        if (!unit) {
            return false;
        }
        if (first_ && !unit->kind.closed_key) {
            throw GpuDecodeFailedError("the video does not start with a keyframe");
        }
        first_ = false;
        data = std::move(unit->data);
        pts = unit->number - start_ticks_;
        flags = unit->kind.closed_key ? key_flag : 0;
        return true;
    }

    void close() override { closed_ = true; }

    std::optional<Rational> wait_time_base(const CancelToken&) override { return time_base_; }

private:
    // To the last closed-loop keyframe at or before the start.
    void seek(double seconds) {
        start_ticks_ = std::llround(seconds * static_cast<double>(time_base_.denominator) /
                                    static_cast<double>(time_base_.numerator));
        if (const std::optional<av2::TemporalUnit> keyframe = av2_keyframe_at_or_before(video_, start_ticks_)) {
            reader_->seek(*keyframe);
        }
    }

    std::filesystem::path video_;
    Rational time_base_;  // a frame's time: a picture's stamp is its time
    std::optional<double> start_;
    std::optional<av2::Reader> reader_;
    long long start_ticks_ = 0;
    bool first_ = true;
    std::atomic<bool> closed_{false};
};

// What the decoders' failures say of the video itself (the fail() texts of
// nvdec_frames, vpl_frames, amf_frames and mf_frames). One file such as this
// says nothing against the GPU's decoding of the other videos of the batch.
bool says_the_size_changes(std::string_view said) {
    return said.starts_with("the video's picture size changes") ||
           (said.starts_with("a picture is ") && !said.starts_with("a picture is not ")) ||
           said.starts_with("the decoder's picture (");
}

// "Format" may be no more than the colour tags. FFmpeg, which decodes the video
// then, rebuilds its filters and says at which size if it is the size.
bool says_the_file_is_unsuited(std::string_view said) {
    return said.starts_with("the video is ") || said.starts_with("the video decodes at ") ||
           said.starts_with("the video's format changes") || said.starts_with("this GPU's decoder cannot");
}

struct GpuFrameStream::State {
    std::optional<RangeSeek> seek;
    std::string codec;  // the plan's
    std::optional<Picture> first_in_range;  // skip_after_seek's, for next() to give

    explicit State(std::string_view backend_name)
        : backend(backend_name),
          decoder(backend_name == software_decoder ? "the software decoder" : "the GPU's decoder"),
          checks(decoder) {}

    // The decoder's last error message.
    std::string error_text() const {
        std::array<char, 1024> text{};
        library->error(handle, text.data(), static_cast<int>(text.size()));
        return buffer_text(text.data(), text.size());
    }

    std::string backend;
    std::string decoder;    // for messages
    std::string file_name;  // the video's, for the log
    std::filesystem::path video;
    PictureChecks checks;
    const DecoderLibrary* library = nullptr;
    // AV1's sequence header or FFV1's configuration, which the decoder may
    // read for as long as it runs.
    std::vector<unsigned char> configuration;
    void* handle = nullptr;
    // Whether the pictures are handed over on the GPU (handover()).
    bool handover = false;
    bool lends_planes = false;   // gives_planes()
    bool untimed = false;        // DecodePlan::untimed
    bool software_only = false;  // DecodePlan::software_only
    std::size_t frame_bytes = 0;  // the plan's
    // importable_buffer's, of importable_bytes: freed by close() once the decoder that imported it has closed, and
    // never by this state's destructor, which a feeding thread left running may reach while the decoder still holds it.
    std::uint8_t* importable = nullptr;
    std::unique_ptr<PacketSource> reader;
    bool reader_started = false;  // FFmpeg's, as the stream is made; AV2's own as it starts
    std::atomic<bool> closing{false};

    // Opens the decoder as `params` say with `opening`'s library, or returns
    // nullptr and puts what the library said into `said`.
    void* open(const DecoderLibrary& opening, const NativeParams& params, std::string& said) {
        std::array<char, 1024> error{};
        void* const opened = opening.open(&params, error.data(), static_cast<int>(error.size()));
        said = opened == nullptr ? buffer_text(error.data(), error.size()) : std::string();
        return opened;
    }

    // What ended the feeding thread, when it failed.
    std::mutex feed_mutex;
    std::optional<std::string> feed_error;

    std::thread feeder;
    std::mutex feeder_mutex;
    std::condition_variable feeder_ended_signal;
    bool feeder_ended = false;

    // The feeding thread: gives FFmpeg's packets to the decoder, noting each
    // packet's timestamp for the checks of the pictures. It keeps its own
    // copy of the decoder's handle, which a close that gives up on this
    // thread clears.
    void feed() {
        void* const decoder_handle = handle;
        try {
            std::vector<std::uint8_t> data;
            long long pts = 0;
            int flags = 0;
            // An H.264 stream sought to an I picture with a recovery point (h264_opens_cleanly): the packets
            // after it in decode order stamped before it are its leading pictures, which may refer to pictures
            // before the seek and which the decoders may drop; they come out, if at all, before the range.
            const bool leading_may_drop = seek.has_value() && codec == "h264";
            std::optional<long long> first_pts;
            while (reader->next(data, pts, flags)) {
                if (!(flags & no_picture_flag)) {
                    if (!first_pts) {
                        first_pts = pts;
                    }
                    checks.fed(pts, (flags & discard_flag) != 0, leading_may_drop && pts < *first_pts);
                }
                if (library->push(decoder_handle, data.data(), static_cast<int>(data.size()), pts) != 0) {
                    return;  // a decoder error, or a close: next() reports it
                }
            }
            library->finish(decoder_handle);
        } catch (const std::exception& error) {
            stop_feeding(decoder_handle, error.what());
        } catch (...) {
            stop_feeding(decoder_handle, "feeding the decoder failed");
        }
    }

    // The feeding failed: next() says why, unless the stream is closing.
    void stop_feeding(void* decoder_handle, const std::string& why) {
        if (!closing) {
            const std::lock_guard lock(feed_mutex);
            feed_error = why;
        }
        library->abort(decoder_handle);
    }
};

GpuFrameStream::GpuFrameStream(const VideoInfo& info, const DecodePlan& plan, int device, int pool,
                               std::string_view backend, const std::string& ffmpeg, const std::string& ffprobe,
                               bool handover, std::optional<double> start)
    : state_(std::make_shared<State>(backend)) {
    State& state = *state_;
    state.file_name = platform::path_text(info.path.filename());
    state.video = info.path;
    if (!decodes_codec(plan.codec, backend)) {
        throw GpuDecodeUnavailableError(plan.codec + " is not decoded by the " + std::string(backend) + " decoder");
    }
    if (const std::optional<std::string> refusal = scaling_refusal(plan, ffmpeg)) {
        throw GpuDecodeUnavailableError(*refusal);
    }
    // Known by now for a scaled plan (scaling_refusal); unused for the rest.
    const Rounding rounding =
        plan.scaled() ? ffmpeg_column_rounding(ffmpeg, plan.scaler).value_or(ROUNDING_X86) : ROUNDING_X86;
    // The GPUs' scalers (NVIDIA's, the D3D11 shader) round as FFmpeg's x86
    // builds and its C code do, not as its arm64 ones: only the CPU's does.
    if (rounding == ROUNDING_ARM64 && backend != software_decoder && backend != apple_decoder) {
        throw GpuDecodeUnavailableError("the " + std::string(backend) +
                                        " decoder's scaler does not round as this FFmpeg (an arm64 build) does");
    }
    state.library = &load_decoder(backend);
    // Windows' decoder below is tried for the AMD backend: both take the same adapter.
    device = decoder_device(backend, device);
    if (backend == nvidia_decoder && device < 0) {
        throw GpuDecodeUnavailableError("the GPU chosen is not one CUDA lists");
    }
    state.lends_planes = can_lend_planes(plan, backend);
    state.frame_bytes = plan.frame_bytes();
    state.untimed = plan.untimed;
    state.software_only = plan.software_only;
    std::vector<std::string> reader_options = plan.untimed ? info.input_options() : std::vector<std::string>();
    state.seek = plan.seek;
    state.codec = plan.codec;
    if (plan.seek) {
        reader_options.insert(reader_options.end(), {"-copyts", "-ss", format_fixed(plan.seek->start, 9)});
    }
    if (start) {
        // As the stills' -ss (frame_extract.cpp): FFmpeg reads it to the microsecond.
        reader_options.insert(reader_options.end(), {"-ss", format_fixed(*start, 9)});
    }
    if (plan.codec == "av2") {
        const Rational rate = frame_rate(info);
        state.reader = std::make_unique<Av2PacketSource>(info.path, Rational{rate.denominator, rate.numerator}, start);
    } else {
        auto reader = std::make_unique<PacketReader>(ffmpeg, info.path, plan.codec, reader_options, plan.untimed);
        reader->decode_with_stream_parameter_sets(ffprobe);
        // FFmpeg started now, its first packets (~50-100 ms) read while the decoder opens and the caller sets up
        // its scorer; nothing it reads depends on either. A stream that then fails to open ends it (~PacketReader).
        reader->start();
        state.reader = std::move(reader);
        state.reader_started = true;
    }
    state.configuration = configuration(ffprobe, info.path, plan.codec);
    // vvdec-vulkan's decoder only hands over: on the GPU, or into host memory it imported
    state.handover = backend == nvidia_decoder || backend == vvdec_decoder || (handover && can_hand_over(plan, backend));
    std::string said;
    if (state.handover && backend == amd_decoder) {
        // Windows' own decoder first (native/mf_frames.cpp): the same decoder
        // hardware as AMF's, faster and with less CPU. Where it cannot be used
        // (not bundled, or no decoder for the codec on the GPU; HEVC's and
        // AV1's come with Windows' video extensions), AMF's is.
        try {
            const DecoderLibrary& windows = load_decoder(media_foundation_decoder);
            state.handle = state.open(windows, native_params(plan, rounding, device, pool, state.configuration, true), said);
            if (state.handle != nullptr) {
                state.library = &windows;
            } else {
                logger.info(state.file_name + ": decoded by AMF, not Windows' decoder (" + said + ")");
            }
        } catch (const GpuDecodeUnavailableError& error) {
            logger.info(state.file_name + ": decoded by AMF (" + error.what() + ")");
        }
    }
    if (state.handover && backend == amd_decoder && state.handle == nullptr && plan.codec == "av1") {
        // AMF's AV1 decoder, handing over, answers some packets (temporal
        // units with hidden frames) with AMF_REPEAT, having taken part of
        // them: neither going on nor submitting them again gives the right
        // pictures (a Radeon 8060S: pictures missing, or VMAF 8-30 where it
        // is 98). Into system memory it decodes them right.
        logger.info(state.file_name + ": AMF decodes AV1 into system memory, not handing its pictures over");
        state.handover = false;
    }
    if (state.handover && backend != nvidia_decoder && state.handle == nullptr) {
        state.handle = state.open(*state.library, native_params(plan, rounding, device, pool, state.configuration, true), said);
        if (state.handle == nullptr && backend == vvdec_decoder) {
            // It has no system-memory route: its own reason, not a second open's refusal
            throw GpuDecodeUnavailableError(said.empty() ? state.decoder + " could not start" : said);
        }
        if (state.handle == nullptr) {
            logger.info(state.file_name + ": the GPU's pictures go through system memory (" + said + ")");
            state.handover = false;
        }
    }
    if (state.handle == nullptr) {
        state.handle = state.open(*state.library, native_params(plan, rounding, device, pool, state.configuration), said);
    }
    if (state.handle == nullptr) {
        throw GpuDecodeUnavailableError(said.empty() ? state.decoder + " could not start" : said);
    }
}

GpuFrameStream::~GpuFrameStream() {
    try {
        close();
    } catch (...) {
        // Closing gives up on what does not stop; nothing is left to report.
    }
}

void GpuFrameStream::start() {
    if (!state_->reader_started) {
        state_->reader->start();  // AV2's, read in this process: nothing to hide by starting it early
        state_->reader_started = true;
    }
    state_->feeder = std::thread([state = state_] {
        state->feed();
        const std::lock_guard lock(state->feeder_mutex);
        state->feeder_ended = true;
        state->feeder_ended_signal.notify_all();
    });
}

void GpuFrameStream::throw_final_if_software_only(const GpuDecodeFailedError& error) const {
    if (state_->software_only && state_->backend != vvdec_decoder) {
        // The only decoder for its pictures: decoding them again by another
        // route would fail the same way. (VVdeC on the CPU is another for
        // vvdec-vulkan's.)
        throw FilmGrainRefusal(std::string("VideoMetricsLab could not decode its pictures: ") + error.what(), true);
    }
}

std::optional<GpuFrameStream::Picture> GpuFrameStream::next(const CancelToken& cancel) {
    try {
        return next_picture(cancel);
    } catch (const GpuDecodeFailedError& error) {
        throw_final_if_software_only(error);
        throw;
    }
}

std::optional<GpuFrameStream::Picture> GpuFrameStream::next_picture(const CancelToken& cancel) {
    State& state = *state_;
    if (state.first_in_range) {
        // skip_after_seek had to take it to know it was there
        return std::exchange(state.first_in_range, std::nullopt);
    }
    while (true) {
        cancel.throw_if_cancelled();
        int slot = 0;
        long long pts = 0;
        int code = 0;
        while ((code = state.library->pop(state.handle, 100, &slot, &pts)) == nvf_frame) {
            if (state.untimed) {
                // Each picture comes back with its own packet's time, given
                // in decode order; shown in display order, it is the next due.
                pts = state.checks.earliest_waiting().value_or(pts);
            }
            bool discarded = false;
            try {
                discarded = state.checks.take(pts);
            } catch (const GpuDecodeFailedError& error) {
                release(slot);
                // Repeated timestamps are the file's: the GPU's decoding stays trusted.
                throw GpuDecodeFailedError(error.what(), state.backend,
                                           state.backend != software_decoder && !says_timestamps_repeat(error.what()));
            }
            if (!discarded) {
                return Picture{slot, pts};
            }
            release(slot);
        }
        if (code == nvf_timeout) {
            continue;
        }
        if (code == nvf_end) {
            try {
                state.checks.check_end();
            } catch (const GpuDecodeFailedError& error) {
                throw GpuDecodeFailedError(error.what(), state.backend,
                                           state.backend != software_decoder && !says_timestamps_repeat(error.what()));
            }
            return std::nullopt;
        }
        {
            const std::lock_guard lock(state.feed_mutex);
            if (state.feed_error) {
                throw GpuDecodeFailedError(*state.feed_error, state.backend);
            }
        }
        if (code == nvf_aborted) {
            throw GpuDecodeFailedError("decoding was stopped", state.backend);
        }
        const std::string said = state.error_text();
        if (state.backend != vvdec_decoder && says_the_size_changes(said)) {
            throw VideoSizeChanged(said, state.video);  // software decoding scales it (size_changes.h)
        }
        throw GpuDecodeFailedError(said.empty() ? state.decoder + " failed" : said, state.backend,
                                   state.backend != software_decoder && !says_the_file_is_unsuited(said));
    }
}

void GpuFrameStream::release(int slot) {
    if (state_->handle != nullptr) {
        state_->library->release(state_->handle, slot);
    }
}

long long GpuFrameStream::seeked_over() const {
    return state_->seek ? state_->seek->landed : 0;
}

bool GpuFrameStream::skip_after_seek(long long count, const CancelToken& cancel,
                                     const std::function<void(long long)>& on_skipped) {
    const RangeSeek& seek = *state_->seek;
    const long long saved = seeked_over();
    auto reported = std::chrono::steady_clock::now();
    long long previous = -1;
    while (true) {
        std::optional<Picture> picture;
        try {
            picture = next_picture(cancel);  // not next(): a failure here is the seek's (SeekRefused), not final
        } catch (const GpuDecodeFailedError& error) {
            // A decoder that refuses the file itself (an interlaced video, its chroma or bit depth) would refuse
            // it from its start too: that is no fault of the seek, which stays on for the run, and the pass goes
            // to FFmpeg as it would have unsought. Taken for the seek's, it turned seeking off for the run, the
            // pass was made again from the start by the same decoders, which refused again, and FFmpeg then
            // decoded the video from its start to the range (an interlaced H.264 Blu-ray: 408 s for 240 frames at
            // frame 60,000).
            if (says_the_file_is_unsuited(error.what())) {
                throw_final_if_software_only(error);
                throw;
            }
            throw SeekRefused(error.what());
        }
        if (!picture) {
            return false;
        }
        const long long number = picture_number_at(picture->pts, seek.first_pts, seek.time_base, seek.frame_rate);
        if (number < 0 || number > count || (previous >= 0 && number != previous + 1)) {
            release(picture->slot);
            throw SeekRefused("a picture with timestamp " + std::to_string(picture->pts) +
                              " is not the one its number should be after picture " + std::to_string(previous));
        }
        if (number == count) {
            state_->first_in_range = picture;
            return true;
        }
        release(picture->slot);
        previous = number;
        const auto now = std::chrono::steady_clock::now();
        if (on_skipped && now - reported >= std::chrono::milliseconds(250)) {
            reported = now;
            on_skipped(number + 1 - saved);  // numbered from the picture the seek landed on
        }
    }
}

bool GpuFrameStream::skip(long long count, const CancelToken& cancel,
                          const std::function<void(long long)>& on_skipped) {
    if (state_->seek) {
        return skip_after_seek(count, cancel, on_skipped);
    }
    auto reported = std::chrono::steady_clock::now();
    for (long long done = 0; done < count; ++done) {
        const std::optional<Picture> picture = next(cancel);
        if (!picture) {
            return false;
        }
        release(picture->slot);
        const auto now = std::chrono::steady_clock::now();
        if (on_skipped && now - reported >= std::chrono::milliseconds(250)) {
            reported = now;
            on_skipped(done + 1);
        }
    }
    return true;
}

Rational GpuFrameStream::time_base(const CancelToken& cancel) {
    const std::optional<Rational> found = state_->reader->wait_time_base(cancel);
    if (!found) {
        throw GpuDecodeFailedError("FFmpeg did not report the stream's time base");
    }
    return *found;
}

void GpuFrameStream::download(int slot, void* host) {
    State& state = *state_;
    if (state.library->download(state.handle, slot, host) != 0) {
        const std::string said = state.error_text();
        const GpuDecodeFailedError error(said.empty() ? state.decoder + " failed" : said, state.backend,
                                         state.backend != software_decoder);
        throw_final_if_software_only(error);
        throw error;
    }
}

std::uint8_t* GpuFrameStream::importable_buffer() {
    State& state = *state_;
    if (state.backend != vvdec_decoder) {
        throw std::logic_error("only vvdec-vulkan's decoder imports a buffer of its own");
    }
    if (state.importable == nullptr) {
        const std::size_t bytes =
            (state.frame_bytes + host_import_alignment - 1) / host_import_alignment * host_import_alignment;
        auto* const buffer =
            static_cast<std::uint8_t*>(::operator new(bytes, std::align_val_t{host_import_alignment}));
        if (!pin(buffer, bytes)) {
            ::operator delete(buffer, std::align_val_t{host_import_alignment});  // nothing was imported
            throw GpuDecodeUnavailableError("vvdec-vulkan's GPU cannot import host memory to copy its pictures into",
                                            std::string(vvdec_decoder));
        }
        state.importable = buffer;
    }
    return state.importable;
}

bool GpuFrameStream::gives_planes() const { return state_->lends_planes; }

FramePlanes GpuFrameStream::slot_planes(int slot) {
    State& state = *state_;
    if (!state.lends_planes) {
        throw std::logic_error("the planes of a picture that is downloaded");
    }
    std::array<const void*, 3> planes{};
    std::array<long long, 3> pitches{};
    if (state.library->slot_planes(state.handle, slot, planes.data(), pitches.data()) != 0) {
        const std::string said = state.error_text();
        const GpuDecodeFailedError error(said.empty() ? state.decoder + " failed" : said, state.backend,
                                         state.backend != software_decoder);
        throw_final_if_software_only(error);
        throw error;
    }
    FramePlanes frame;
    for (std::size_t plane = 0; plane < frame.size(); ++plane) {
        frame[plane] =
            Plane{static_cast<const std::uint8_t*>(planes[plane]), static_cast<std::ptrdiff_t>(pitches[plane])};
    }
    return frame;
}

void GpuFrameStream::copy_luma(int slot, std::uint64_t address, std::int64_t pitch) {
    State& state = *state_;
    if (state.library->copy_luma(state.handle, slot, address, pitch) != 0) {
        const std::string said = state.error_text();
        throw GpuDecodeFailedError(said.empty() ? "the GPU's decoder failed" : said, state.backend,
                                   state.backend != software_decoder);
    }
}

bool GpuFrameStream::copies_planes() const { return state_->handover && state_->library->copy_planes != nullptr; }

void GpuFrameStream::copy_planes(int slot, const std::array<std::uint64_t, 3>& addresses,
                                 const std::array<std::int64_t, 3>& pitches) {
    State& state = *state_;
    const std::array<unsigned long long, 3> places{addresses[0], addresses[1], addresses[2]};
    const std::array<long long, 3> rows{pitches[0], pitches[1], pitches[2]};
    if (state.library->copy_planes == nullptr ||
        state.library->copy_planes(state.handle, slot, places.data(), rows.data()) != 0) {
        const std::string said = state.library->copy_planes == nullptr ? std::string() : state.error_text();
        throw GpuDecodeFailedError(said.empty() ? "the GPU's decoder failed" : said, state.backend,
                                   state.library->copy_planes != nullptr && state.backend != software_decoder);
    }
}

void* GpuFrameStream::timeline() {
    State& state = *state_;
    if (!state.handover || state.library->timeline == nullptr || state.handle == nullptr) {
        return nullptr;
    }
    void* handle = nullptr;
    if (state.library->timeline(state.handle, &handle) != 0) {
        return nullptr;
    }
    return handle;
}

std::uint64_t GpuFrameStream::copy_luma_async(int slot, std::uint64_t address, std::int64_t pitch) {
    State& state = *state_;
    unsigned long long value = 0;
    if (state.library->copy_luma_async == nullptr ||
        state.library->copy_luma_async(state.handle, slot, address, pitch, &value) != 0) {
        const std::string said = state.library->copy_luma_async == nullptr ? std::string() : state.error_text();
        throw GpuDecodeFailedError(said.empty() ? "the GPU's decoder failed" : said, state.backend,
                                   state.library->copy_luma_async != nullptr && state.backend != software_decoder);
    }
    return value;
}

std::uint64_t GpuFrameStream::copy_planes_async(int slot, const std::array<std::uint64_t, 3>& addresses,
                                                const std::array<std::int64_t, 3>& pitches) {
    State& state = *state_;
    const std::array<unsigned long long, 3> places{addresses[0], addresses[1], addresses[2]};
    const std::array<long long, 3> rows{pitches[0], pitches[1], pitches[2]};
    unsigned long long value = 0;
    if (state.library->copy_planes_async == nullptr ||
        state.library->copy_planes_async(state.handle, slot, places.data(), rows.data(), &value) != 0) {
        const std::string said = state.library->copy_planes_async == nullptr ? std::string() : state.error_text();
        throw GpuDecodeFailedError(said.empty() ? "the GPU's decoder failed" : said, state.backend,
                                   state.library->copy_planes_async != nullptr && state.backend != software_decoder);
    }
    return value;
}

bool GpuFrameStream::gives_textures() const { return state_->handover && state_->library->slot_texture != nullptr; }

GpuFrameStream::Texture GpuFrameStream::slot_texture(int slot) {
    State& state = *state_;
    Texture texture;
    if (state.library->slot_texture == nullptr ||
        state.library->slot_texture(state.handle, slot, &texture.handle, &texture.width, &texture.height, &texture.x,
                                    &texture.y) != 0) {
        const std::string said = state.library->slot_texture == nullptr ? std::string() : state.error_text();
        throw GpuDecodeFailedError(said.empty() ? "the decoder's picture is not a texture" : said, state.backend,
                                   state.library->slot_texture != nullptr && state.backend != software_decoder);
    }
    return texture;
}

std::optional<std::pair<std::uint64_t, void*>> GpuFrameStream::import_memory(void* handle, std::uint64_t size,
                                                                             const SharedDevice* exporter) {
    State& state = *state_;
    if (!state.handover || state.handle == nullptr) {
        return std::nullopt;
    }
    unsigned long long address = 0;
    void* memory = nullptr;
    int result = -1;
    if (state.library->import_memory != nullptr) {  // NVIDIA's
        result = state.library->import_memory(state.handle, handle, size, 1, &address, &memory);
    } else if (state.library->import_vulkan != nullptr && exporter != nullptr) {  // AMD's
        result = state.library->import_vulkan(state.handle, handle, size, exporter->memory_type,
                                              exporter->device_uuid.data(), exporter->driver_uuid.data(), &address,
                                              &memory);
    }
    if (result != 0) {
        return std::nullopt;
    }
    return std::pair(static_cast<std::uint64_t>(address), memory);
}

void GpuFrameStream::unimport(void* memory) {
    if (state_->handle != nullptr && state_->library->unimport != nullptr) {
        state_->library->unimport(state_->handle, memory);
    }
}

const std::string& GpuFrameStream::backend() const { return state_->backend; }

bool GpuFrameStream::handover() const { return state_->handover; }

bool GpuFrameStream::shares_gpu_memory_with(const GpuFrameStream& other) const {
    return handover() && other.handover() && state_->library == other.state_->library &&
           state_->backend != vvdec_decoder;
}

bool GpuFrameStream::pin(void* host, std::uint64_t size) {
    State& state = *state_;
    return state.handover && state.library->pin != nullptr && state.handle != nullptr &&
           state.library->pin(state.handle, host, size) == 0;
}

void GpuFrameStream::unpin(void* host) {
    if (state_->handle != nullptr && state_->library->unpin != nullptr) {
        state_->library->unpin(state_->handle, host);
    }
}

void GpuFrameStream::download_planes(int slot, const std::array<void*, 3>& planes,
                                     const std::array<std::int64_t, 3>& pitches) {
    State& state = *state_;
    const std::array<long long, 3> rows{pitches[0], pitches[1], pitches[2]};
    if (state.library->download_planes == nullptr ||
        state.library->download_planes(state.handle, slot, planes.data(), rows.data()) != 0) {
        const std::string said = state.library->download_planes == nullptr ? std::string() : state.error_text();
        throw GpuDecodeFailedError(said.empty() ? "the GPU's decoder failed" : said, state.backend,
                                   state.library->download_planes != nullptr && state.backend != software_decoder);
    }
}

void GpuFrameStream::close() {
    State& state = *state_;
    if (state.handle == nullptr) {
        return;
    }
    state.closing = true;
    if (state.library->scale_note != nullptr) {
        std::array<char, 1024> note{};
        state.library->scale_note(state.handle, note.data(), static_cast<int>(note.size()));
        if (const std::string text = buffer_text(note.data(), note.size()); !text.empty()) {
            logger.warning(state.file_name + ": scaled on the CPU, not the GPU: " + text);
        }
    }
    state.library->abort(state.handle);
    state.reader->close();
    bool feeder_stopped = true;
    if (state.feeder.joinable()) {
        std::unique_lock lock(state.feeder_mutex);
        feeder_stopped = state.feeder_ended_signal.wait_for(lock, feeder_timeout, [&] { return state.feeder_ended; });
        lock.unlock();
        if (feeder_stopped) {
            state.feeder.join();
        } else {
            state.feeder.detach();  // it holds the state, which lives on with it
        }
    }
    if (!feeder_stopped) {
        // Never seen: leaking the decoder is safer than freeing it under the
        // running thread.
        logger.error("The " + state.backend + " decoder's feeding thread did not stop; its decoder is left open");
    } else if (!close_decoder(*state.library, state.handle)) {
        logger.error(state.file_name + ": the " + state.backend + " decoder did not close in " +
                     std::to_string(close_timeout.count()) + " s; it is left open");
    } else if (state.importable != nullptr) {
        // The decoder released its import as it closed (a decoder left open keeps the buffer)
        ::operator delete(state.importable, std::align_val_t{host_import_alignment});
        state.importable = nullptr;
    }
    state.handle = nullptr;
}

GpuFrameStream open_pass_stream(const VideoInfo& info, const DecodePlan& plan, int pool, const std::string& backend,
                                bool vvdec, int vvdec_device, const std::string& ffmpeg, const std::string& ffprobe,
                                bool handover) {
    if (!vvdec) {
        return GpuFrameStream(info, plan, 0, pool, backend, ffmpeg, ffprobe, handover);
    }
    try {
        return GpuFrameStream(info, plan, vvdec_device, pool, vvdec_decoder, ffmpeg, ffprobe, handover);
    } catch (const GpuDecodeUnavailableError& error) {
        throw GpuDecodeUnavailableError(error.what(), std::string(vvdec_decoder));
    }
}

void require_same_range(const VideoInfo& source, const VideoInfo& distorted) {
    if (source.full_range() != distorted.full_range()) {
        throw GpuDecodeUnavailableError("one video is full range and the other limited, which FFmpeg converts");
    }
}

std::vector<DecodePlan> plan_pair(const VideoInfo& source, const VideoInfo& distorted,
                                  const std::optional<CropBox>& source_crop,
                                  const std::optional<CropBox>& distorted_crop, std::pair<int, int> size,
                                  int bit_depth, bool luma_only, const std::string& scale_algorithm,
                                  const std::pair<std::string, std::string>& decoders) {
    std::vector<DecodePlan> plans;
    for (const bool test_video : {true, false}) {
        const VideoInfo& info = test_video ? distorted : source;
        DecodePlan plan =
            plan_decode(info, test_video ? distorted_crop : source_crop, 6, luma_only, size, scale_algorithm);
        widen_to(plan, info, bit_depth);
        const auto [supported, refusal] = decoder_supports(0, plan, test_video ? decoders.second : decoders.first);
        if (!supported) {
            throw GpuDecodeUnavailableError(refusal);
        }
        plans.push_back(plan);
    }
    return plans;
}

void require_frames_of_size(const std::vector<DecodePlan>& plans, std::pair<int, int> size, int bit_depth) {
    const std::size_t luma_bytes =
        static_cast<std::size_t>(size.first) * static_cast<std::size_t>(size.second) * bytes_per_sample(bit_depth);
    const std::size_t frame_bytes = PackedFrame(size.first, size.second, bit_depth).bytes();
    if (std::any_of(plans.begin(), plans.end(), [&](const DecodePlan& plan) {
            return plan.frame_bytes() != (plan.luma_only ? luma_bytes : frame_bytes);
        })) {
        throw GpuDecodeUnavailableError("the decoders' frames are not the size compared at");
    }
}

void widen_to(DecodePlan& plan, const VideoInfo& info, int bit_depth) {
    if (plan.bit_depth < bit_depth) {
        plan.widen = info.full_range() ? widen_repeat : widen_shift;
    }
    if (plan.bit_depth > bit_depth) {
        throw GpuDecodeUnavailableError("the videos are compared at " + std::to_string(bit_depth) +
                                        " bits and one is " + std::to_string(plan.bit_depth) + "-bit");
    }
}

namespace {

// Thrown into the test video's pass over its first pictures when the
// reference's ended or failed first: no pair can follow.
struct ReferenceStopped {};

// Passes over the test video's first `test_count` pictures and the
// reference's first `reference_count` (score_frame_pairs; they differ by the
// videos' leads), each on its own decoder at once, telling `on_skipped` how
// far the slower one is, in pictures short of its count. False when either
// video ends first. Should one fail or be cancelled, the other is stopped
// before the error goes on.
bool skip_both(GpuFrameStream& test, GpuFrameStream& reference, long long test_count, long long reference_count,
               const CancelToken& cancel, const std::function<void(long long)>& on_skipped) {
    // Progress counts the pictures of the longer pass over, the shorter one's
    // as far along it.
    const long long count = std::max(test_count, reference_count);
    const auto scaled = [count](long long done, long long of) {
        return of >= count || of <= 0 ? done : done + (count - of);
    };
    std::atomic<long long> reference_skipped = 0;
    std::atomic<bool> reference_stopped = false;  // it ended or failed before its count
    CancelToken reference_cancel;                 // the reference's own, stopped with the test video's pass
    auto reference_skip = std::async(std::launch::async, [&] {
        try {
            const bool has = reference.skip(reference_count, reference_cancel,
                                            [&](long long done) { reference_skipped = scaled(done, reference_count); });
            reference_stopped = !has;
            return has;
        } catch (...) {
            reference_stopped = true;
            throw;
        }
    });
    bool test_has = false;
    try {
        test_has = test.skip(test_count, cancel, [&](long long done) {
            if (reference_stopped) {
                throw ReferenceStopped{};
            }
            if (on_skipped) {
                on_skipped(std::min(scaled(done, test_count), reference_skipped.load()));
            }
        });
    } catch (const ReferenceStopped&) {
        return reference_skip.get();  // false, or the reference's error
    } catch (...) {
        reference_cancel.cancel();
        try {
            static_cast<void>(reference_skip.get());  // only to wait for it
        } catch (...) {
            // The test video's error is the one to report.
        }
        throw;
    }
    if (!test_has) {
        reference_cancel.cancel();  // the comparison ends with the test video
    }
    while (reference_skip.wait_for(std::chrono::milliseconds(100)) != std::future_status::ready) {
        if (cancel.cancelled()) {
            reference_cancel.cancel();  // a cancel of the run while the reference is still passing over
        } else if (test_has && on_skipped) {
            on_skipped(reference_skipped.load());  // the reference catching up
        }
    }
    try {
        return reference_skip.get() && test_has;
    } catch (const Cancelled&) {
        if (!test_has) {
            return false;
        }
        throw;
    }
}

// The frames per second since the first frame came, for the speed and time
// left on the progress line. The wait for that frame is left out: it is the
// decoders' start-up (the GPU VVC decoder's first run compiles its shaders
// for tens of seconds), and spread over the few frames done it read as
// "0.0 fps, 1:13:30 remaining" on a run that then took seconds. 0 (nothing
// shown) until a frame has come after the first.
class FrameRate {
public:
    using Clock = std::chrono::steady_clock;

    // The first frame came at `now`, with `frames` counted; later calls do nothing.
    void first(Clock::time_point now, long long frames) {
        if (!first_) {
            first_ = {now, frames};
        }
    }

    double fps(Clock::time_point now, long long frames) const {
        if (!first_ || frames <= first_->second) {
            return 0.0;
        }
        const double seconds = std::chrono::duration<double>(now - first_->first).count();
        return seconds > 0 ? static_cast<double>(frames - first_->second) / seconds : 0.0;
    }

private:
    std::optional<std::pair<Clock::time_point, long long>> first_;
};

// "1.2 s": a span of the pass's start for the log.
std::string seconds_text(std::chrono::steady_clock::duration span) {
    return format_fixed(std::chrono::duration<double>(span).count(), 1) + " s";
}

}  // namespace

void score_frame_pairs(GpuFrameStream& test, GpuFrameStream& reference, const FrameRange& range,
                       long long total_frames, const std::function<void(int, int)>& score,
                       const std::function<void(long long, long long, double)>& on_progress,
                       const CancelToken& cancel, const SlotReleases& releases) {
    SlotReleases release = releases;
    if (!release.test) {
        release.test = [&test](int slot) { test.release(slot); };
    }
    if (!release.reference) {
        release.reference = [&reference](int slot) { reference.release(slot); };
    }
    // Progress counts the frames passed over to the range too, which can be
    // most of the time a range late in a long video takes; a seek's are not.
    // Each video passes over its own frames before the range: its lead too.
    const long long test_skip = test_frames(range).decode_start;
    const long long reference_skip = source_frames(range).decode_start;
    const long long skipped = std::max(test_skip - test.seeked_over(), reference_skip - reference.seeked_over());
    const long long whole = total_frames + skipped;
    // The start of the pass is logged in steps (the decoders' first pictures,
    // the first pair's scoring, the pairs until the first progress report
    // after it), for a slow start to show where its time went.
    auto started = std::chrono::steady_clock::now();
    FrameRate skip_rate;
    if ((test_skip > 0 || reference_skip > 0) &&
        !skip_both(test, reference, test_skip, reference_skip, cancel, [&](long long done) {
            if (on_progress) {
                const auto now = std::chrono::steady_clock::now();
                if (done > 0) {  // it is also called while the first frame is awaited
                    skip_rate.first(now, done);
                }
                on_progress(done, whole, skip_rate.fps(now, done));
            }
        })) {
        return;  // the videos end before the range
    }
    if (range.decode_start > 0) {
        const auto now = std::chrono::steady_clock::now();
        logger.info("Passed over the frames before the range in " + seconds_text(now - started));
        started = now;
    }
    const std::optional<long long> limit =
        range.decode_end ? std::optional(*range.decode_end - range.decode_start) : std::nullopt;
    auto reported = std::chrono::steady_clock::now();
    long long reported_count = -1;  // the count last reported, so the last one is not sent twice
    FrameRate rate;
    std::chrono::steady_clock::time_point first_pair;  // when the first pair came
    bool start_logged = false;  // the pairs until the first report after the first pair
    long long count = 0;
    while (!limit || count < *limit) {
        const std::optional<GpuFrameStream::Picture> test_picture = test.next(cancel);
        if (!test_picture) {
            break;
        }
        const std::optional<GpuFrameStream::Picture> reference_picture = reference.next(cancel);
        if (!reference_picture) {
            release.test(test_picture->slot);
            break;
        }
        if (count == 0) {
            first_pair = std::chrono::steady_clock::now();
            if (on_progress) {
                // The first pair is decoded: scoring starts now. The run times the
                // pass's fps from its first report (job_runner), so this one must
                // not wait for the interval below, or the frames scored meanwhile
                // would count without their time.
                reported = first_pair;
                reported_count = skipped;
                on_progress(skipped, whole, 0.0);
            }
        }
        score(test_picture->slot, reference_picture->slot);
        release.test(test_picture->slot);
        release.reference(reference_picture->slot);
        ++count;
        const auto now = std::chrono::steady_clock::now();
        if (count == 1) {
            rate.first(now, skipped + count);
            logger.info("The decoders gave their first pictures " + seconds_text(first_pair - started) +
                        (range.decode_start > 0 ? " after the frames before the range" : " after they started") +
                        "; the first pair was scored in " + seconds_text(now - first_pair));
        }
        if (on_progress && now - reported >= std::chrono::milliseconds(250)) {
            if (!start_logged) {
                start_logged = true;
                logger.info(std::to_string(count) + " pairs scored in the " + seconds_text(now - first_pair) +
                            " after the first came");
            }
            reported = now;
            reported_count = skipped + count;
            on_progress(skipped + count, whole, rate.fps(now, skipped + count));
        }
    }
    // The frames since the last report: without them a pass shorter than the
    // interval would end on the start's count, none scored, and no fps.
    if (on_progress && count > 0 && reported_count != skipped + count) {
        on_progress(skipped + count, whole, rate.fps(std::chrono::steady_clock::now(), skipped + count));
    }
}

}  // namespace vml
