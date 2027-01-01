// Video metadata (VideoInfo), black-bar crop types (CropBox, CropChoice), and
// scaling/GPU-vendor enums.
#pragma once

#include <filesystem>
#include <map>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace vml {

// A valid frame may last several seconds. Only an unknown rate needs a fallback.
inline double frame_rate_or_one(double fps) { return fps > 0 ? fps : 1.0; }

// Black-bar cropping policy: detect and crop both (`automatic`), crop neither
// (`none`), detect/crop source only (`source_only`, for pre-cropped encodes),
// or apply user-entered edges (`manual`). Append new values only at the end
// (serialized as integers across child processes).
enum class CropMode { automatic, none, source_only, manual };

// Serializes CropMode for cache keys and logs: "auto", "none", "source", or "manual".
const char* crop_mode_text(CropMode mode);

// True if `mode` runs black-bar detection (`automatic` or `source_only`).
inline bool detects_black_bars(CropMode mode) {
    return mode == CropMode::automatic || mode == CropMode::source_only;
}

// GPU vendor preference for hardware decoding (`automatic` picks available; `none` forces CPU).
enum class GpuVendor { automatic, nvidia, intel, amd, none };

// Maps a PCI vendor ID to GpuVendor (GpuVendor::none if unrecognized).
GpuVendor vendor_of_pci_id(unsigned id);

// Uppercase vendor label for logs/UI ("NVIDIA", "INTEL", "AMD", or empty).
std::string_view vendor_label(GpuVendor vendor);
// Display-cased vendor name for GUI/CLI ("NVIDIA", "Intel", "AMD", or empty).
std::string_view maker_name(GpuVendor vendor);

// Which video is scaled when source and test resolutions differ.
enum class ScaleDirection {
    // Default: scale source to test size (evaluates quality at delivered resolution).
    source_to_distorted,
    // Scale test up to source size (evaluates quality as viewed at source resolution).
    distorted_to_source,
};

// Crop rectangle in pixel coordinates.
struct CropBox {
    int w = 0;
    int h = 0;
    int x = 0;
    int y = 0;

    // Formats as an FFmpeg filter ("crop=w:h:x:y").
    std::string as_filter() const;
    // Test the remaining space so even a malformed offset cannot overflow an edge.
    bool fits(int frame_width, int frame_height) const {
        return w > 0 && h > 0 && w <= frame_width && h <= frame_height && x >= 0 && y >= 0 &&
               x <= frame_width - w && y <= frame_height - h;
    }
    // True if this crop keeps the entire `frame_width` x `frame_height` frame.
    bool is_noop(int frame_width, int frame_height) const;
    bool operator==(const CropBox&) const = default;
};

// Resolution-independent manual crop margins (pixels removed from each edge).
struct CropEdges {
    int top = 0;
    int bottom = 0;
    int left = 0;
    int right = 0;

    bool none() const { return top == 0 && bottom == 0 && left == 0 && right == 0; }
    bool operator==(const CropEdges&) const = default;
};

// Cropping configuration for a comparison pair (manual edges used only when mode == manual).
struct CropChoice {
    CropMode mode = CropMode::automatic;
    CropEdges source;
    CropEdges test;

    CropChoice() = default;
    explicit CropChoice(CropMode crop_mode, CropEdges source_crop = {}, CropEdges test_crop = {})
        : mode(crop_mode), source(source_crop), test(test_crop) {}
    bool operator==(const CropChoice&) const = default;
};

// Probed video stream metadata (populated by ffprobe.h).
struct VideoInfo {
    std::filesystem::path path;
    int width = 0;
    int height = 0;
    double fps = 0.0;
    double duration = 0.0;
    long long nb_frames = 0;
    std::string codec_name;
    // Codec profile from ffprobe (e.g. "High", "High 4:4:4 Predictive"); empty if absent.
    std::string profile;
    int level = 0;  // codec level from ffprobe (e.g. HEVC 153 = 5.1); <=0 if absent
    std::string sar = "1:1";
    std::string pix_fmt;
    long long bit_rate = 0;  // bits/s, 0 if unknown
    // True if `bit_rate` is whole-file bitrate (including audio) because stream rates were unknown.
    bool bit_rate_whole_file = false;
    // True if `bit_rate` was estimated by subtracting non-video streams/overhead from file size.
    bool bit_rate_estimated = false;
    // Video stream byte count from trusted Matroska statistics tags; 0 if unknown.
    long long stream_bytes = 0;
    // Container/stream muxer and encoder tags (not in-stream SEI); empty if absent.
    std::string writing_library;
    std::string encoder;
    std::string encoder_settings;
    // ffprobe `r_frame_rate` (diverges from `average_fps` on VFR streams).
    double nominal_fps = 0.0;
    // ffprobe `avg_frame_rate`; 0 if absent.
    double average_fps = 0.0;
    // True for soft 3:2 pulldown (e.g. 23.976p flagged as 29.97i): `fps` reflects
    // decoded picture rate while `nominal_fps`/`average_fps` keep ffprobe's values.
    bool soft_pulldown = false;
    // Stream colour metadata; empty if untagged.
    std::string color_range;
    std::string color_space;
    std::string color_transfer;
    std::string color_primaries;
    std::string chroma_location;
    // Field order from ffprobe ("progressive", "tt", etc.); used by `vml-cli inspect`,
    // not serialized into saved results or child-process JSON.
    std::string field_order;
    // Container format or raw demuxer name (e.g. "matroska,webm", "hevc").
    std::string format_name;
    // Timestamp (seconds) of the first video frame relative to file start.
    double start_offset = 0.0;
    // Non-video lead-in included in `duration` (e.g. Matroska start > 0); 0 otherwise.
    double lead_in = 0.0;
    // True for raw bitstreams or YUV files with a known frame rate (from header, GUI, or `--fps`).
    bool timed_raw = false;
    // Display rotation metadata in degrees (0, 90, 180, 270); frames stay unrotated.
    int rotation = 0;
    // True when initial coded frames differ from the sequence-header size (e.g. AV1
    // superres/adaptive start); triggers SizeChangeMarks from frame 0.
    bool coded_at_another_size = false;
    // True for monochrome H.264 (reported by ffprobe as 4:2:0); forced to CPU decode
    // because NVIDIA hardware decode leaves neutral chroma uninitialized.
    bool monochrome_h264 = false;
    // The dimensions and pixel format describe reconstructed pictures, not the base bitstream.
    bool lcevc = false;
    // True for VVC streams using palette mode (unsupported by VVdeC; routed to FFmpeg).
    bool vvc_palette = false;
    // Fixed target dimensions for videos with mid-stream size/format changes (size_changes.h).
    std::optional<std::pair<int, int>> scaled_to;
    // With `scaled_to`: true if mid-stream change kept dimensions (pixel format/colour flip).
    bool keeps_its_size = false;
    // Intermediate downscale target for resolution round-trip tests; nullopt otherwise.
    std::optional<std::pair<int, int>> resample_via;
    // Bitmask of FilmGrainKind flags detected in the stream (0 = none, nullopt = not scanned).
    std::optional<unsigned> film_grain;
    // User choice to score with (true) or without (false) film grain; nullopt defaults to with.
    std::optional<bool> with_film_grain;
    // Whether the container has an audio stream (nullopt if not probed); avoids spawning ffplay without audio.
    std::optional<bool> has_audio;
    // Absolute container origin in seconds from the current import, for playback only.
    // Absent in saved results until the file is probed again.
    std::optional<double> file_start_seconds;
    // Static HDR tags reported by the container. Keep exact rational values for export.
    std::map<std::string, std::string> mastering_display;
    std::map<std::string, unsigned> content_light;

    // Effective frame dimensions entering the comparison pipeline (`scaled_to` or native).
    std::pair<int, int> frame_size() const { return scaled_to.value_or(std::pair(width, height)); }
    // Active video duration excluding `lead_in`.
    double length_seconds() const { return duration - lead_in; }
    // Reported `nb_frames` if positive, otherwise `length_seconds() * fps`.
    long long estimated_frame_count() const;
    // True for raw streams without a known frame rate (cannot be compared until set).
    bool frame_rate_unknown() const { return is_raw_stream() && !timed_raw; }
    // With no presentation timestamps, ASF's VC-1 decode ticks can be
    // used in display order only at a known, constant picture rate.
    bool can_use_vc1_decode_ticks() const {
        return format_name == "asf" && (codec_name == "vc1" || codec_name == "wmv3") &&
               fps > 0 && !soft_pulldown && !is_variable_frame_rate();
    }
    // Containers may omit field order even for progressive DNxHR.
    bool marked_interlaced() const {
        return !field_order.empty() && field_order != "progressive" && field_order != "unknown";
    }
    // Assigns `frames_per_second` (>0) to a raw stream and derives duration/bitrate from `nb_frames`.
    void set_frame_rate(double frames_per_second);
    // Clears guessed/assigned raw-stream frame rate, duration, and bitrate.
    void forget_frame_rate();
    // Copies bitrate and its estimation flags from a freshly probed VideoInfo of the same file.
    void take_bit_rate(const VideoInfo& from);
    // Replaces cached metadata with freshly probed `read` while preserving runtime
    // `scaled_to` / `keeps_its_size` discoveries. Not for run files (use take_read_details()).
    void take_current_reading(const VideoInfo& read);
    // True for bare elementary bitstreams (.hevc, .264, ...) or raw .yuv files.
    bool is_raw_stream() const;
    // True if full-range (pc/jpeg) or untagged `yuvj*` pixel format.
    bool full_range() const;
    // FFmpeg pre-`-i` options: probe_options() plus `-reinit_filter 0` when `scaled_to` is set.
    std::vector<std::string> input_options() const;
    // Input options valid for both ffprobe and FFmpeg (raw YUV format/size/pix_fmt, `-framerate`).
    std::vector<std::string> probe_options() const;
    // input_options() for scoring decode, adding `-export_side_data film_grain` when
    // grain is disabled. Throws FilmGrainRefusal for H.274 grain (FFmpeg truncates to 8-bit).
    std::vector<std::string> decode_options() const;
    // True if `nominal_fps` and `average_fps` diverge beyond rounding (excluding soft pulldown).
    bool is_variable_frame_rate() const;
    bool operator==(const VideoInfo&) const = default;
};

// Thrown when ffprobe fails to inspect a file; what() explains why.
class ProbeError : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

// Returns true if `path` is a raw `.yuv` file requiring explicit size, pix_fmt, and fps.
bool is_raw_yuv(const std::filesystem::path& path);

// Parses a user-entered frame rate as an exact integer fraction ("24000/1001",
// numerator/denominator < 2^53) or decimal ("23.976"), or std::nullopt.
std::optional<double> typed_frame_rate(const std::string& text);
// Bounds for user-entered frame rates to reject typos before passing to FFmpeg.
inline constexpr double lowest_typed_frame_rate = 0.001;
inline constexpr double highest_typed_frame_rate = 10000;

}  // namespace vml
