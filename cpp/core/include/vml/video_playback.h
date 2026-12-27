// FFmpeg-backed playback command builders for Video Compare: decodes each video
// into 8-bit RGBA over a pipe (using hardware decode + libplacebo where
// available) and spawns ffplay for the reference audio track.
#pragma once

#include <cmath>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <vector>

#include "vml/frame_extract.h"
#include "vml/geometry.h"
#include "vml/hardware_decoding.h"

namespace vml {

// Default number of test videos decoded simultaneously (active + 2 neighbours).
inline constexpr int default_compare_decoded_videos = 3;

// Use the same nearest-frame rule in the player, the decoder and the fallback.
// Multiply first so a half-frame tie (2300 ms at 25 fps) stays a tie.
inline long long playback_frame_at_ms(double ms, double fps) {
    return static_cast<long long>(std::nearbyint(ms * fps / 1000));
}

inline long long playback_frame_at_ns(std::int64_t ns, double fps) {
    return static_cast<long long>(std::nearbyint(static_cast<double>(ns) * fps / 1e9));
}

// Builds a self-comparison recipe for playing the reference video (at native
// size, or downscaled to fit the test video's size if `native` is false).
FrameComparison source_playback_comparison(const FrameComparison& comparison, bool native = true);

// Returns the downscale target for a source playback recipe, or nullopt if played at native size.
std::optional<Size> source_scaled_size(const FrameComparison& recipe);

// Selects up to `width` test-video indices to keep decoding: `selected` first,
// then alternating next/previous neighbours wrapping around the list.
std::vector<int> neighbour_indices(int count, int selected, int width = default_compare_decoded_videos);

// Computes the largest even decode dimensions fitting within `maximum` (never
// upscaling). Throws std::invalid_argument if `comparison` has no valid size.
Size playback_dimensions(const FrameComparison& comparison, std::optional<Size> maximum = std::nullopt);

// FFmpeg decode/processing pipeline tiers, ordered fastest to most compatible:
// NVIDIA GPU interop -> hw decode + system-memory transfer -> CPU decode + GPU
// libplacebo -> pure CPU.
enum class PlaybackProcessing { interop, transfer, software, cpu };

// Returns the ordered fallback chain of processing modes for `hwaccel` (nullopt = CPU decode).
std::vector<PlaybackProcessing> playback_modes(const std::optional<std::string>& hwaccel);

// Builds the FFmpeg command streaming `side` of `comparison` from `start_frame`
// as raw 8-bit RGBA on stdout at playback_dimensions(comparison, maximum).
std::vector<std::string> build_playback_command(const std::string& ffmpeg, const FrameComparison& comparison,
                                                FrameSide side, long long start_frame,
                                                const PreviewColorSettings& colors, const HardwareDecoding& plan,
                                                std::optional<Size> maximum, PlaybackProcessing processing,
                                                const SeekTiming& timing = {});

// Locates `ffplay` alongside `ffmpeg`, or returns nullopt if absent.
std::optional<std::filesystem::path> ffplay_beside(const std::string& ffmpeg);

// Builds an audio-only `ffplay` command for the reference soundtrack starting
// at `start_frame` (using `first_picture` for MPEG-TS/PS), or nullopt if FPS is unknown.
std::optional<std::vector<std::string>> build_audio_command(const std::filesystem::path& ffplay,
                                                            const FrameComparison& comparison, long long start_frame,
                                                            std::optional<double> first_picture = std::nullopt);

}  // namespace vml
