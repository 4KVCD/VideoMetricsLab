// The software decoder's keyframe previews and packet listing:
// a keyframe's luma, a preview's frames' lumas and a video's packets, read
// by the software decoder's library with libavformat handed to it; and an AV2
// keyframe's luma, read by the app's AV2 reader.

#include "vml/keyframe_previews.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <mutex>

#include "decode_plan_parts.h"
#include "gpu_frames_parts.h"
#include "packet_reader.h"
#include "vml/av2_stream.h"
#include "vml/decode_errors.h"
#include "vml/frame_sync.h"
#include "vml/packet_listing.h"
#include "vml/platform/library.h"
#include "vml/platform/system.h"

namespace vml {

using namespace frames_parts;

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

// What nvf_keyframe_luma's or nvf_previews_luma's status means
KeyframeLuma keyframe_luma_result(int status) {
    switch (status) {
    case NVF_FRAME:
        return KeyframeLuma::picture;
    case NVF_END:
        return KeyframeLuma::none;
    case NVF_ABORTED:
        return KeyframeLuma::stopped;
    default:
        return KeyframeLuma::refused;
    }
}

// software_sampled_keyframes' callbacks, the same.
struct SampledCalls {
    const std::function<bool()>& stop;
    const std::function<void(const KeyframePicture&)>& sink;
    bool failed = false;  // the sink threw
};

int sampled_stop(void* context) {
    auto* calls = static_cast<SampledCalls*>(context);
    try {
        return calls->failed || calls->stop() ? 1 : 0;
    } catch (...) {
        return 1;
    }
}

void sampled_sink(void* context, long long at_us, const unsigned char* luma, long long pitch, int width, int height,
                  int bit_depth) {
    auto* calls = static_cast<SampledCalls*>(context);
    try {
        calls->sink({static_cast<double>(at_us) / 1e6, luma, static_cast<std::ptrdiff_t>(pitch), width, height,
                     bit_depth});
    } catch (...) {
        calls->failed = true;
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
    while ((code = library.pop(handle, 100, &slot, &pts)) == NVF_TIMEOUT) {
        if (stop()) {
            return KeyframeLuma::stopped;
        }
    }
    if (code != NVF_FRAME) {
        why = code == NVF_END ? "its keyframe gave no picture to show" : decoder.error();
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
    case NVF_END:
        return PacketsRead::read;
    case NVF_ABORTED:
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

KeyframeLuma software_previews_luma(const std::filesystem::path& path, const std::vector<long long>& starts_us,
                                    int count, int threads, const std::function<bool()>& stop,
                                    const std::function<unsigned char*(int, int, std::string_view)>& target,
                                    std::vector<int>& pictures, std::string& why) {
    const DecoderLibrary* library = keyframe_library(why);
    if (library == nullptr) {
        return KeyframeLuma::refused;
    }
    if (library->previews_luma == nullptr) {
        why = "the software decoder is out of date: build it again (scripts/build_gpu_frames.ps1)";
        return KeyframeLuma::refused;
    }
    KeyframeCalls calls{stop, target};
    std::array<char, 512> said{};
    pictures.assign(starts_us.size(), -1);
    const int result = library->previews_luma(platform::path_text(path).c_str(), starts_us.data(),
                                              static_cast<int>(starts_us.size()), count, threads, keyframe_stop,
                                              keyframe_target, &calls, pictures.data(), said.data(),
                                              static_cast<int>(said.size()));
    pictures.erase(std::find(pictures.begin(), pictures.end(), -1), pictures.end());
    why = buffer_text(said.data(), said.size());
    return keyframe_luma_result(result);
}

SampledKeyframes software_sampled_keyframes(const std::filesystem::path& path, const std::vector<double>& times,
                                            const std::function<bool()>& stop,
                                            const std::function<void(const KeyframePicture&)>& sink,
                                            std::string& why) {
    const DecoderLibrary* library = keyframe_library(why);
    if (library == nullptr) {
        return SampledKeyframes::refused;
    }
    if (library->sampled_keyframes == nullptr) {
        why = "the software decoder is out of date: build it again (scripts/build_gpu_frames.ps1)";
        return SampledKeyframes::refused;
    }
    std::vector<long long> microseconds;
    for (const double time : times) {
        microseconds.push_back(std::llround(time * 1e6));
    }
    SampledCalls calls{stop, sink};
    std::array<char, 512> said{};
    const int result = library->sampled_keyframes(platform::path_text(path).c_str(), microseconds.data(),
                                                  static_cast<int>(microseconds.size()), sampled_stop, sampled_sink,
                                                  &calls, said.data(), static_cast<int>(said.size()));
    why = buffer_text(said.data(), said.size());
    switch (result) {
    case NVF_END:
        return SampledKeyframes::done;
    case NVF_TIMEOUT:
        return SampledKeyframes::no_index;
    case NVF_ABORTED:
        return SampledKeyframes::stopped;
    default:
        return SampledKeyframes::refused;
    }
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

}  // namespace vml
