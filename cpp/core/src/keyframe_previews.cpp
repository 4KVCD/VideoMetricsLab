// The software decoder's keyframe previews and packet listing:
// a keyframe's luma, a preview's frames' lumas and a video's packets, read
// by the software decoder's library with libavformat handed to it.

#include "vml/keyframe_previews.h"

#include <array>
#include <mutex>

#include "gpu_frames_parts.h"
#include "vml/decode_errors.h"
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

}  // namespace vml
