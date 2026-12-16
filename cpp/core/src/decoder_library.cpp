// The decoder libraries (gpu_frames_parts.h): each loaded once and kept for the
// life of the process, with the software decoder's own libraries handed to
// it, and a decoder closed on a thread of its own, waited for only so long.

#include "vml/decoder_choice.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <condition_variable>
#include <cstring>
#include <exception>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <system_error>
#include <thread>

#include "gpu_frames_parts.h"
#include "vml/app_log.h"
#include "vml/decode_errors.h"
#include "vml/model_select.h"
#include "vml/platform/library.h"
#include "vml/platform/system.h"
#include "vml/python_text.h"

namespace vml {

namespace {

// The decoders close_decoder left open, counted (stuck_decoders).
std::atomic<int> stuck_closes{0};

}  // namespace

namespace frames_parts {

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

// The folder of the software decoder's libraries (gpu_frames_parts.h).
std::filesystem::path software_folder() { return resource_folder() / "tools" / "ffmpeg"; }

namespace {

// The decoder libraries loaded (load_decoder), and what the software decoder
// is given. A static: they are unloaded as the program's statics end, but
// for the decoders a thread was left running in (keep_decoder_loaded).
struct LoadedDecoders {
    LoadedDecoders() = default;
    LoadedDecoders(const LoadedDecoders&) = delete;
    LoadedDecoders& operator=(const LoadedDecoders&) = delete;
    // A kept decoder's entry is let go of, not ended: the thread still in it
    // calls its library through the entry's function pointers, which outlive
    // this destructor with it.
    ~LoadedDecoders() {
        for (auto& entry : decoders) {
            if (kept.contains(entry.second.get())) {
                (void)entry.second.release();
            }
        }
    }

    std::mutex mutex;
    std::map<std::string, std::unique_ptr<DecoderLibrary>, std::less<>> decoders;
    // The libraries the software decoder is given, kept loaded with it. Each
    // is loaded by its path, which finds the libraries it needs beside it.
    // Loaded once: the Apple decoder, which shares its library, is given the
    // same.
    std::vector<platform::DynamicLibrary> software_libraries;
    std::optional<std::array<void*, 4>> software_handles;
    std::set<const DecoderLibrary*> kept;  // keep_decoder_loaded's
};

LoadedDecoders& loaded_decoders() {
    static LoadedDecoders loaded;
    return loaded;
}

}  // namespace

// Loads a decoder library once, and keeps it for the life of the process.
// Throws GpuDecodeUnavailableError when it is not bundled or will not load.
void* open_decoder(const DecoderLibrary& library, const Params& params, const std::optional<StreamFormat>& format,
                   bool keeps_own_chroma, std::string& said) {
    const auto open_stream =
        keeps_own_chroma && library.open_keeping_chroma ? library.open_keeping_chroma : library.open_stream;
    if (format && open_stream == nullptr) {
        said = "this decoder takes 4:2:0 video alone";
        return nullptr;
    }
    std::array<char, 1024> error{};
    const int size = static_cast<int>(error.size());
    void* const opened = format ? open_stream(&params, &*format, error.data(), size)
                                : library.open(&params, error.data(), size);
    said = opened == nullptr ? buffer_text(error.data(), error.size()) : std::string();
    return opened;
}

const DecoderLibrary& load_decoder(std::string_view backend) {
    LoadedDecoders& loaded = loaded_decoders();
    std::vector<platform::DynamicLibrary>& software_libraries = loaded.software_libraries;
    std::optional<std::array<void*, 4>>& software_handles = loaded.software_handles;
    const std::lock_guard lock(loaded.mutex);
    if (const auto found = loaded.decoders.find(backend); found != loaded.decoders.end()) {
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
    std::optional<platform::DynamicLibrary> opened;
    try {
        opened.emplace(path);
    } catch (const platform::LibraryError& error) {
        throw GpuDecodeUnavailableError(std::string("the GPU frame decoder could not be loaded: ") + error.what());
    }
    const auto out_of_date = [&path](const std::string& why) {
        return GpuDecodeUnavailableError("the frame decoder (" + platform::path_text(path.filename()) +
                                         ") is out of date" + why +
                                         ": build it again (scripts/build_gpu_frames.ps1)");
    };
    // One built for another Params layout would read the fields it is given
    // as other ones: one older than the film grain fields would never read
    // them, and add the grain whatever the video is scored with.
    if (const auto version = optional_function<decltype(&::nvf_params_version)>(*opened, "nvf_params_version");
        version == nullptr || version() != NVF_PARAMS_VERSION) {
        throw out_of_date("");
    }
    std::unique_ptr<DecoderLibrary> library;
    try {
        library = std::make_unique<DecoderLibrary>(std::move(*opened), backend);
    } catch (const platform::LibraryError& error) {  // it lacks a function the app calls
        throw out_of_date(std::string(" (") + error.what() + ")");
    }
    if (library->set_libraries != nullptr) {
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
        // all its decoders.)
        if (library->set_libraries(handles[0], handles[1], handles[2], handles[3]) != 0) {
            std::array<char, 512> said{};
            library->libraries_error(said.data(), static_cast<int>(said.size()));
            logger.info("The software decoder: " + buffer_text(said.data(), said.size()));
        }
    }
    return *loaded.decoders.emplace(std::string(backend), std::move(library)).first->second;
}

void keep_decoder_loaded(const DecoderLibrary& library) {
    LoadedDecoders& loaded = loaded_decoders();
    const std::lock_guard lock(loaded.mutex);
    bool kept = library.library.keep_loaded();
    // The software and Apple decoders' library calls the libraries it was
    // handed (it does not link to them): kept loaded too.
    if (library.set_libraries != nullptr) {
        for (const platform::DynamicLibrary& handed : loaded.software_libraries) {
            kept = handed.keep_loaded() && kept;
        }
    }
    loaded.kept.insert(&library);
    if (!kept) {
        logger.warning(platform::path_text(library.library.path().filename()) +
                       ": could not be kept loaded for the thread left in it");
    }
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
    std::shared_ptr<Closing> closing;
    std::thread closer;
    try {
        closing = std::make_shared<Closing>();
        closer = std::thread([&library, handle, closing] {
            library.close(handle);
            const std::lock_guard lock(closing->mutex);
            closing->closed = true;
            closing->closed_signal.notify_all();
        });
    } catch (const std::exception&) {
        library.close(handle);  // no thread to be had: here, however long it takes (destructors close decoders)
        return true;
    }
    std::unique_lock lock(closing->mutex);
    const bool closed = closing->closed_signal.wait_for(lock, close_timeout, [&] { return closing->closed; });
    lock.unlock();
    if (closed) {
        closer.join();
    } else {
        keep_decoder_loaded(library);  // the thread may go on, even as the program ends
        closer.detach();
        ++stuck_closes;
    }
    return closed;
}

}  // namespace frames_parts

int stuck_decoders() { return stuck_closes; }

}  // namespace vml
