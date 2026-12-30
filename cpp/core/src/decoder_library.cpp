// Decoder DLL loader and lifecycle management (gpu_frames_parts.h): loads each
// backend once per process, hands bundled FFmpeg/dav1d/splot DLLs to the
// software/Apple backend, and closes decoder handles with a timeout.

#include "grain_decoding.h"
#include "vml/decoder_files.h"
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

// Count of decoder handles whose close() timed out and was abandoned.
std::atomic<int> stuck_closes{0};

}  // namespace

namespace frames_parts {

// Extracts a NUL-terminated string from a fixed-size C buffer, sanitizing invalid UTF-8.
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

// Folder containing the bundled FFmpeg/dav1d/splot DLLs for software decoding.
std::filesystem::path software_folder() { return resource_folder() / "tools" / "ffmpeg"; }

namespace {

// Process-wide registry of loaded decoder libraries. Libraries with detached
// stuck-close threads are intentionally leaked at exit so their function
// pointers remain valid until the OS tears down the process.
struct LoadedDecoders {
    LoadedDecoders() = default;
    LoadedDecoders(const LoadedDecoders&) = delete;
    LoadedDecoders& operator=(const LoadedDecoders&) = delete;
    ~LoadedDecoders() {
        for (auto& entry : decoders) {
            if (kept.contains(entry.second.get())) {
                (void)entry.second.release();
            }
        }
    }

    std::mutex mutex;
    std::map<std::string, std::unique_ptr<DecoderLibrary>, std::less<>> decoders;
    // Bundled FFmpeg/dav1d/splot DLLs handed to the software and Apple decoders
    // (loaded once and kept alive alongside them).
    std::vector<platform::DynamicLibrary> software_libraries;
    std::optional<std::array<void*, 4>> software_handles;
    std::set<const DecoderLibrary*> kept;  // pinned by keep_decoder_loaded()
};

LoadedDecoders& loaded_decoders() {
    static LoadedDecoders loaded;
    return loaded;
}

}  // namespace

// Opens a decoder instance via `library`, selecting the non-4:2:0 or
// chroma-preserving entry point when `format` is present. Sets `said` on failure.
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

// Loads a decoder library once and keeps it for the life of the process.
// Throws GpuDecodeUnavailableError if missing, incompatible, or unloadable.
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
    // Verify ABI version so an outdated DLL can't misread the Params struct layout.
    if (const auto version = optional_function<decltype(&::nvf_params_version)>(*opened, "nvf_params_version");
        version == nullptr || version() != NVF_PARAMS_VERSION) {
        throw out_of_date("");
    }
    std::unique_ptr<DecoderLibrary> library;
    try {
        library = std::make_unique<DecoderLibrary>(std::move(*opened), backend);
    } catch (const platform::LibraryError& error) {  // missing required symbol
        throw out_of_date(std::string(" (") + error.what() + ")");
    }
    if (library->set_libraries != nullptr) {
        if (!software_handles) {
            software_libraries.reserve(4);  // keep addresses stable; decoder retains handles
            std::array<void*, 4> handles{};
            const std::array<std::filesystem::path, 4> paths{software_folder() / decoder_files::util,
                                                             software_folder() / decoder_files::codec,
                                                             dav1d_library_path(), splot_library_path()};
            for (std::size_t i = 0; i < paths.size(); ++i) {
                if (std::filesystem::is_regular_file(paths[i], ignored)) {
                    try {
                        software_libraries.emplace_back(paths[i]);
                        handles[i] = software_libraries.back().native_handle();
                    } catch (const platform::LibraryError& error) {
                        // Missing/unusable helper DLLs are handled per-codec in nvf_supports().
                        logger.info("The software decoder cannot use " + platform::path_text(paths[i].filename()) +
                                    ": " + error.what());
                    }
                }
            }
            software_handles = handles;
        }
        const std::array<void*, 4>& handles = *software_handles;
        // Bind helper handles once for all instances in this library.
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
    // Pin dynamically-handed helper DLLs too since the decoder doesn't link them directly.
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

// Closes a decoder handle on a helper thread with a timeout so a wedged driver
// close() cannot hang the run (detaches and pins the DLL on timeout). Returns
// true if closed cleanly.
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
        library.close(handle);  // thread spawn failed; close synchronously so destructors don't leak
        return true;
    }
    std::unique_lock lock(closing->mutex);
    const bool closed = closing->closed_signal.wait_for(lock, close_timeout, [&] { return closing->closed; });
    lock.unlock();
    if (closed) {
        closer.join();
    } else {
        keep_decoder_loaded(library);  // keep DLL mapped for the detached thread until process exit
        closer.detach();
        ++stuck_closes;
    }
    return closed;
}

}  // namespace frames_parts

int stuck_decoders() { return stuck_closes; }

}  // namespace vml
