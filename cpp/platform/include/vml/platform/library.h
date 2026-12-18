// Runtime dynamic library loading and symbol lookup (used for bundled engines
// such as libvmaf-fast, vmaf_vulkan, Vship, and native GPU decoders).
#pragma once

#include <filesystem>
#include <stdexcept>
#include <string>

namespace vml::platform {

// Thrown when a dynamic library cannot be loaded or a required symbol is missing.
class LibraryError : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

class DynamicLibrary {
public:
    // Generic untyped function pointer returned by find().
    using Function = void (*)();

    // Loads the shared library at `path`. On Windows, searches the library's own
    // directory followed by default system directories; on POSIX, uses dlopen().
    // Throws LibraryError on failure.
    explicit DynamicLibrary(const std::filesystem::path& path);

    // Loads a system-installed library by filename (System32 only on Windows;
    // standard loader search path on POSIX), e.g. nvcuda.dll or libcuda.so.1.
    // Throws LibraryError on failure.
    static DynamicLibrary system(const std::string& name);

    ~DynamicLibrary();
    DynamicLibrary(DynamicLibrary&& other) noexcept;
    DynamicLibrary& operator=(DynamicLibrary&& other) noexcept;
    DynamicLibrary(const DynamicLibrary&) = delete;
    DynamicLibrary& operator=(const DynamicLibrary&) = delete;

    // Looks up exported symbol `name`, returning nullptr if not found.
    Function find(const char* name) const;

    // Looks up exported symbol `name` and casts it to function pointer type `F`.
    // Throws LibraryError if the symbol is missing.
    template <typename F>
    F function(const char* name) const {
        const Function found = find(name);
        if (found == nullptr) {
            throw LibraryError(path_text_ + " has no function " + name);
        }
        return reinterpret_cast<F>(found);
    }

    // Pins the library in memory for the lifetime of the process so unloading
    // this object cannot unmap code still executing on a detached thread.
    // Returns true if pinning succeeded.
    bool keep_loaded() const;

    const std::filesystem::path& path() const { return path_; }

    // Underlying OS handle (HMODULE on Windows, dlopen handle on POSIX).
    void* native_handle() const { return handle_; }

private:
    DynamicLibrary() = default;

    std::filesystem::path path_;
    std::string path_text_;  // Cached UTF-8 path for error messages.
    void* handle_ = nullptr;
};

}  // namespace vml::platform
