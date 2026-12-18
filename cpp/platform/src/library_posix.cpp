// POSIX DynamicLibrary implementation via dlopen/dlsym.
#include "vml/platform/library.h"

#include <dlfcn.h>

#include <cstring>
#include <utility>

#include "vml/platform/system.h"

namespace vml::platform {

DynamicLibrary::DynamicLibrary(const std::filesystem::path& path) : path_(path), path_text_(path_text(path)) {
    handle_ = dlopen(std::filesystem::absolute(path).c_str(), RTLD_NOW | RTLD_LOCAL);
    if (handle_ == nullptr) {
        const char* why = dlerror();
        throw LibraryError(path_text_ + " could not be loaded: " + (why != nullptr ? why : "unknown error"));
    }
}

DynamicLibrary DynamicLibrary::system(const std::string& name) {
    DynamicLibrary library;
    library.path_ = path_from_text(name);
    library.path_text_ = name;
    // Pass bare library name so the system dynamic linker searches standard paths.
    library.handle_ = dlopen(name.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (library.handle_ == nullptr) {
        const char* why = dlerror();
        throw LibraryError(name + " could not be loaded: " + (why != nullptr ? why : "unknown error"));
    }
    return library;
}

DynamicLibrary::~DynamicLibrary() {
    if (handle_ != nullptr) {
        dlclose(handle_);
    }
}

DynamicLibrary::DynamicLibrary(DynamicLibrary&& other) noexcept
    : path_(std::move(other.path_)), path_text_(std::move(other.path_text_)),
      handle_(std::exchange(other.handle_, nullptr)) {}

DynamicLibrary& DynamicLibrary::operator=(DynamicLibrary&& other) noexcept {
    if (this != &other) {
        if (handle_ != nullptr) {
            dlclose(handle_);
        }
        path_ = std::move(other.path_);
        path_text_ = std::move(other.path_text_);
        handle_ = std::exchange(other.handle_, nullptr);
    }
    return *this;
}

DynamicLibrary::Function DynamicLibrary::find(const char* name) const {
    void* const address = dlsym(handle_, name);
    // POSIX guarantees void* from dlsym() converts to a function pointer;
    // memcpy avoids ISO C++ -Wpedantic warnings on object-to-function casts.
    Function function = nullptr;
    std::memcpy(&function, &address, sizeof function);
    return function;
}

bool DynamicLibrary::keep_loaded() const {
    // Re-open without loading and mark RTLD_NODELETE so future dlclose() calls
    // never unmap the library. Intentionally leaks the extra handle reference.
    const std::string name = path_.has_parent_path() ? std::filesystem::absolute(path_).string() : path_text_;
    return handle_ != nullptr && dlopen(name.c_str(), RTLD_NOW | RTLD_NOLOAD | RTLD_NODELETE) != nullptr;
}

}  // namespace vml::platform
