// Windows DynamicLibrary implementation via LoadLibraryExW.
#include "vml/platform/library.h"

#include "text_windows.h"  // Must precede Windows headers.

#include <utility>

#include "vml/platform/system.h"

namespace vml::platform {

namespace {

// Formats a Win32 error code into a readable message.
std::string message_for(DWORD code) {
    wchar_t* text = nullptr;
    const DWORD length = FormatMessageW(
        FORMAT_MESSAGE_ALLOCATE_BUFFER | FORMAT_MESSAGE_FROM_SYSTEM | FORMAT_MESSAGE_IGNORE_INSERTS, nullptr, code, 0,
        reinterpret_cast<wchar_t*>(&text), 0, nullptr);
    std::wstring said = length > 0 ? std::wstring(text, length) : std::wstring();
    LocalFree(text);
    while (!said.empty() && (said.back() == L'\n' || said.back() == L'\r' || said.back() == L' ' || said.back() == L'.')) {
        said.pop_back();
    }
    return narrow(said) + " (Windows error " + std::to_string(code) + ")";
}

}  // namespace

DynamicLibrary::DynamicLibrary(const std::filesystem::path& path) : path_(path), path_text_(path_text(path)) {
    // Resolve dependencies from the DLL's own directory and default system dirs,
    // excluding cwd and PATH to avoid picking up conflicting DLLs from other apps.
    const std::filesystem::path absolute = std::filesystem::absolute(path);
    handle_ = LoadLibraryExW(absolute.c_str(), nullptr,
                             LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS);
    if (handle_ == nullptr) {
        throw LibraryError(path_text_ + " could not be loaded: " + message_for(GetLastError()));
    }
}

DynamicLibrary DynamicLibrary::system(const std::string& name) {
    DynamicLibrary library;
    library.path_ = path_from_text(name);
    library.path_text_ = name;
    // Restrict search to System32 so system/driver DLLs cannot be hijacked from cwd or PATH.
    library.handle_ = LoadLibraryExW(widen(name).c_str(), nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
    if (library.handle_ == nullptr) {
        throw LibraryError(name + " could not be loaded: " + message_for(GetLastError()));
    }
    return library;
}

DynamicLibrary::~DynamicLibrary() {
    if (handle_ != nullptr) {
        FreeLibrary(static_cast<HMODULE>(handle_));
    }
}

DynamicLibrary::DynamicLibrary(DynamicLibrary&& other) noexcept
    : path_(std::move(other.path_)), path_text_(std::move(other.path_text_)),
      handle_(std::exchange(other.handle_, nullptr)) {}

DynamicLibrary& DynamicLibrary::operator=(DynamicLibrary&& other) noexcept {
    if (this != &other) {
        if (handle_ != nullptr) {
            FreeLibrary(static_cast<HMODULE>(handle_));
        }
        path_ = std::move(other.path_);
        path_text_ = std::move(other.path_text_);
        handle_ = std::exchange(other.handle_, nullptr);
    }
    return *this;
}

DynamicLibrary::Function DynamicLibrary::find(const char* name) const {
    return reinterpret_cast<Function>(GetProcAddress(static_cast<HMODULE>(handle_), name));
}

bool DynamicLibrary::keep_loaded() const {
    // Pin the module in memory so FreeLibrary() can never unload it.
    // On Windows, an HMODULE is the module's base address.
    HMODULE pinned = nullptr;
    return handle_ != nullptr &&
           GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_PIN | GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS,
                              static_cast<LPCWSTR>(handle_), &pinned) != 0;
}

}  // namespace vml::platform
