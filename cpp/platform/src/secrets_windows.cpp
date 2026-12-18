// Windows DPAPI implementation of protect_for_user() / reveal_for_user().
#include "vml/platform/secrets.h"

#include "text_windows.h"  // Must precede Windows headers.

#include <wincrypt.h>
#include <dpapi.h>  // Requires <wincrypt.h> first.

namespace vml::platform {

namespace {

// App-specific DPAPI entropy so other apps running as the same user cannot
// decrypt VideoMetricsLab secrets without knowing this salt.
constexpr std::string_view secret_entropy = "VideoMetricsLab secret";

DATA_BLOB blob_of(std::string_view bytes) {
    return DATA_BLOB{static_cast<DWORD>(bytes.size()), reinterpret_cast<BYTE*>(const_cast<char*>(bytes.data()))};
}

// Copies DPAPI output into a std::string, then securely zeroes and frees the OS buffer.
std::optional<std::string> taken_blob(BOOL done, DATA_BLOB& out) {
    if (!done) {
        return std::nullopt;
    }
    std::string bytes(reinterpret_cast<const char*>(out.pbData), out.cbData);
    SecureZeroMemory(out.pbData, out.cbData);
    LocalFree(out.pbData);
    return bytes;
}

}  // namespace

std::optional<std::string> protect_for_user(std::string_view secret) {
    DATA_BLOB in = blob_of(secret);
    DATA_BLOB entropy = blob_of(secret_entropy);
    DATA_BLOB out{};
    return taken_blob(CryptProtectData(&in, nullptr, &entropy, nullptr, nullptr, CRYPTPROTECT_UI_FORBIDDEN, &out), out);
}

std::optional<std::string> reveal_for_user(std::string_view protected_bytes) {
    DATA_BLOB in = blob_of(protected_bytes);
    DATA_BLOB entropy = blob_of(secret_entropy);
    DATA_BLOB out{};
    return taken_blob(CryptUnprotectData(&in, nullptr, &entropy, nullptr, nullptr, CRYPTPROTECT_UI_FORBIDDEN, &out),
                      out);
}

}  // namespace vml::platform
