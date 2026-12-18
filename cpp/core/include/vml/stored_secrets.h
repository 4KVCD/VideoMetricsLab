// Encryption/decryption of notification service credentials in settings.json
// using OS per-user encryption where available (Windows DPAPI).
#pragma once

#include <optional>
#include <string>
#include <string_view>

namespace vml {

// Encodes `secret` for settings.json: "dpapi:<base64>" when `encrypted` is
// true and supported on this OS, otherwise plaintext.
std::string stored_secret(std::string_view secret, bool encrypted);

// Decodes a stored secret; returns nullopt if encrypted and unreadable on this machine/user.
std::optional<std::string> secret_of(std::string_view stored);

// True if `stored` uses the encrypted prefix.
bool secret_is_encrypted(std::string_view stored);

// True on platforms supporting per-user secret encryption (Windows).
bool secrets_can_be_encrypted();

}  // namespace vml
