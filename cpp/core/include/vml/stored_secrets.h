// The notification services' keys as settings.json keeps them: encrypted for this
// PC's user where the system can.
#pragma once

#include <optional>
#include <string>
#include <string_view>

namespace vml {

// A secret (a key, a webhook URL) as settings.json keeps it: encrypted for
// this PC's user where `encrypted` and the system can ("dpapi:" and
// base64), else as it is.
std::string stored_secret(std::string_view secret, bool encrypted);

// A stored secret's own text; nothing where it is encrypted and cannot be
// read back here (another user's, another PC's).
std::optional<std::string> secret_of(std::string_view stored);

// Whether a stored secret is encrypted.
bool secret_is_encrypted(std::string_view stored);

// Whether this system can encrypt secrets for its user (Windows).
bool secrets_can_be_encrypted();

}  // namespace vml
