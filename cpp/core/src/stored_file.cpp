#include "vml/stored_file.h"

#include <cstddef>
#include <fstream>
#include <ios>
#include <optional>
#include <system_error>
#include <thread>
#include <utility>

#include "vml/python_json.h"

namespace vml {

namespace {

// The rest of an open file; nothing if it ends before its size says.
std::optional<std::string> whole_text(std::ifstream& stream) {
    stream.seekg(0, std::ios::end);
    const std::streamoff size = stream.tellg();
    if (size < 0) {
        return std::nullopt;
    }
    stream.seekg(0);
    std::string text(static_cast<std::size_t>(size), '\0');
    stream.read(text.data(), size);
    return stream.gcount() == size ? std::optional(std::move(text)) : std::nullopt;
}

StoredText read_once(const std::filesystem::path& path) {
    using std::filesystem::file_type;
    std::ifstream stream(path, std::ios::binary);
    std::error_code ignored;  // told by the type: not_found, or none where it cannot be asked
    const file_type type = std::filesystem::status(path, ignored).type();
    if (type == file_type::not_found) {
        return {StoredState::missing, {}};
    }
    // Linux and macOS open a folder too, with a size that means nothing.
    if (stream && (type == file_type::regular || type == file_type::none)) {
        if (std::optional<std::string> text = whole_text(stream)) {
            return {StoredState::read, std::move(*text)};
        }
    }
    return {StoredState::unreadable, {}};
}

}  // namespace

StoredText read_stored_text(const std::filesystem::path& path, std::chrono::milliseconds patience) {
    constexpr std::chrono::milliseconds step(100);
    StoredText file = read_once(path);
    for (std::chrono::milliseconds waited(0); file.state == StoredState::unreadable && waited < patience;
         waited += step) {
        std::this_thread::sleep_for(step);
        file = read_once(path);
    }
    return file;
}

StoredJson read_stored_json(const std::filesystem::path& path) {
    StoredText file = read_stored_text(path);
    if (file.state != StoredState::read) {
        return {file.state, {}};
    }
    // A raw NUL ends the JSON lexer early and can conceal trailing damage.
    if (file.text.find('\0') != std::string::npos) {
        return {StoredState::damaged, {}};
    }
    nlohmann::json content = nlohmann::json::parse(python_json_readable(std::move(file.text)), nullptr, false);
    if (content.is_discarded()) {
        return {StoredState::damaged, {}};
    }
    return {StoredState::read, std::move(content)};
}

}  // namespace vml
