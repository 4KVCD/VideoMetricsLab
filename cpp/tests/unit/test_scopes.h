// What a test changes for itself and puts back however it ends, a failed
// ASSERT too: a folder, an environment variable, the decoders' trust.
#pragma once

#include <filesystem>
#include <optional>
#include <string>
#include <string_view>
#include <stdexcept>

#include "vml/temp_files.h"

namespace vml::test {

// Write binary test data in an existing directory. Fail setup even on a late close error.
void write_fixture(const std::filesystem::path& file, std::string_view bytes);
// Read back deliberately damaged data before testing rejection. A missing file could look like a correct refusal.
void write_verified_fixture(const std::filesystem::path& file, std::string_view bytes);

// A temporary folder, deleted with everything in it when it goes.
class Folder {
public:
    std::filesystem::path operator/(const std::string& name) const { return path() / name; }
    // For a name not in the system's code page (platform::path_from_text's),
    // which operator/ would turn into question marks.
    const std::filesystem::path& path() const { return owned_.path(); }
    // A file of that name holding `bytes`, the folders above it made. Its path.
    std::filesystem::path write(const std::string& name, std::string_view bytes = {}) const;

private:
    TempFolder owned_ = TempFolder::make<std::runtime_error>("vml_test_", "Cannot create the test folder");
};

// An environment variable set for as long as this lives, then put back.
class ScopedVariable {
public:
    ScopedVariable(std::string name, const std::string& value);
    ~ScopedVariable();
    ScopedVariable(const ScopedVariable&) = delete;
    ScopedVariable& operator=(const ScopedVariable&) = delete;

private:
    std::string name_;
    std::optional<std::string> previous_;  // nothing: it was not set
};

// A file nobody may read (as one held by a virus scan is), but which may be replaced, until this goes.
class ReadingDenied {
public:
    explicit ReadingDenied(std::filesystem::path file);
    ~ReadingDenied();
    ReadingDenied(const ReadingDenied&) = delete;
    ReadingDenied& operator=(const ReadingDenied&) = delete;
    // False where it can be read all the same: run as root.
    bool denied() const;

private:
    std::filesystem::path file_;
};

// GPU decoding, vvdec-vulkan and range seeks trusted as this starts and again
// as it ends: what a run found wrong of them is the whole program's.
class DecodingTrusted {
public:
    DecodingTrusted();
    ~DecodingTrusted();
    DecodingTrusted(const DecodingTrusted&) = delete;
    DecodingTrusted& operator=(const DecodingTrusted&) = delete;
};

}  // namespace vml::test
