// A folder of the test's own, and an environment variable set for one test.
#pragma once

#include <filesystem>
#include <optional>
#include <string>

namespace vml::test {

// A temporary folder, deleted with everything in it when it goes.
class Folder {
public:
    Folder();
    ~Folder();
    Folder(const Folder&) = delete;
    Folder& operator=(const Folder&) = delete;
    std::filesystem::path operator/(const std::string& name) const { return path_ / name; }
    // For a name not in the system's code page (platform::path_from_text's),
    // which operator/ would turn into question marks.
    const std::filesystem::path& path() const { return path_; }

private:
    std::filesystem::path path_;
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

}  // namespace vml::test
