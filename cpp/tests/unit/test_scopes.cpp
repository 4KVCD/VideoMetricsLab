#include "test_scopes.h"

#include <cstdlib>
#include <fstream>
#include <random>
#include <system_error>
#include <utility>

#include "vml/gpu_frames.h"
#include "vml/platform/system.h"

namespace vml::test {

namespace {

void set_variable(const std::string& name, const std::string& value) {
#ifdef _WIN32
    _putenv_s(name.c_str(), value.c_str());  // an empty value removes it
#else
    setenv(name.c_str(), value.c_str(), 1);
#endif
}

}  // namespace

Folder::Folder()
    : path_(std::filesystem::temp_directory_path() / ("vml_test_" + std::to_string(std::random_device()()))) {
    std::filesystem::create_directories(path_);
}

Folder::~Folder() {
    std::error_code ignored;
    std::filesystem::remove_all(path_, ignored);
}

std::filesystem::path Folder::write(const std::string& name, std::string_view bytes) const {
    const std::filesystem::path file = path_ / name;
    std::filesystem::create_directories(file.parent_path());
    std::ofstream(file, std::ios::binary) << bytes;
    return file;
}

ScopedVariable::ScopedVariable(std::string name, const std::string& value)
    : name_(std::move(name)), previous_(platform::environment_variable(name_)) {
    set_variable(name_, value);
}

ScopedVariable::~ScopedVariable() {
    // One that was not set goes again: set to nothing, it would still be set
    // outside Windows.
#ifdef _WIN32
    set_variable(name_, previous_.value_or(""));
#else
    if (previous_) {
        set_variable(name_, *previous_);
    } else {
        unsetenv(name_.c_str());
    }
#endif
}

DecodingTrusted::DecodingTrusted() { trust_gpu_decoding(); }
DecodingTrusted::~DecodingTrusted() { trust_gpu_decoding(); }

}  // namespace vml::test
