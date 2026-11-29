#include "vml/zip_archive.h"

#include <miniz.h>

#include <stdexcept>
#include <string_view>

#include "vml/temp_files.h"

namespace vml {

void write_zip(const std::filesystem::path& destination, const std::vector<std::pair<std::string, std::string>>& files) {
    mz_zip_archive zip{};
    if (!mz_zip_writer_init_heap(&zip, 0, 0)) {
        throw std::runtime_error("the zip file could not be made");
    }
    std::string failure;
    for (const auto& [name, bytes] : files) {
        if (!mz_zip_writer_add_mem(&zip, name.c_str(), bytes.data(), bytes.size(), MZ_DEFAULT_LEVEL)) {
            failure = name + " could not be added to the zip file";
            break;
        }
    }
    void* archive = nullptr;
    std::size_t size = 0;
    if (failure.empty() && !mz_zip_writer_finalize_heap_archive(&zip, &archive, &size)) {
        failure = "the zip file could not be made";
    }
    if (failure.empty()) {
        try {
            write_file_whole(destination, std::string_view(static_cast<const char*>(archive), size));
        } catch (const std::runtime_error& error) {
            failure = error.what();
        }
    }
    mz_zip_writer_end(&zip);
    mz_free(archive);
    if (!failure.empty()) {
        throw std::runtime_error(failure);
    }
}

}  // namespace vml
