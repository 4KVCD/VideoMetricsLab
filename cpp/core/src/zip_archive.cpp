#include "vml/zip_archive.h"

#include <miniz.h>

#include <memory>
#include <stdexcept>
#include <string_view>

#include "vml/temp_files.h"

namespace vml {

namespace {

struct MzFree {
    void operator()(void* ptr) const noexcept { mz_free(ptr); }
};
using MzBuffer = std::unique_ptr<void, MzFree>;

struct ZipWriter {
    mz_zip_archive archive{};
    bool open = false;
    ~ZipWriter() {
        if (open) mz_zip_writer_end(&archive);
    }
};

}  // namespace

void write_zip(const std::filesystem::path& destination, const std::vector<std::pair<std::string, std::string>>& files) {
    ZipWriter zip;
    if (!mz_zip_writer_init_heap(&zip.archive, 0, 0)) {
        throw std::runtime_error("the zip file could not be made");
    }
    zip.open = true;
    for (const auto& [name, bytes] : files) {
        if (!mz_zip_writer_add_mem(&zip.archive, name.c_str(), bytes.data(), bytes.size(), MZ_DEFAULT_LEVEL)) {
            throw std::runtime_error(name + " could not be added to the zip file");
        }
    }
    void* raw_archive = nullptr;
    std::size_t size = 0;
    if (!mz_zip_writer_finalize_heap_archive(&zip.archive, &raw_archive, &size)) {
        throw std::runtime_error("the zip file could not be made");
    }
    const MzBuffer archive(raw_archive);
    write_file_whole(destination, std::string_view(static_cast<const char*>(archive.get()), size));
}

}  // namespace vml
