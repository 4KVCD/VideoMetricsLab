#include "test_zip.h"

#include <miniz.h>

#include <cstddef>
#include <stdexcept>

namespace vml::test {

std::map<std::string, ZipEntry> read_zip(std::string_view bytes) {
    struct Reader {
        mz_zip_archive zip{};
        ~Reader() { mz_zip_reader_end(&zip); }
    } reader;
    auto* zip = &reader.zip;
    if (!mz_zip_reader_init_mem(zip, bytes.data(), bytes.size(), 0)) {
        throw std::runtime_error("Cannot read exported ZIP");
    }

    std::map<std::string, ZipEntry> entries;
    for (mz_uint i = 0; i < mz_zip_reader_get_num_files(zip); ++i) {
        mz_zip_archive_file_stat stat{};
        if (!mz_zip_reader_file_stat(zip, i, &stat)) {
            throw std::runtime_error("Cannot read ZIP entry " + std::to_string(i));
        }
        const std::string name = stat.m_filename;
        const auto [entry, inserted] = entries.try_emplace(name);
        if (!inserted) throw std::runtime_error("Duplicate ZIP entry " + name);
        auto& file = entry->second;
        file.deflated = stat.m_method == MZ_DEFLATED;
        file.bytes.resize(static_cast<std::size_t>(stat.m_uncomp_size));
        if (!mz_zip_reader_extract_to_mem(zip, i, file.bytes.data(), file.bytes.size(), 0)) {
            throw std::runtime_error("Cannot extract ZIP entry " + name);
        }
    }
    return entries;
}

}  // namespace vml::test
