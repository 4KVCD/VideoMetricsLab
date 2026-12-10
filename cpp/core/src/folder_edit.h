// A change of saved comparisons' folders. Private to vml_core.
#pragma once

#include <filesystem>
#include <string>
#include <vector>

#include "saved_identity.h"
#include "vml/saved_index.h"

namespace vml::cache_parts {

// Every write, move or deletion of a comparison's folder is made while one of
// these is held, so that the folder, the index (saved_index::Change: marked as
// this begins, told as it ends, however it ends) and the listing the lookups
// keep (recorded_changed) stay in step.
class FolderEdit {
public:
    explicit FolderEdit(std::filesystem::path folder);
    // Several folders of one base, told to the index at once: each alone opened it
    // and committed twice.
    explicit FolderEdit(std::vector<std::filesystem::path> folders);

    // Writes a file of the comparison in `folder`, one of these. Throws as
    // write_atomically does.
    void write_identity(const std::filesystem::path& folder, const SavedIdentity& identity);
    void write_context(const std::filesystem::path& folder, const std::string& text);
    // `folder` was moved, deleted or put there: the next lookup reads it again.
    void changed(const std::filesystem::path& folder);

private:
    saved_index::Change change_;
};

}  // namespace vml::cache_parts
