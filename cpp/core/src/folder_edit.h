// Scoped mutation guard for saved comparison folders. Private to vml_core.
#pragma once

#include <filesystem>
#include <string>
#include <vector>

#include "saved_identity.h"
#include "vml/saved_index.h"

namespace vml::cache_parts {

// RAII guard wrapping writes/moves/deletes of saved comparison folders so the
// on-disk files, SQLite saved_index::Change, and in-memory directory cache stay in sync.
class FolderEdit {
public:
    explicit FolderEdit(std::filesystem::path folder);
    // Batch constructor for multiple folders under one root (avoids per-folder index commits).
    explicit FolderEdit(std::vector<std::filesystem::path> folders);

    // Atomically writes identity.json or context.json and invalidates the folder cache.
    void write_identity(const std::filesystem::path& folder, const SavedIdentity& identity);
    void write_context(const std::filesystem::path& folder, const std::string& text);
    // Marks `folder` dirty after a move, delete, or creation.
    void changed(const std::filesystem::path& folder);

private:
    saved_index::Change change_;
};

}  // namespace vml::cache_parts
