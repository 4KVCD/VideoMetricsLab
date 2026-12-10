#include "folder_edit.h"

#include <filesystem>
#include <string>
#include <utility>
#include <vector>

#include "recorded_comparisons.h"
#include "saved_context.h"

namespace vml::cache_parts {

FolderEdit::FolderEdit(std::filesystem::path folder) : change_(std::move(folder)) {}

FolderEdit::FolderEdit(std::vector<std::filesystem::path> folders) : change_(std::move(folders)) {}

void FolderEdit::write_identity(const std::filesystem::path& folder, const SavedIdentity& identity) {
    write_atomically(folder / "identity.json", identity.file_text());
    changed(folder);
}

void FolderEdit::write_context(const std::filesystem::path& folder, const std::string& text) {
    write_atomically(folder / "context.json", text);
    changed(folder);
}

void FolderEdit::changed(const std::filesystem::path& folder) { recorded_changed(folder); }

}  // namespace vml::cache_parts
