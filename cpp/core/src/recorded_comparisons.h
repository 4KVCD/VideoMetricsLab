// The saved comparisons as their identity.json and context.json record them,
// each base's kept for the process, for the lookups of files renamed, moved or
// remuxed (metric_cache_lookup.cpp). Private to vml_core.
#pragma once

#include <nlohmann/json.hpp>

#include <cstdint>
#include <filesystem>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <vector>

#include "vml/cancel.h"

namespace vml::cache_parts {

struct CoverCheck;

// A saved comparison as its identity.json and context.json recorded it.
struct RecordedComparison {
    std::filesystem::path folder;
    nlohmann::json recipe;
    std::string source_path, source_sampled, source_video, source_stream;
    // Whether its reference's stream was recorded, in this form: empty for a
    // reference with none to read (raw pictures).
    bool source_stream_recorded = false;
    // Files confirmed since by their streams to be its reference and its test
    // video at other paths or times (identity.json's "confirmed"): found by
    // their paths as the recorded ones are.
    std::vector<std::string> source_confirmed, distorted_confirmed;
    std::string distorted_path, distorted_sampled;
    std::string distorted_rate, distorted_head, distorted_stream;
    // Whether its test video's stream was recorded, in this form: empty for
    // one with none to read (raw pictures).
    bool distorted_stream_recorded = false;
    // One saved before identity.json was recorded (before 2026-11-18): only
    // its recipe and the paths its context.json saved, the other texts
    // empty (folder_named_by_saved_paths).
    bool named_by_paths = false;
    std::string saved_source, saved_distorted;
    // Its folder's time when it was read (as_read).
    std::filesystem::file_time_type folder_time{};
    // Set where a stream it recorded may be a cover's: its streams and its
    // confirmed files are used only as checked_for_covers gives them.
    std::shared_ptr<CoverCheck> cover_check;
};

// The check of a comparison for a cover's streams (checked_for_covers), made
// once for all that hold the comparison: `checked`, none until then.
struct CoverCheck {
    std::mutex mutex;
    std::shared_ptr<const RecordedComparison> checked;
};

// A comparison folder as last read: its time as its folder's listing gave
// it, and what its identity.json and context.json recorded (nothing where
// either was missing or unreadable).
struct ReadComparison {
    std::filesystem::file_time_type folder_time;
    std::shared_ptr<const RecordedComparison> recorded;
};

// The saved comparisons recorded under a base (recorded_comparisons).
using RecordedList = std::vector<std::shared_ptr<const RecordedComparison>>;

// A base's comparison folders as last listed and read, kept for the process
// (recorded_comparisons).
struct Listing {
    // Whether its folder was listed, and the folder's time then (none where
    // there was no folder).
    bool listed = false;
    std::optional<std::filesystem::file_time_type> folder_time;
    // By folder, and those with a record.
    std::map<std::filesystem::path, ReadComparison> folders;
    std::shared_ptr<const RecordedList> list = std::make_shared<const RecordedList>();
    // The folders this process changed since (recorded_changed), each by the
    // number of its latest change; and the number of the latest change to
    // the whole folder (recorded_forgotten), 0 for none since it was listed.
    std::map<std::filesystem::path, std::uint64_t> changed;
    std::uint64_t forgotten = 0;
};

// A comparison without the streams that may be a cover's, read once for all that
// hold it; nothing where its files can no longer be read.
std::shared_ptr<const RecordedComparison> checked_for_covers(const std::shared_ptr<const RecordedComparison>& recorded);

// Every comparison under `base` that a lookup may find. Stopped by `cancel`, what
// it has read.
std::shared_ptr<const RecordedList> recorded_comparisons(const std::filesystem::path& base,
                                                         const CancelToken& cancel = CancelToken());

// Whether a comparison of that list is still as it was read; else it is read
// again at the next lookup.
bool as_read(const RecordedComparison& recorded);

// This process wrote a comparison's identity.json or context.json, made it or
// deleted it: read again (or dropped) at the next lookup. Or deleted what is
// under `base`: listed again.
void recorded_changed(const std::filesystem::path& folder);
void recorded_forgotten(const std::filesystem::path& base);

}  // namespace vml::cache_parts
