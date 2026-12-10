// The index of the saved results (metric_cache.h): one SQLite database
// beside the comparisons' folders, <base>/saved_results.sqlite, that knows
// each comparison (its label, files, when it was saved, its size) and each
// of its score files, so that what lists them (the Saved Results tab,
// Settings, `vml-cli saved`) reads one file rather than every folder. With
// 20,000 comparisons, the folders took 1.7 s to list on a RAM drive and
// about 4.5 s on an SSD at each visit; the index, a few tens of ms. The
// lookups for files renamed, moved or remuxed (recipe_directory) take what
// each folder's identity.json and context.json recorded from it too
// (records), rather than reading both files of every folder once a session.
//
// The folders stay what the scores are: the index is made from them, and
// can be made again from them at any time (rebuild). Each listing checks it
// against the folder of comparisons in one read of that folder's names: a
// comparison saved or deleted by another program (an older version, a
// folder copied or deleted by hand) is read or dropped then. What this app
// and vml-cli change, they write to the index at once (changed), and a
// change cut short by a crash is read again at the next listing
// (changing). A change another program makes inside a comparison's folder
// is not seen until the index is made again (rebuild: Settings > Saved
// Results).
//
// Several processes may use it at once (the window and vml-cli, on this PC
// or over the network): each waits for the other's writes. It keeps a
// rollback journal wherever it is used from: SQLite's write-ahead log
// cannot be shared over a network.
#pragma once

#include <chrono>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "vml/cancel.h"

namespace vml {

// A comparison as the index has it.
struct IndexedComparison {
    std::string name;      // its folder's name, under <base>/v2
    bool readable = true;  // a context.json this app reads (else listed by Settings only)
    std::string label;
    std::string source;     // the reference's path, as context.json says it
    std::string distorted;  // the test video's
    // What its identity.json recorded of the reference: the file's identity
    // (file_identity) and sampled hash; empty where it has none.
    std::string source_identity;
    std::string source_sampled;
    std::chrono::system_clock::time_point saved;  // its newest file's time
    std::uintmax_t bytes = 0;                     // its files'
    struct Score {
        std::string file;  // its file's name in the folder
        std::string key;
        std::chrono::system_clock::time_point saved;
        std::uintmax_t bytes = 0;
    };
    std::vector<Score> scores;  // its .npz files, in no order
};

// What a comparison's context.json and identity.json recorded of its recipe
// and files, as the index keeps them: for the lookups that find a
// comparison saved for the same files under other paths (renamed, moved,
// copied or remuxed: metric_cache.h's recipe_directory). Each is the JSON
// text; empty where the folder had no such file (or not a JSON object).
struct IndexedRecord {
    std::string name;      // its folder's name, under <base>/v2
    std::string recipe;    // context.json's "recipe"
    std::string identity;  // identity.json, whole
    // context.json's paths of the files, as the app reads them
    // (saved_comparison); empty where it cannot read the comparison.
    std::string source, distorted;
};

namespace saved_index {

// The index's file for the saved results in `base`.
std::filesystem::path file(const std::filesystem::path& base);

// Every comparison saved under `base` (a folder of v2 with a context.json),
// newest first, from the index after it is checked against the folders (the
// first time, every folder is read into it: as long as a listing took
// before). Nothing where the index cannot be used (the database cannot be
// opened or written: a read-only folder, a newer version's database):
// callers then read the folders themselves. `stopped`, asked between
// folders read, ends a first reading early (what was read is kept: the
// next listing goes on from there) and returns nothing.
std::optional<std::vector<IndexedComparison>> comparisons(const std::filesystem::path& base,
                                                          const std::function<bool()>& stopped = {});

// About to change the comparison in `folder` (<base>/v2/<name>): until
// changed(), every listing reads it again (should the process end first, a
// crash, for a day). A listing that took the folder's stamp before this
// does not write what it read (the stamp has moved); one that took it
// after writes what it reads, and the folder stays marked until changed().
// Every change of a folder is begun with changing() and ended with
// changed().
void changing(const std::filesystem::path& folder);
// The same for several folders of one base, in one transaction.
void changing(const std::vector<std::filesystem::path>& folders);

// The comparison in `folder` changed (saved, scores added or deleted, its
// files recorded) or is gone: read again into the index now, under its
// write lock, so that of two changes the last told writes the newest.
void changed(const std::filesystem::path& folder);
// The same for several folders of one base, in one transaction (a Delete of
// many: one each was 25 ms a comparison on a VM runner's disk, most of it
// opening and committing).
void changed(const std::vector<std::filesystem::path>& folders);

// changing() when made, changed() when it goes out of scope, also when an
// exception (a full disk, a locked file) cuts the change short: the folders
// are then read as they are on disk. A change begun and never told would
// leave them marked for good, read from their files at every listing.
class Change {
public:
    explicit Change(std::filesystem::path folder) : Change(std::vector<std::filesystem::path>{std::move(folder)}) {}
    explicit Change(std::vector<std::filesystem::path> folders) : folders_(std::move(folders)) { changing(folders_); }
    ~Change() {
        try {
            changed(folders_);  // it handles the index's own failures (stale marker)
        } catch (...) {         // out of memory: never out of a destructor
        }
    }
    Change(const Change&) = delete;
    Change& operator=(const Change&) = delete;

private:
    std::vector<std::filesystem::path> folders_;
};

// The records of the comparisons `names` under `base` (those the index has:
// in no order), from the index as it is: it is only read, and waits at most
// 2 s for another process's lock. Left out: a folder with a change begun
// and not yet told to the index (a save going on or cut short, a file it
// could not read), whose row may be older than the folder. Nothing where
// there is no index yet (a lookup does not make one: the first listing
// does), it cannot be used, or a change it could not take is not yet read
// in (its marker). Callers read the folders' files themselves for what is
// not there. Stopped by `cancel`, it gives what it has read.
std::optional<std::vector<IndexedRecord>> records(const std::filesystem::path& base,
                                                  const std::vector<std::string>& names, const CancelToken& cancel);

// Reads every folder under `base` into the index again, as a first listing
// does: Settings' Rebuild. How many comparisons it holds then, or nothing
// where the index cannot be used (or `stopped` said so).
std::optional<int> rebuild(const std::filesystem::path& base, const std::function<bool()>& stopped = {});

}  // namespace saved_index

}  // namespace vml
