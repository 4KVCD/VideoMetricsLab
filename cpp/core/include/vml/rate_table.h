// One encoder's encodes, each with its rate and its scores: read from a CSV file, a
// results document or a run file, or made of a scored video. What BD-rates
// (bd_rate_report.h) are worked out from.
#pragma once

#include <map>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "vml/results.h"

namespace vml {

// One encoder's encodes: read from a CSV file with a row per encode, or
// gathered from scored videos.
struct RateTable {
    struct Encode {
        std::string sequence;
        double kbps = 0;
        std::map<std::string, std::optional<double>> scores;  // by metric key; none for an empty cell
        std::map<std::string, std::string> text;              // the other columns' cells, by column name
        std::string reference;  // the reference's path, for a scored video; a CSV file's rows have none
        // The test video's file name where its bitrate is the whole file's,
        // soundtrack included (VideoInfo::bit_rate_whole_file; a results
        // document's "bit_rate_of": "file"), which makes its BD-rate look
        // worse than it is: said as a warning. Empty otherwise.
        std::string whole_file_video{};
        bool operator==(const Encode&) const = default;
    };
    std::vector<std::string> metric_keys;  // its metric columns, in the registry's order
    std::vector<std::string> columns;      // every column's name, in lower case
    std::vector<Encode> encodes;
};

// The table in `text`, a CSV file's contents (RFC 4180, a UTF-8 BOM
// skipped): a header row of column names, in any case, with sequence and
// kbps among them, then a row per encode. Throws std::runtime_error saying
// what is wrong, `name` naming the file.
RateTable read_rate_table(std::string_view text, const std::string& name);

// The table in a file of either form, by its text: JSON (its first
// character, after a UTF-8 BOM and white space, a brace) or else CSV
// (read_rate_table). A JSON file is
// - a results document, as Export results and the command line's --json
//   write it, or the command line's --batch {"batch": [...]}: an encode for
//   each video with a bitrate of the whole file, the sequence its
//   reference's file name without its extension, each metric's score;
// - or a run file (.metrics.json): the encode of its one video, as
//   rate_encode makes it.
// A video of a range, failed or cancelled, or with no bitrate is left out.
// Throws std::runtime_error, `name` naming the file, when none is left (a
// run file's: its video's reason, rate_refusal_reason).
// `stat` picks a JSON file's score: "score" (the one the app shows), or
// another of its metric summary's statistics ("worst_1_percent",
// metric_summary's names), null where a metric has none of it; a CSV file
// has only its scores, and `stat` other than "score" throws for one.
RateTable read_rate_file(std::string_view text, const std::string& name, const std::string& stat = "score");

// `table` as a CSV file read_rate_table reads back as it is: its columns in
// their order, numbers in full, an empty cell for a score not had. CR LF
// line ends, as the app's other CSV files, but no byte order mark: it is
// for programs (compare --scores-csv, read by bdrate and scripts).
std::string rate_table_csv(const RateTable& table);

// A scored comparison as an encode of its test video: the sequence is the
// reference's file name without its extension, the rate the test video's
// bitrate (VideoInfo::bit_rate, in kb/s; for scores of a part of it, that
// part's: ComparisonResult::scored_bit_rate), and each metric's score the one the
// app shows (a frame metric's aggregate, CVVDP's score). None where the
// test video's bitrate is not known.
std::optional<RateTable::Encode> rate_encode(const ComparisonResult& result);

// The warning for a video whose bitrate is the whole file's, soundtrack
// included, as both programs write it (the window shows it translated).
std::string whole_file_rate_warning(const std::string& video);
// whole_file_rate_warning for each encode of `table` whose bitrate is the
// whole file's (Encode::whole_file_video).
std::vector<std::string> whole_file_rate_warnings(const RateTable& table);

}  // namespace vml
