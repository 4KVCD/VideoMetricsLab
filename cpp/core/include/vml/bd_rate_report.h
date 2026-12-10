// BD-rates of a test encoder's encodes against an anchor's (vml/bd_rate.h),
// for each sequence the two have and each metric; their mean and median over
// the sequences (and over each group of them). The command line's bdrate and
// the window's BD-rate tab.
#pragma once

#include <nlohmann/json.hpp>

#include <cstddef>
#include <map>
#include <optional>
#include <string>
#include <vector>

#include "vml/rate_table.h"
#include "vml/scored_part.h"

namespace vml {

// The text columns a group can be taken from: the table's columns other than
// sequence, kbps and the metrics', in its order.
std::vector<std::string> group_columns(const RateTable& table);

// A row of results: each metric's BD-rate in % (none where there is none).
struct BdRateRow {
    std::map<std::string, std::optional<double>> percent;
};

struct BdRateSequence {
    std::string name;
    std::string group;  // its group column's cell in the anchor's encodes
    std::size_t anchor_encodes = 0;
    std::size_t test_encodes = 0;
    BdRateRow row;
    std::map<std::string, std::string> why;  // each metric with no BD-rate: why
};

// The mean and median of some sequences: all of them, or a group's.
struct BdRateSummary {
    std::string group;  // empty for all the sequences
    std::size_t sequences = 0;
    BdRateRow mean;
    BdRateRow median;
};

struct BdRateReport {
    std::vector<std::string> metrics;  // the columns, in the registry's order
    std::optional<std::string> group_by;
    std::vector<BdRateSequence> sequences;  // in name order
    BdRateSummary all;
    std::vector<BdRateSummary> groups;  // in name order
    std::vector<std::string> warnings;
};

// What a report shows.
struct BdRateOptions {
    // The metrics (keys, in the registry's order); none: every metric either
    // table has a column for.
    std::optional<std::vector<std::string>> metrics;
    // A text column of the anchor's (group_columns) to group the sequences by.
    std::optional<std::string> group_by;
    // Whether a metric neither table has scores of is warned of, for each
    // side. The BD-rate tab asks for every metric and shows those as n/a,
    // which says it: a warning per side for each would bury the others.
    bool warn_of_metrics_neither_has = true;
    // Whether a point exactly like another (rate and score) is the same
    // encode, counted once (bd_rate's copies_once): the BD-rate tab's, where
    // one encode's run file may be added twice. The command line ties them,
    // as fasteval does.
    bool copies_once = false;
};

// The BD-rates of `test` against `anchor` for the sequences both have; with
// none in both, a report without sequences, whose warnings name those left
// out. Throws std::runtime_error for a group column the anchor does not
// have, the message naming the command line's option.
BdRateReport bd_rate_report(const RateTable& anchor, const RateTable& test, const BdRateOptions& options);

// A BD-rate as the table shows it: "+1.2%", "-0.0%" (the sign as Python's
// "{:+.1f}" gives it), or "n/a".
std::string bd_rate_percent_text(const std::optional<double>& value);

// The report as the command line prints it: a line naming the encoders, then
// a markdown table with a column per metric, and rows for the mean, the
// median, each group's, and each sequence.
std::string bd_rate_table(const BdRateReport& report, const std::string& anchor_name, const std::string& test_name);

// The report as a CSV file, for a spreadsheet: the table's rows, with their
// name, a sequence's group and encode counts, and each BD-rate in % in full
// (empty for none), by metric key. A UTF-8 byte order mark and CR LF line
// ends, as the app's other CSV files.
std::string bd_rate_csv(const BdRateReport& report);

// What bd_rate_json's document is: its own format, not compare's results.
inline constexpr const char* bd_rate_format = "bdrate-1";

// The report as JSON, its numbers in full: the command line's bdrate --json,
// and the BD-rate tab's table saved as JSON. "anchor" and "test" say where
// each side's encodes are from (the command line's: its file; the window's:
// the encoder's name, as a side may hold many files and videos), and
// "anchor_name" and "test_name" what the program names it (the file's name;
// the encoder's).
nlohmann::ordered_json bd_rate_json(const BdRateReport& report, const std::string& anchor, const std::string& test,
                                    const std::string& anchor_name, const std::string& test_name);

}  // namespace vml
