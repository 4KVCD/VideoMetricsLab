// A result's per-frame scores as CSV, as the window's per-frame scores
// exports write them (a port of export_csv and its file-name helpers in
// vmaf_app/core/run_io.py), or as JSON.
#pragma once

#include <filesystem>
#include <set>
#include <string>
#include <vector>

#include "vml/results.h"

namespace vml {

// Writes a result as CSV: one row per frame any metric scored, a column per
// frame metric. The first seven columns are always frame, time_s, vmaf,
// vmaf_neg, psnr, ssim, xpsnr (scripts rely on them), then the other frame
// metrics in the registry's order; a metric with no score for a frame
// leaves its cell blank. Throws std::runtime_error when the file cannot be
// written.
void export_csv(const ComparisonResult& result, const std::filesystem::path& path);
// export_csv's file as text.
std::string per_frame_csv(const ComparisonResult& result);

// The same table as JSON, for scripts that read JSON: document_head's keys
// (frames-1), "reference" and "test" (the videos' paths), "fps", "columns"
// (the CSV's header) and "rows", each one of the CSV's rows as a list, a
// blank cell null. Numbers as Python's json writes them, but an endless one
// (identical frames' XPSNR) as "inf", as the results write it: JSON has no
// infinity, and Python's Infinity is not JSON. Each row on a line of its own.
// export_per_frame_json writes it to `path`, throwing as export_csv does.
std::string per_frame_json(const ComparisonResult& result);
void export_per_frame_json(const ComparisonResult& result, const std::filesystem::path& path);
// per_frame_csv's and per_frame_json's text, each where wanted (else empty),
// made from one table: a 2-hour video's takes a few hundred milliseconds.
struct PerFrameTexts {
    std::string csv;
    std::string json;
};
PerFrameTexts per_frame_texts(const ComparisonResult& result, bool csv, bool json);

// Writes `first` minus `second` as CSV, paired as vml/difference.h pairs
// them: export_csv's rows, times and header for `first`, each cell the
// difference at that frame (CVVDP's: at that second; its video JOD, the two
// videos' JODs subtracted). A metric only one result has, or a frame without
// a pair, leaves its cells blank. Throws as export_csv does.
void export_difference_csv(const ComparisonResult& first, const ComparisonResult& second,
                           const std::filesystem::path& path);

// The app names files by two rules, both safe on every system:
// - output_stem: the files a script finds by name (the command line's
//   outputs, the window's per-frame scores and run files): letters, digits
//   and "-_." only, as the Python app named them.
// - file_name_of: the files a person reads by name (the window's exports and
//   the names its save dialogs suggest): the name as it is, but for what
//   Windows refuses or changes in one. Applied on every system, as an archive
//   made on one is opened on another.

// A label reduced to something usable as a file name: letters, digits and
// "-_." kept, everything else "_".
std::string safe_filename_stem(const std::string& label);
// The name a label's output file starts with: safe_filename_stem, or "run" for
// a label with nothing left.
std::string output_stem(const std::string& label);
// `name` (UTF-8) as a file name, its suffix still to come: what Windows
// refuses in one (<>:"/\|?*, control characters) made "_"; spaces at the
// start and spaces and dots at the end dropped (Windows drops those at the
// end itself); a device's name (CON, NUL, COM1...) given a "_" after it.
std::string file_name_of(const std::string& name);

// The label of export_difference_csv's file, "<first>_minus_<second>", each
// name cut to 60 characters so that two long names still make a usable path.
std::string difference_label(const std::string& first, const std::string& second);

// A path in `folder` for `label` that clashes with nothing on disk or in
// `reserved` (which it is added to): label.csv, then label_2.csv...
std::filesystem::path unique_output_path(const std::filesystem::path& folder, const std::string& label,
                                         const std::string& suffix, std::set<std::filesystem::path>& reserved);
// unique_output_path for several files of one label: one name free for every
// suffix (label_bitrate_frames.csv and label_bitrate_seconds.csv both, or
// label_2_...), so that the files stay together. The paths in the suffixes'
// order.
std::vector<std::filesystem::path> unique_output_paths(const std::filesystem::path& folder, const std::string& label,
                                                       const std::vector<std::string>& suffixes,
                                                       std::set<std::filesystem::path>& reserved);
// unique_output_paths for files of names of their own (`names`, each with its
// extension, as they are): numbered alike before their extension where any
// of them is taken ("clip - results_2.json" and "clip - VMAF_2.png"), so that
// the files of one export stay together. The paths in the names' order.
std::vector<std::filesystem::path> unique_output_names(const std::filesystem::path& folder,
                                                       const std::vector<std::string>& names,
                                                       std::set<std::filesystem::path>& reserved);

}  // namespace vml
