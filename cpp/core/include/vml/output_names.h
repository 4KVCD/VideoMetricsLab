// The app names files by two rules, both safe on every system:
// - output_stem: the files a script finds by name (the command line's
//   outputs, the window's per-frame scores and run files): letters, digits
//   and "-_." only, as the Python app named them.
// - file_name_of: the files a person reads by name (the window's exports and
//   the names its save dialogs suggest): the name as it is, but for what
//   Windows refuses or changes in one. Applied on every system, as an archive
//   made on one is opened on another.
//
// Ported from the file-name helpers of vmaf_app/core/run_io.py.
#pragma once

#include <filesystem>
#include <set>
#include <string>
#include <vector>

namespace vml {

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
