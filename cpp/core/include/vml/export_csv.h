// A result's per-frame scores as CSV, as the window's per-frame scores
// exports write them (a port of export_csv in vmaf_app/core/run_io.py), or as
// JSON. The files' names: output_names.h.
#pragma once

#include <filesystem>
#include <string>

#include "vml/output_names.h"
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

}  // namespace vml
