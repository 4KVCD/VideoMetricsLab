#include "vml/pair_alignment.h"

#include <exception>

#include "vml/app_log.h"
#include "vml/crop_detect.h"
#include "vml/file_fingerprint.h"
#include "vml/time_format.h"

namespace vml {

namespace {

const app_log::Logger logger("vml.pair_alignment");

// The key the pair's result is saved under; empty where a file cannot be read.
std::string key_of(const PairAlignmentRequest& request) {
    const std::optional<std::string> reference = sampled_file_hash(request.reference.path);
    const std::optional<std::string> test = sampled_file_hash(request.test.path);
    if (!reference || !test) {
        return {};
    }
    return alignment_key(*reference, *test, request.crops, request.options);
}

PairAlignment taken(const Alignment& alignment, const PairAlignmentRequest& request, bool from_saved) {
    PairAlignment pair;
    pair.alignment = alignment;
    pair.from_saved = from_saved;
    pair.message = alignment_message(alignment);
    if (const std::optional<AlignmentLeads> leads = alignment_leads(alignment)) {
        pair.common = aligned_range(alignment, request.reference, request.test);
        if (pair.common) {
            pair.leads = *leads;
        }
    }
    return pair;
}

}  // namespace

bool needs_alignment_check(const VideoInfo& reference, const VideoInfo& test, const ComparedRange& range,
                           bool resolution_test) {
    return range.whole() && !resolution_test && lengths_alone_differ(reference, test);
}

std::string alignment_check_note(const VideoInfo& reference, const VideoInfo& test) {
    return "Its length (" + format_hms(test.length_seconds(), 3) + ") differs from the reference's (" +
           format_hms(reference.length_seconds(), 3) + "): checking how they line up, by their content.";
}

std::optional<PairAlignment> saved_pair_alignment(const PairAlignmentRequest& request) {
    if (!request.read_saved || request.saved_folder.empty()) {
        return std::nullopt;
    }
    const std::string key = key_of(request);
    const std::optional<Alignment> saved = load_saved_alignment(request.saved_folder, key);
    if (!saved) {
        return std::nullopt;
    }
    return taken(*saved, request, true);
}

PairAlignment check_pair_alignment(const PairAlignmentRequest& request, const CancelToken& cancel,
                                   const std::function<void(const std::string&)>& say,
                                   const std::function<void(double)>& progress) {
    const std::string key = request.saved_folder.empty() ? std::string() : key_of(request);
    if (request.read_saved && !key.empty()) {
        if (const std::optional<Alignment> saved = load_saved_alignment(request.saved_folder, key)) {
            if (progress) {
                progress(1.0);
            }
            return taken(*saved, request, true);
        }
    }
    std::optional<CropBox> reference_crop;
    std::optional<CropBox> test_crop;
    if (request.crops.mode != CropMode::none) {
        try {
            std::tie(reference_crop, test_crop) =
                crops_for(request.crops, request.ffmpeg, request.reference, request.test, cancel, std::nullopt,
                          std::nullopt, request.scale_algorithm);
        } catch (const CropDetectError& error) {
            if (say) {
                say(std::string("Black bars not found (") + error.what() + "): the whole pictures are compared");
            }
        }
    }
    const Alignment alignment = align_pair(request.ffmpeg, request.ffprobe, request.reference, request.test,
                                           reference_crop, test_crop, request.options, cancel, request.whole_reads, say,
                                           progress);
    if (request.save && !key.empty()) {
        try {
            save_alignment(request.saved_folder, key, alignment);
        } catch (const std::exception& error) {
            // Found all the same: only the next check of this pair does it again.
            logger.warning(std::string("The alignment could not be saved: ") + error.what());
        }
    }
    return taken(alignment, request, false);
}

}  // namespace vml
