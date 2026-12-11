#include "vml/pair_alignment.h"

#include <exception>

#include "sample_search.h"
#include "vml/app_log.h"
#include "vml/crop_detect.h"
#include "vml/file_fingerprint.h"
#include "vml/sample_place.h"
#include "vml/time_format.h"

namespace vml {

namespace {

const app_log::Logger logger("vml.pair_alignment");

// Whether the test may be a sample of the reference from anywhere in it (find_in_reference), with no place given.
bool may_be_searched(const PairAlignmentRequest& request) {
    return !request.center && may_be_a_sample(request.reference.fps > 0 ? request.reference.fps : request.test.fps,
                                              request.reference.estimated_frame_count(),
                                              request.test.estimated_frame_count(), request.options);
}

// The version of the search for a test in the whole reference: a pair it may be made for is filed by it, so that an
// answer of another search (a scene's first place of two, "not found" by fewer looks) is not used.
constexpr int sample_search_version = 2;

// The key the pair's result is saved under; empty where a file cannot be read.
std::string key_of(const PairAlignmentRequest& request) {
    const std::optional<std::string> reference = sampled_file_hash(request.reference.path);
    const std::optional<std::string> test = sampled_file_hash(request.test.path);
    if (!reference || !test) {
        return {};
    }
    const std::string key = alignment_key(*reference, *test, request.crops, request.options);
    if (request.center) {  // a place given is part of the question: its answer is filed apart from the plain search's
        return key + "-at" + std::to_string(*request.center);
    }
    return may_be_searched(request) ? key + "-search" + std::to_string(sample_search_version) : key;
}

PairAlignment taken(const Alignment& alignment, const PairAlignmentRequest& request, bool from_saved) {
    PairAlignment pair;
    pair.alignment = alignment;
    pair.from_saved = from_saved;
    pair.message = alignment_message(alignment);
    if (const std::optional<Leads> leads = alignment_leads(alignment)) {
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

PairAlignment check_pair_alignment(const PairAlignmentRequest& request, const CancelToken& cancel,
                                   const std::function<void(const std::string&)>& say,
                                   const std::function<void(double)>& progress) {
    const std::string key = request.saved_folder.empty() ? std::string() : key_of(request);
    if (request.read_saved && !key.empty()) {
        const std::optional<Alignment> saved = load_saved_alignment(request.saved_folder, key);
        if (saved) {
            if (progress) {
                progress(1.0);
            }
            return taken(*saved, request, true);
        }
    }
    // Which GPU decoders FFmpeg has (the first asking starts FFmpeg, ~0.3 s; remembered after), only where a video
    // is large enough for alignment_decoders to give it one. The black bars are found with the same decoders as the
    // reads, as a run finds them with its own: the GPU's frames are downloaded and match software's bit for bit
    // (alignment_decoders keeps only exact decoding), so the boxes are the same.
    const auto large = [](const VideoInfo& video) {
        return video.width * static_cast<long long>(video.height) > gpu_read_pixels;
    };
    AlignmentDecoders decoders;
    if (request.gpu_decode && (large(request.reference) || large(request.test))) {
        try {
            decoders = alignment_decoders(DecodingCapabilities::remembered(request.ffmpeg), request.gpu_vendor,
                                          request.reference, request.test);
        } catch (const std::exception& error) {
            logger.info(std::string("Alignment: GPU decoders not known (") + error.what() + "): decoded in software");
        }
    }
    std::optional<CropBox> reference_crop;
    std::optional<CropBox> test_crop;
    if (request.crops.mode != CropMode::none) {
        try {
            std::tie(reference_crop, test_crop) =
                crops_for(request.crops, request.ffmpeg, request.reference, request.test, cancel, decoders.reference,
                          decoders.test, request.scale_algorithm);
        } catch (const CropDetectError& error) {
            if (say) {
                say(std::string("Black bars not found (") + error.what() + "): the whole pictures are compared");
            }
        }
    }
    const auto align_at = [&](long long center, const std::function<void(double)>& to) {
        return align_pair(request.ffmpeg, request.ffprobe, request.reference, request.test, reference_crop, test_crop,
                          request.options, cancel, request.whole_reads, say, to, center, decoders);
    };
    Alignment alignment;
    if (may_be_searched(request)) {
        const FingerprintSpansReader read =
            video_fingerprints(request.ffmpeg, request.ffprobe, request.reference, request.test, reference_crop,
                               test_crop, request.whole_reads, decoders);
        const double fps = request.reference.fps > 0 ? request.reference.fps : request.test.fps;
        const auto find = [&](const FrameSpan& part, const std::function<void(double)>& to) {
            return find_in_reference(request.ffmpeg, request.reference, reference_crop, read, part, fps,
                                     request.options, cancel, to);
        };
        alignment = align_sample(request, find, align_at, say, progress);
    } else {
        alignment = align_at(request.center.value_or(0), progress);
    }
    // (an answer for want of an index is no answer: asked again)
    if (request.save && !key.empty() && alignment.not_ruled_out != Alignment::NotRuledOut::no_index) {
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
