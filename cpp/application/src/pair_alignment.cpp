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
    // A place given is part of the question: its answer is filed apart from the plain search's.
    const std::string key = alignment_key(*reference, *test, request.crops, request.options);
    return request.center ? key + "-at" + std::to_string(*request.center) : key;
}

// Whether a test the search near the start found nothing for may be a sample of the reference from further
// in (find_in_reference), with no place given.
bool may_be_searched(const PairAlignmentRequest& request) {
    return !request.center && may_be_a_sample(request.reference.fps > 0 ? request.reference.fps : request.test.fps,
                                              request.reference.estimated_frame_count(),
                                              request.test.estimated_frame_count(), request.options);
}

// A saved answer still taken: not one of not found, saved before the whole reference was searched, where
// whole reads now allow that search.
bool saved_still_answers(const Alignment& saved, const PairAlignmentRequest& request) {
    return !(saved.outcome == Alignment::Outcome::no_match && !saved.searched_whole && request.whole_reads &&
             may_be_searched(request));
}

PairAlignment taken(const Alignment& alignment, const PairAlignmentRequest& request, bool from_saved) {
    PairAlignment pair;
    pair.alignment = alignment;
    pair.from_saved = from_saved;
    pair.message = alignment_message(alignment);
    pair.searched_whole = alignment.searched_whole && (alignment.outcome == Alignment::Outcome::aligned ||
                                                       alignment.outcome == Alignment::Outcome::offset);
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
    if (!saved || !saved_still_answers(*saved, request)) {
        return std::nullopt;
    }
    return taken(*saved, request, true);
}

PairAlignment check_pair_alignment(const PairAlignmentRequest& request, const CancelToken& cancel,
                                   const std::function<void(const std::string&)>& say,
                                   const std::function<void(double)>& progress) {
    const std::string key = request.saved_folder.empty() ? std::string() : key_of(request);
    if (request.read_saved && !key.empty()) {
        const std::optional<Alignment> saved = load_saved_alignment(request.saved_folder, key);
        if (saved && saved_still_answers(*saved, request)) {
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
    const bool search_may_follow = may_be_searched(request);
    // Near the start (or the place given) first: a share of the progress, where a whole search may follow.
    const double first_share = search_may_follow && request.whole_reads ? 0.2 : 1.0;
    const auto part_progress = [&progress](double from, double share) {
        return [&progress, from, share](double done) {
            if (progress) {
                progress(from + share * done);
            }
        };
    };
    const auto align_at = [&](long long center, const std::function<void(double)>& to) {
        return align_pair(request.ffmpeg, request.ffprobe, request.reference, request.test, reference_crop, test_crop,
                          request.options, cancel, request.whole_reads, say, to, center, decoders);
    };
    const auto lines_up = [](const Alignment& found) {
        return found.outcome == Alignment::Outcome::aligned || found.outcome == Alignment::Outcome::offset;
    };
    Alignment alignment = align_at(request.center.value_or(0), part_progress(0.0, first_share));
    bool search_off = false;
    // Only where nothing was found near the start: a drift or a pair not sure of was found there.
    if (search_may_follow && alignment.outcome == Alignment::Outcome::no_match) {
        if (!request.whole_reads) {
            search_off = true;
        } else {
            if (say) {
                say("Not found near the start: looking for it in the whole reference, which is read whole");
            }
            const std::vector<long long> places = find_in_reference(
                ffmpeg_fingerprints(request.ffmpeg, request.ffprobe, request.reference, request.test, reference_crop,
                                    test_crop, true, decoders),
                request.reference.fps > 0 ? request.reference.fps : request.test.fps,
                request.reference.estimated_frame_count(), request.test.estimated_frame_count(), cancel,
                part_progress(first_share, 0.7));
            const double each = places.empty() ? 0.0 : 0.1 / static_cast<double>(places.size());
            for (std::size_t i = 0; i < places.size(); ++i) {
                Alignment found = align_at(places[i], part_progress(0.9 + each * static_cast<double>(i), each));
                if (lines_up(found)) {
                    alignment = std::move(found);
                    break;
                }
            }
            alignment.searched_whole = true;  // found or not: not asked again
            if (progress) {
                progress(1.0);
            }
        }
    }
    // Not saved where the whole search was skipped for want of whole reads: with them allowed, the next
    // check searches.
    if (request.save && !key.empty() && !search_off) {
        try {
            save_alignment(request.saved_folder, key, alignment);
        } catch (const std::exception& error) {
            // Found all the same: only the next check of this pair does it again.
            logger.warning(std::string("The alignment could not be saved: ") + error.what());
        }
    }
    PairAlignment pair = taken(alignment, request, false);
    pair.whole_search_off = search_off;
    return pair;
}

}  // namespace vml
