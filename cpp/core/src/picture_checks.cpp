// The checks of a stream's packets and decoded pictures (picture_checks.h): a
// configuration inserted into a packet, leading pictures passed over, the
// pictures each packet should give.

#include "vml/picture_checks.h"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <regex>
#include <set>

#include <miniz.h>

#include "bitstream.h"
#include "vml/decode_errors.h"

namespace vml {

using namespace bitstream;

namespace {

// Whether a start code begins at `at`: a 4-byte one (00 00 00 01), or a 3-byte one that is not the rest of such.
bool start_code_begins(Bytes packet, std::size_t at) {
    const StartCode code = find_start_code(packet.first(std::min(packet.size(), at + 4)), at, 0);
    return code.found && (code.at == at + 1 || at == 0 || packet[at - 1] != 0);
}

}  // namespace

std::optional<std::pair<std::size_t, std::size_t>> find_inserted_configuration(const std::vector<std::uint8_t>& packet,
                                                                               std::string_view codec,
                                                                               std::size_t size, std::uint32_t adler) {
    const std::optional<NalCodec> kind = nal_codec(codec);
    if (kind != NalCodec::hevc && kind != NalCodec::vvc) {
        return std::nullopt;
    }
    const bool vvc = *kind == NalCodec::vvc;
    // The random access pictures as the filters count them
    const int first_irap = vvc ? vvc_unit::idr_w_radl : hevc_unit::first_random_access;
    const int last_irap = vvc ? vvc_unit::last_random_access : hevc_unit::last_random_access;
    // Where each unit starts, its start code included: the filters write 4-byte ones (00 00 00 01), the copy's
    // included; a packet passed through as it was may have 3-byte ones.
    std::vector<std::size_t> units;
    std::optional<std::size_t> irap;
    for_each_nal_unit(packet, *kind, [&](const NalUnit& unit) {
        const std::size_t code = unit.at - 3;
        const std::size_t start = code > 0 && packet[code - 1] == 0 ? code - 1 : code;
        if (unit.type >= first_irap && unit.type <= last_irap) {
            irap = start;
            return false;
        }
        // Any other picture's slice: no copy, and the rest of a large packet is not read. (A VVC picture whose
        // subpictures mix types is taken by its first slice.)
        if (is_slice(*kind, unit.type)) {
            return false;
        }
        units.push_back(start);
        return true;
    });
    if (!irap || size == 0) {
        return std::nullopt;  // the filters add it only before a random access picture's slices
    }
    for (const std::size_t start : units) {
        const std::size_t end = start + size;
        // A run of whole units: the copy ends where another start code begins.
        if (end > *irap || (end != *irap && !start_code_begins(packet, end))) {
            continue;
        }
        if (mz_adler32(0, packet.data() + start, size) == adler) {  // framecrc's, which starts from 0, not 1
            return std::pair{start, end};
        }
    }
    return std::nullopt;
}

LeadingPictures::Verdict LeadingPictures::take(const std::vector<std::uint8_t>& packet) {
    if (!open_) {
        return Verdict::feed;  // past the leading pictures: nothing more is read of the packets
    }
    if (vvc_) {
        const std::optional<int> picture = base_layer_picture(packet, NalCodec::vvc);
        if (!picture) {
            return Verdict::feed;  // no picture in it: nothing to decide yet
        }
        if (first_) {
            first_ = false;
            if (*picture == vvc_unit::gdr) {
                return Verdict::refuse;  // its pictures until the recovery point: not followed here
            }
            open_ = *picture == vvc_unit::cra;  // only a CRA picture can have RASL pictures after it
            return Verdict::feed;
        }
        if (*picture == vvc_unit::rasl) {
            ++skipped_;
            return Verdict::hide;
        }
        open_ = *picture == vvc_unit::radl;  // shown; more leading pictures may follow it
        return Verdict::feed;
    }
    // The packet's picture (its first slice on the base layer, after the
    // parameter sets, delimiter and SEI that may come first), and whether it
    // carries parameter sets.
    std::optional<int> picture;
    bool parameter_sets = false;
    for_each_nal_unit(packet, NalCodec::hevc, [&](const NalUnit& unit) {
        if (unit.type >= hevc_unit::first_parameter_set && unit.type <= hevc_unit::last_parameter_set) {
            parameter_sets = true;
        } else if (unit.type <= hevc_unit::last_picture && unit.layer == 0 && !picture) {
            picture = unit.type;
        }
        return true;
    });
    if (!picture) {
        return Verdict::feed;  // no picture in it: nothing to decide yet
    }
    if (first_) {
        // Only a CRA or BLA picture can have RASL pictures after it.
        first_ = false;
        open_ = *picture == hevc_unit::cra ||
                (*picture >= hevc_unit::first_random_access && *picture < hevc_unit::first_idr);
        return Verdict::feed;
    }
    if (*picture == hevc_unit::rasl_n || *picture == hevc_unit::rasl_r) {
        if (parameter_sets) {
            return Verdict::refuse;
        }
        ++skipped_;
        return Verdict::skip;
    }
    // A RADL picture is decoded and shown, and more leading pictures may
    // follow it; any other ends them.
    open_ = *picture == hevc_unit::radl_n || *picture == hevc_unit::radl_r;
    return Verdict::feed;
}

bool warns_of_changed_timestamps(std::string_view line) {
    static const std::regex warning(R"(timestamp|\bdts\b|\bpts\b|monoton)",
                                    std::regex::ECMAScript | std::regex::icase);
    // framecrc's note for each packet with no timestamps: the reader refuses
    // such a packet itself, unless it passes it over. The MP4 reader's notes
    // as it reads an edit list into its index (a VVenC MP4's: its first
    // keyframe is shown after leading pictures): they change what the
    // listing and FFmpeg's decoding both read, alike, not the copy.
    return std::regex_search(line.begin(), line.end(), warning) &&
           line.find("Timestamps are unset in a packet") == std::string_view::npos &&
           line.find("Missing key frame while searching for timestamp") == std::string_view::npos &&
           line.find("Cannot find an index entry before timestamp") == std::string_view::npos;
}

namespace {

// `failure`, with why when the video's packets repeat timestamps
// (`repeat_involved`: the failure is over one of them).
GpuDecodeFailedError failed(const std::string& failure, bool repeat_involved) {
    if (!repeat_involved) {
        return GpuDecodeFailedError(failure);
    }
    // No timestamp named: these are on the decoder's own timeline (a seek's
    // start is its zero), which is not the file's.
    return GpuDecodeFailedError(
        failure + ": the video's packets repeat timestamps, so its pictures cannot be matched to them. Its file's "
                  "timestamps are broken, as a stream copy can leave them: cut it again from the original",
        "", false, DecodeFailure::timestamps_repeat);
}

}  // namespace

void PictureChecks::fed(long long pts, bool discard, bool optional) {
    const std::lock_guard lock(mutex_);
    if (waiting_.contains(pts)) {
        repeated_.insert(pts);
    }
    waiting_.insert(pts);
    ++fed_count_;
    if (discard) {
        discard_.insert(pts);
    }
    if (optional) {
        optional_.insert(pts);
    }
}

bool PictureChecks::take(long long pts) {
    bool discarded = false;
    {
        const std::lock_guard lock(mutex_);
        if (last_shown_ && pts <= *last_shown_) {
            throw failed(decoder_ + " gave pictures out of order",
                         repeated_.contains(pts) || repeated_.contains(*last_shown_));
        }
        // A repeated timestamp at or below this picture's is still waiting
        // (the second picture of one fails above), so it is why the
        // pictures and packets part.
        const bool repeat_involved = !repeated_.empty() && *repeated_.begin() <= pts;
        // Optional pictures stamped before this one that didn't come won't: passed over.
        while (!waiting_.empty() && *waiting_.begin() < pts && optional_.contains(*waiting_.begin())) {
            optional_.erase(optional_.find(*waiting_.begin()));
            waiting_.erase(waiting_.begin());
            ++dropped_count_;
        }
        // An earlier-stamped packet is waiting only if it was fed, so its
        // picture was due before this one. A packet fed after this picture
        // came out would come out of order, which fails above.
        if (!waiting_.empty() && *waiting_.begin() < pts) {
            throw failed(decoder_ + " gave " + std::to_string(shown_count_) + " pictures for " +
                             std::to_string(shown_count_ + 1) + " packets",
                         repeat_involved);
        }
        if (waiting_.empty() || *waiting_.begin() != pts) {
            throw failed(decoder_ + " gave pictures the packets do not have", repeat_involved);
        }
        waiting_.erase(waiting_.begin());  // one of them: erase(pts) would take every packet of a repeated one
        if (const auto found = optional_.find(pts); found != optional_.end()) {
            optional_.erase(found);
        }
        discarded = discard_.contains(pts);
    }
    ++shown_count_;
    last_shown_ = pts;
    return discarded;
}

std::optional<long long> PictureChecks::earliest_waiting() {
    const std::lock_guard lock(mutex_);
    return waiting_.empty() ? std::nullopt : std::optional(*waiting_.begin());
}

void PictureChecks::check_end() {
    const std::lock_guard lock(mutex_);
    // Optional pictures still waiting at the end never came: as many as are left.
    if (shown_count_ + dropped_count_ + static_cast<long long>(optional_.size()) != fed_count_) {
        // A repeated timestamp's packets cannot all have had their pictures
        // (the second fails take), so one is among those missing.
        throw failed(decoder_ + " gave " + std::to_string(shown_count_) + " pictures for " +
                         std::to_string(fed_count_) + " packets",
                     !repeated_.empty());
    }
}

}  // namespace vml
