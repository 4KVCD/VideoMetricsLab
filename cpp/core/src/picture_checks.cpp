// Packet and decoded-picture validation (picture_checks.h): detecting filter-inserted
// extradata, classifying leading RASL/RADL pictures, and verifying PTS correspondence.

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

// Returns true if an Annex B start code begins at `at` (4-byte 00 00 00 01, or
// 3-byte 00 00 01 not preceded by a zero byte).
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
    // IRAP NAL type bounds as recognized by FFmpeg's mp4toannexb filters.
    const int first_irap = vvc ? vvc_unit::idr_w_radl : hevc_unit::first_random_access;
    const int last_irap = vvc ? vvc_unit::last_random_access : hevc_unit::last_random_access;
    // Collect NAL start offsets (including 3- or 4-byte start codes) before the first IRAP slice.
    std::vector<std::size_t> units;
    std::optional<std::size_t> irap;
    for_each_nal_unit(packet, *kind, [&](const NalUnit& unit) {
        const std::size_t code = unit.at - 3;
        const std::size_t start = code > 0 && packet[code - 1] == 0 ? code - 1 : code;
        if (unit.type >= first_irap && unit.type <= last_irap) {
            irap = start;
            return false;
        }
        // Non-IRAP slice: mp4toannexb never injects extradata here, so stop scanning.
        // (For VVC mixed-slice subpictures, the first slice determines the picture type.)
        if (is_slice(*kind, unit.type)) {
            return false;
        }
        units.push_back(start);
        return true;
    });
    if (!irap || size == 0) {
        return std::nullopt;  // mp4toannexb only inserts extradata before an IRAP slice
    }
    for (const std::size_t start : units) {
        const std::size_t end = start + size;
        // Inserted extradata must end on a NAL start-code boundary (or at the IRAP slice).
        if (end > *irap || (end != *irap && !start_code_begins(packet, end))) {
            continue;
        }
        if (mz_adler32(0, packet.data() + start, size) == adler) {  // framecrc seeds Adler-32 with 0, not 1
            return std::pair{start, end};
        }
    }
    return std::nullopt;
}

LeadingPictures::Verdict LeadingPictures::take(const std::vector<std::uint8_t>& packet) {
    if (!open_) {
        return Verdict::feed;  // past all leading pictures: no further NAL scanning needed
    }
    if (vvc_) {
        const std::optional<int> picture = base_layer_picture(packet, NalCodec::vvc);
        if (!picture) {
            return Verdict::feed;  // non-picture packet (e.g. parameter sets only)
        }
        if (first_) {
            first_ = false;
            if (*picture == vvc_unit::gdr) {
                return Verdict::refuse;  // VVC GDR recovery-point leading pictures are not handled here
            }
            open_ = *picture == vvc_unit::cra;  // only CRA can be followed by RASL leading pictures
            return Verdict::feed;
        }
        if (*picture == vvc_unit::rasl) {
            ++skipped_;
            return Verdict::hide;
        }
        open_ = *picture == vvc_unit::radl;  // RADL is displayed; more leading pictures may follow
        return Verdict::feed;
    }
    // Find the first base-layer slice NAL type and whether the packet carries parameter sets.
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
        // Only CRA or BLA pictures can be followed by RASL leading pictures.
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
    // RADL is displayed and more leading pictures may follow; any other type ends them.
    open_ = *picture == hevc_unit::radl_n || *picture == hevc_unit::radl_r;
    return Verdict::feed;
}

bool warns_of_changed_timestamps(std::string_view line) {
    static const std::regex warning(R"(timestamp|\bdts\b|\bpts\b|monoton)",
                                    std::regex::ECMAScript | std::regex::icase);
    // Ignore benign notes: unset timestamps (checked directly by PacketReader unless skipped)
    // and MP4 edit-list index lookups (affecting both framecrc and FFmpeg decode identically).
    return std::regex_search(line.begin(), line.end(), warning) &&
           line.find("Timestamps are unset in a packet") == std::string_view::npos &&
           line.find("Missing key frame while searching for timestamp") == std::string_view::npos &&
           line.find("Cannot find an index entry before timestamp") == std::string_view::npos;
}

namespace {

// Builds a GpuDecodeFailedError, attaching repeated-timestamp diagnostics when involved.
GpuDecodeFailedError failed(const std::string& failure, bool repeat_involved) {
    if (!repeat_involved) {
        return GpuDecodeFailedError(failure);
    }
    // Omit raw PTS values: they are relative to the seek start rather than the file's timeline.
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
        // Any repeated PTS at or before `pts` is still pending (the second output for a
        // repeated PTS fails above), explaining a packet/picture mismatch.
        const bool repeat_involved = !repeated_.empty() && *repeated_.begin() <= pts;
        // Drop optional (hidden leading) packets stamped before this output picture.
        while (!waiting_.empty() && *waiting_.begin() < pts && optional_.contains(*waiting_.begin())) {
            optional_.erase(optional_.find(*waiting_.begin()));
            waiting_.erase(waiting_.begin());
            ++dropped_count_;
        }
        // A waiting non-optional packet with an earlier PTS means a picture was dropped.
        if (!waiting_.empty() && *waiting_.begin() < pts) {
            throw failed(decoder_ + " gave " + std::to_string(shown_count_) + " pictures for " +
                             std::to_string(shown_count_ + 1) + " packets",
                         repeat_involved);
        }
        if (waiting_.empty() || *waiting_.begin() != pts) {
            throw failed(decoder_ + " gave pictures the packets do not have", repeat_involved);
        }
        waiting_.erase(waiting_.begin());  // erase one entry only (multiset::erase(pts) would remove duplicates)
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
    // Unmatched optional pictures remaining at EOF were legitimately hidden.
    if (shown_count_ + dropped_count_ + static_cast<long long>(optional_.size()) != fed_count_) {
        // If any timestamps repeated, at least one duplicate must be among the missing pictures.
        throw failed(decoder_ + " gave " + std::to_string(shown_count_) + " pictures for " +
                         std::to_string(fed_count_) + " packets",
                     !repeated_.empty());
    }
}

}  // namespace vml
