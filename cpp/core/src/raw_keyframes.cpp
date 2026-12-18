#include "vml/raw_keyframes.h"

#include <algorithm>
#include <cstring>
#include <utility>

#include "bitstream.h"
#include "vml/annex_b.h"
#include "vml/platform/system.h"

namespace vml {

namespace {

// 4 MB read chunks: large enough for sequential I/O, small enough (~20 ms on USB HDD)
// that a cancellation or seek check responds promptly.
constexpr std::size_t block_size = 4 << 20;

// Bytes inspected after each start code: 2-byte HEVC/VVC NAL header + 1st payload byte.
constexpr std::size_t unit_bytes_read = 3;
// Max tail bytes carried across block boundaries (start code + header bytes).
constexpr std::size_t most_carried = 3 + unit_bytes_read;

enum class Kind { keyframe, rasl, radl, other };

Kind vvc_kind(int type) {
    // Exclude GDR pictures: they are not clean random-access seek points.
    if (type >= vvc_unit::idr_w_radl && type <= vvc_unit::cra) {
        return Kind::keyframe;
    }
    return type == vvc_unit::rasl ? Kind::rasl : type == vvc_unit::radl ? Kind::radl : Kind::other;
}

Kind hevc_kind(int type) {
    if (type >= hevc_unit::first_random_access && type <= hevc_unit::last_random_access) {
        return Kind::keyframe;
    }
    return type == hevc_unit::rasl_n || type == hevc_unit::rasl_r   ? Kind::rasl
           : type == hevc_unit::radl_n || type == hevc_unit::radl_r ? Kind::radl
                                                                    : Kind::other;
}

}  // namespace

RawKeyframes::RawKeyframes(std::filesystem::path path, RawCodec codec)
    : path_(std::move(path)), codec_(codec) {}

void RawKeyframes::scan(const std::uint8_t* bytes, std::size_t size) {
    buffer_.resize(most_carried + block_size);
    while (size > 0) {
        const std::size_t piece = std::min(size, block_size);
        std::memcpy(buffer_.data() + carried_, bytes, piece);
        scan_buffer(piece);
        bytes += piece;
        size -= piece;
    }
    buffer_.resize(carried_);
}

bool RawKeyframes::read_block(std::FILE* file) {
    const std::size_t got = std::fread(buffer_.data() + carried_, 1, block_size, file);
    if (got == 0) {
        return false;
    }
    scan_buffer(got);
    return true;
}

void RawKeyframes::scan_buffer(std::size_t added) {
    const bitstream::Bytes bytes(buffer_.data(), carried_ + added);
    const std::int64_t base = scanned_to_ - static_cast<std::int64_t>(carried_);
    bitstream::StartCode code = bitstream::find_start_code(bytes, 0, unit_bytes_read);
    for (; code.found; code = bitstream::find_start_code(bytes, code.at + 3, unit_bytes_read)) {
        const std::uint8_t* unit = bytes.data() + code.at + 3;
        // Valid HEVC/VVC headers never have byte 1 == 0 (nuh_temporal_id_plus1 != 0);
        // 0 indicates a back-to-back start code after an empty NAL in a damaged file.
        if (unit[1] != 0) {
            on_header(base + static_cast<std::int64_t>(code.at), unit, unit[2]);
        }
    }
    scanned_to_ += static_cast<std::int64_t>(added);
    // Carry trailing bytes to the next block in case a start code straddles the boundary.
    carried_ = bytes.size() - code.at;
    std::memmove(buffer_.data(), bytes.data() + code.at, carried_);
}

void RawKeyframes::add_packet(std::int64_t offset, const std::uint8_t* packet, std::size_t size, int length_size) {
    const auto length_bytes = static_cast<std::size_t>(length_size);
    std::size_t at = 0;
    while (at + length_bytes <= size) {
        std::size_t length = 0;
        for (std::size_t byte = 0; byte < length_bytes; ++byte) {
            length = length << 8 | packet[at + byte];
        }
        at += length_bytes;
        if (length < 2 || at + length > size) {
            break;
        }
        // EOS/EOB NAL units consist of a 2-byte header with no payload.
        on_header(offset, packet + at, length > 2 ? packet[at + 2] : 0);
        at += length;
    }
}

void RawKeyframes::on_header(std::int64_t offset, const std::uint8_t* header, std::uint8_t first_payload_byte) {
    const bool vvc = codec_ == RawCodec::vvc;
    if ((vvc ? vvc_unit::layer_of(header[0]) : hevc_unit::layer_of(header[0], header[1])) != 0) {
        return;  // ignore non-base enhancement layers
    }
    on_nal(offset, vvc ? vvc_unit::type_of(header[1]) : hevc_unit::type_of(header[0]), first_payload_byte);
}

void RawKeyframes::on_nal(std::int64_t offset, int type, std::uint8_t first_payload_byte) {
    if (codec_ == RawCodec::vvc) {
        if (type == vvc_unit::picture_header) {  // picture header starts a picture; slice type arrives next
            unit_ = unit_.value_or(offset);
            picture_header_ = true;
            return;
        }
        if (type <= vvc_unit::last_picture) {  // slice: starts a picture if preceded by PH or picture_header_in_slice_header_flag == 1
            if (picture_header_ || (first_payload_byte & 0x80) != 0) {
                on_picture(unit_.value_or(offset), type);
            }
            return;
        }
        if (type == vvc_unit::end_of_sequence || type == vvc_unit::end_of_bitstream) {
            after_end_of_sequence_ = true;
            return;
        }
        if (vvc_unit::starts_access_unit(type)) {
            unit_ = unit_.value_or(offset);
        }
        return;
    }
    if (type <= hevc_unit::last_picture) {  // slice segment: first_slice_segment_in_pic_flag (MSB) starts a picture
        if ((first_payload_byte & 0x80) != 0) {
            on_picture(unit_.value_or(offset), type);
        }
        return;
    }
    if (type == hevc_unit::end_of_sequence || type == hevc_unit::end_of_bitstream) {
        after_end_of_sequence_ = true;
        return;
    }
    if (hevc_unit::starts_access_unit(type)) {
        unit_ = unit_.value_or(offset);
    }
}

void RawKeyframes::on_picture(std::int64_t offset, int type) {
    unit_.reset();
    picture_header_ = false;
    const Kind kind = codec_ == RawCodec::vvc ? vvc_kind(type) : hevc_kind(type);
    if (kind == Kind::keyframe) {
        close_keyframe();
        if (!seen_keyframe_ && pictures_ > 0) {
            usable_ = false;  // leading frames before first keyframe are dropped by decoders, breaking frame counts
        }
        // Standard NoRaslOutputFlag: decoders drop RASL pictures at stream start, after EOS,
        // or at an HEVC BLA because their reference pictures are absent.
        const bool hevc_bla = codec_ == RawCodec::hevc && type >= hevc_unit::first_random_access &&
                              type < hevc_unit::first_idr;
        open_drops_rasl_ = !seen_keyframe_ || after_end_of_sequence_ || hevc_bla;
        after_end_of_sequence_ = false;
        seen_keyframe_ = true;
        open_offset_ = offset;
        open_before_ = pictures_;
        open_rasl_ = 0;
        open_radl_ = 0;
    } else if (open_offset_ && kind == Kind::rasl) {
        if (open_drops_rasl_) {
            return;  // dropped even during linear decode from start
        }
        ++open_rasl_;
    } else if (open_offset_ && kind == Kind::radl) {
        ++open_radl_;
    } else {
        close_keyframe();  // trailing picture: all leading pictures for this keyframe have been seen
    }
    ++pictures_;
}

void RawKeyframes::close_keyframe() {
    if (!open_offset_) {
        return;
    }
    // Only record keyframes that don't mix RASL and RADL (mixing both would create
    // a gap when RASL is dropped on seek; no known encoder emits both).
    if (open_rasl_ == 0 || open_radl_ == 0) {
        keyframes_.push_back({*open_offset_, open_before_ + open_rasl_});
    }
    open_offset_.reset();
}

std::optional<RawKeyframe> RawKeyframes::start_for(std::int64_t frame, const std::function<bool()>& stop) {
    const std::lock_guard lock(mutex_);
    const auto known = [&] { return !keyframes_.empty() && keyframes_.back().first_output > frame; };
    if (usable_ && !file_ended_ && !known()) {
        // Open transiently so Windows doesn't lock the file between scans; disable stdio
        // buffering because we read 4 MB blocks directly into buffer_ (~3x faster than ifstream).
        const std::unique_ptr<std::FILE, int (*)(std::FILE*)> file(platform::open_for_reading(path_, scanned_to_),
                                                                   &std::fclose);
        if (!file) {
            return std::nullopt;
        }
        std::setvbuf(file.get(), nullptr, _IONBF, 0);
        buffer_.resize(most_carried + block_size);
        bool stopped = false;
        while (usable_ && !known()) {
            if (stop()) {
                stopped = true;
                break;
            }
            if (!read_block(file.get())) {
                file_ended_ = true;
                close_keyframe();
                break;
            }
        }
        buffer_.resize(carried_);
        buffer_.shrink_to_fit();
        if (stopped) {
            return std::nullopt;
        }
    }
    if (!usable_) {
        return std::nullopt;
    }
    const auto after = std::upper_bound(keyframes_.begin(), keyframes_.end(), frame,
                                        [](std::int64_t number, const RawKeyframe& key) { return number < key.first_output; });
    if (after == keyframes_.begin()) {
        return std::nullopt;
    }
    return *std::prev(after);
}

void H264Keyframes::add_packet(std::int64_t offset, std::int64_t time, const std::vector<std::uint8_t>& annex_b) {
    // Check whether the packet contains a VCL slice, and whether it is an IDR slice.
    bool slice = false;
    bool idr = false;
    bitstream::for_each_nal_unit(annex_b, bitstream::NalCodec::h264, [&](const bitstream::NalUnit& unit) {
        idr = unit.type == h264_unit::idr_slice;
        slice = slice || idr || unit.type == h264_unit::slice;
        return !idr;
    });
    if (!slice) {
        return;
    }
    if (h264_opens_cleanly(annex_b)) {
        close_keyframe();
        if (pictures_ == 0 && !idr) {
            usable_ = false;  // non-IDR first frame drops leading pictures even on linear decode
        }
        open_offset_ = offset;
        open_time_ = time;
        open_before_ = pictures_;
        open_leading_ = 0;
        open_idr_ = idr;
        open_unclear_ = false;
    } else if (pictures_ == 0) {
        usable_ = false;  // frames before first keyframe are dropped by decoders
    } else if (open_offset_ && !open_idr_) {
        if (time < open_time_) {
            ++open_leading_;
        } else if (time == open_time_) {
            open_unclear_ = true;
        }
    }
    ++pictures_;
}

void H264Keyframes::close_keyframe() {
    if (open_offset_ && !open_unclear_) {
        keyframes_.push_back({*open_offset_, open_before_ + open_leading_});
    }
    open_offset_.reset();
}

}  // namespace vml
