#include "vml/av2_stream.h"

#include <algorithm>
#include <array>
#include <cstring>
#include <map>
#include <mutex>
#include <numeric>
#include <string>

#include "vml/append.h"
#include "vml/platform/system.h"

#include "bitstream.h"
#include "matroska_ebml.h"

namespace vml::av2 {

namespace {

// IVF layout: 32-byte little-endian header ("DKIF", version, header_size, fourcc,
// width, height, tb_den, tb_num, frame_count, unused), followed by 12-byte frame
// headers (4-byte size, 8-byte PTS) + payload.
constexpr std::size_t ivf_header_bytes = 32;
constexpr std::size_t ivf_frame_header_bytes = 12;
// Sanity cap on unit size (1 GB) to reject corrupt length fields.
constexpr std::uint64_t largest_unit = 1ULL << 30;

std::uint32_t le32(const std::uint8_t* bytes) {
    return bytes[0] | (bytes[1] << 8) | (bytes[2] << 16) | (static_cast<std::uint32_t>(bytes[3]) << 24);
}

using bitstream::leb128;

ObuType type_of(std::uint8_t header) { return static_cast<ObuType>((header >> 2) & 0x1f); }

using namespace vml::matroska;  // EBML element IDs and readers (matroska_ebml.h)

// Matroska AV2 video track header metadata parsed before the first cluster.
struct MatroskaTrack {
    std::uint64_t number = 0;
    int width = 0;
    int height = 0;
    long long timecode_scale = mkv::default_timecode_scale;
    long long frame_duration_ns = 0;
    Colour colour;
    std::int64_t first_cluster = 0;
};

// Reads a track's Colour element; what is missing or malformed stays unspecified.
Colour track_colour(std::istream& in, std::int64_t end) {
    Colour colour;
    each_child(in, end, [&](const Element& field) {
        int* const code = field.id == mkv::primaries                  ? &colour.primaries
                          : field.id == mkv::transfer_characteristics ? &colour.transfer
                          : field.id == mkv::matrix_coefficients      ? &colour.matrix
                                                                      : nullptr;
        if (code != nullptr) {
            const std::uint64_t value = read_unsigned(in, field.size).value_or(Colour::unspecified);
            *code = value <= 255 ? static_cast<int>(value) : Colour::unspecified;
        } else if (field.id == mkv::colour_range) {
            constexpr std::uint64_t full = 2;  // 1 is limited; 0 and 3 state neither
            colour.full_range = read_unsigned(in, field.size) == full;
        }
        return true;
    });
    return colour;
}

// Parses a Matroska TrackEntry; returns metadata if it is an uncompressed/unstripped AV2 track.
std::optional<MatroskaTrack> av2_track_entry(std::istream& in, std::int64_t end) {
    MatroskaTrack track;
    std::string codec;
    bool encoded = false;
    const bool read = each_child(in, end, [&](const Element& element) {
        if (element.id == mkv::content_encodings) {
            encoded = true;
        } else if (element.id == mkv::track_number) {
            track.number = read_unsigned(in, element.size).value_or(0);
        } else if (element.id == mkv::default_duration) {
            track.frame_duration_ns = static_cast<long long>(read_unsigned(in, element.size).value_or(0));
        } else if (element.id == mkv::codec_id && element.size <= 64) {
            codec.resize(element.size);
            in.read(codec.data(), static_cast<std::streamsize>(element.size));
        } else if (element.id == mkv::video) {
            return each_child(in, end_of(in, element), [&](const Element& field) {
                if (field.id == mkv::pixel_width || field.id == mkv::pixel_height) {
                    const int value = static_cast<int>(read_unsigned(in, field.size).value_or(0));
                    (field.id == mkv::pixel_width ? track.width : track.height) = value;
                } else if (field.id == mkv::colour) {
                    track.colour = track_colour(in, end_of(in, field));
                }
                return true;
            });
        }
        return true;
    });
    // Strip trailing NUL padding from Matroska string elements.
    codec.erase(std::find(codec.begin(), codec.end(), '\0'), codec.end());
    return read && !encoded && codec == mkv::av2_codec && track.number > 0 ? std::optional(track) : std::nullopt;
}

// Finds the first AV2 track in a Matroska stream (assuming Info and Tracks
// precede the first Cluster, as standard muxers write them).
std::optional<MatroskaTrack> matroska_av2_track(std::istream& in) {
    const std::optional<Element> header = read_element(in);
    if (!header || header->id != mkv::ebml || header->size == mkv::unknown_size) {
        return std::nullopt;
    }
    in.seekg(end_of(in, *header));
    const std::optional<Element> segment = read_element(in);
    if (!segment || segment->id != mkv::segment) {
        return std::nullopt;
    }
    std::optional<MatroskaTrack> found;
    long long scale = mkv::default_timecode_scale;
    while (true) {
        const std::int64_t start = position(in);
        const std::optional<Element> element = read_element(in);
        if (!element) {
            return std::nullopt;
        }
        if (element->id == mkv::cluster) {
            if (found) {
                found->timecode_scale = scale;
                found->first_cluster = start;
            }
            return found;
        }
        if (element->size == mkv::unknown_size) {
            return std::nullopt;
        }
        const std::int64_t end = end_of(in, *element);
        bool read = true;
        if (element->id == mkv::info) {
            read = each_child(in, end, [&](const Element& field) {
                if (field.id == mkv::timecode_scale) {
                    scale = static_cast<long long>(read_unsigned(in, field.size).value_or(0));
                }
                return scale > 0;
            });
        } else if (element->id == mkv::tracks) {
            read = each_child(in, end, [&](const Element& entry) {
                if (entry.id == mkv::track_entry && !found) {
                    found = av2_track_entry(in, end_of(in, entry));
                }
                return true;
            });
            if (!found) {
                return std::nullopt;  // no AV2 track found; let FFmpeg handle this file
            }
        }
        in.clear();
        in.seekg(end);
        if (!read || !in) {
            return std::nullopt;
        }
    }
}

// Iterates whole LEB128-sized OBUs in `unit`, calling visit(begin, header, end),
// stopping at the first truncated/invalid OBU.
template <typename Visit>
void each_obu(std::span<const std::uint8_t> unit, Visit&& visit) {
    std::size_t at = 0;
    while (at < unit.size()) {
        const auto size = leb128(unit.subspan(at));
        if (!size || size->first == 0 || size->first > unit.size() - at - size->second) {
            return;
        }
        const std::size_t header = at + size->second;
        visit(at, header, header + size->first);
        at = header + size->first;
    }
}

// True for stateful OBU types that persist across frames (TemporalUnit::carried).
bool is_kept_setting(ObuType type) {
    return type == ObuType::film_grain || type == ObuType::quantization_matrix || type == ObuType::multi_frame_header;
}

bool is_reserved(ObuType type) { return type == ObuType::reserved || static_cast<int>(type) >= 26; }

// True for the OBUs a stream may have between its first temporal delimiter and its sequence header.
bool precedes_sequence_header(ObuType type) {
    return type == ObuType::layer_configuration || type == ObuType::atlas_segment ||
           type == ObuType::operating_points || type == ObuType::multi_stream;
}

// True if `start`, the first bytes of a file, is a Section 5 stream: a header-only temporal delimiter, then a
// sequence header, with only the OBUs that may precede it in between (so that raw YUV is not taken for AV2).
bool starts_as_section5(std::span<const std::uint8_t> start) {
    for (std::size_t at = 0; at < start.size();) {
        const auto size = leb128(start.subspan(at));
        if (!size || size->first == 0 || at + size->second >= start.size()) {
            return false;
        }
        const std::uint8_t header = start[at + size->second];
        const ObuType type = type_of(header);
        if (at == 0) {
            const std::size_t header_bytes = (header & 0x80) ? 2 : 1;
            if (type != ObuType::temporal_delimiter || size->first != header_bytes) {
                return false;
            }
        } else if (type == ObuType::sequence_header) {
            return true;
        } else if (!precedes_sequence_header(type) || size->first > start.size() - at - size->second) {
            return false;
        }
        at += size->second + size->first;
    }
    return false;
}

// MSB-first bit reader for AV2 OBU header syntax (`f(n)` and `uvlc()`).
class BitReader {
public:
    explicit BitReader(std::span<const std::uint8_t> bytes) : bytes_(bytes) {}

    // Reads `count` bits (<=32), or returns nullopt on overrun.
    std::optional<std::uint32_t> bits(int count) {
        std::uint32_t value = 0;
        for (int i = 0; i < count; i++, at_++) {
            if (at_ / 8 >= bytes_.size()) {
                return std::nullopt;
            }
            value = value << 1 | ((bytes_[at_ / 8] >> (7 - at_ % 8)) & 1);
        }
        return value;
    }

    // Reads an AV2 uvlc(): N zero bits, a 1 bit, then N value bits.
    std::optional<std::uint32_t> uvlc() {
        int zeros = 0;
        while (true) {
            const std::optional<std::uint32_t> bit = bits(1);
            if (!bit || zeros == 32) {
                return std::nullopt;
            }
            if (*bit) {
                break;
            }
            zeros++;
        }
        const std::optional<std::uint32_t> rest = bits(zeros);
        return rest ? std::optional(static_cast<std::uint32_t>((1ULL << zeros) - 1 + *rest)) : std::nullopt;
    }

private:
    std::span<const std::uint8_t> bytes_;
    std::size_t at_ = 0;
};

// Returns the bitmask of slots updated by a stateful OBU payload (8 for film grain,
// 15 for quantization matrix with 0 meaning all, or multi-frame header ID 1..15), or 0 if truncated.
std::uint32_t slots_of(ObuType type, std::span<const std::uint8_t> payload) {
    BitReader read(payload);
    switch (type) {
        case ObuType::film_grain:
            return read.bits(8).value_or(0);
        case ObuType::quantization_matrix: {
            constexpr std::uint32_t every_slot = (1U << 15) - 1;
            const std::optional<std::uint32_t> map = read.bits(15);
            return !map ? 0 : *map == 0 ? every_slot : *map;
        }
        case ObuType::multi_frame_header: {
            const std::optional<std::uint32_t> sequence_header_id = read.uvlc();
            const std::optional<std::uint32_t> id_minus_1 = read.uvlc();
            return sequence_header_id && id_minus_1 && *id_minus_1 < 15 ? 1U << (*id_minus_1 + 1) : 0;
        }
        default:
            return 0;
    }
}

// Invokes visit(type, slots, obu) for each stateful setting OBU in `unit`.
template <typename Visit>
void each_kept_setting(std::span<const std::uint8_t> unit, Visit&& visit) {
    each_obu(unit, [&](std::size_t begin, std::size_t header, std::size_t end) {
        const ObuType type = type_of(unit[header]);
        // Skip header byte plus optional extension byte (when MSB is set).
        const std::size_t payload = header + 1 + (unit[header] >> 7);
        if (!is_kept_setting(type) || payload > end) {
            return;
        }
        if (const std::uint32_t slots = slots_of(type, unit.subspan(payload, end - payload)); slots != 0) {
            visit(type, slots, unit.subspan(begin, end - begin));
        }
    });
}

// Tracks active stateful setting OBUs in decode order to build
// TemporalUnit::carried for closed-loop keyframes.
class KeptSettings {
public:
    // Builds the concatenated setting OBUs that must be injected when seeking
    // to closed-loop keyframe `unit` (excluding slots overwritten by `unit` itself).
    std::shared_ptr<const std::vector<std::uint8_t>> carried_into(std::span<const std::uint8_t> unit) {
        std::vector<std::pair<ObuType, std::uint32_t>> sent_again;
        each_kept_setting(unit, [&](ObuType type, std::uint32_t slots, std::span<const std::uint8_t>) {
            sent_again.emplace_back(type, slots);
        });
        std::vector<std::uint8_t> carried;
        for (const Setting& setting : settings_) {
            const bool overlaps = std::ranges::any_of(sent_again, [&](const auto& again) {
                return again.first == setting.type && (again.second & setting.slots) != 0;
            });
            if (setting.live == setting.slots && !overlaps) {
                carried.insert(carried.end(), setting.obu.begin(), setting.obu.end());
            }
        }
        if (carried.empty()) {
            return nullptr;
        }
        if (!last_ || *last_ != carried) {
            last_ = std::make_shared<const std::vector<std::uint8_t>>(std::move(carried));
        }
        return last_;
    }

    // Records setting OBUs from `unit`, superseding overwritten slots.
    void add(std::span<const std::uint8_t> unit) {
        each_kept_setting(unit, [&](ObuType type, std::uint32_t slots, std::span<const std::uint8_t> obu) {
            for (Setting& setting : settings_) {
                if (setting.type == type) {
                    setting.live &= ~slots;
                }
            }
            std::erase_if(settings_, [](const Setting& setting) { return setting.live == 0; });
            settings_.push_back({type, slots, slots, {obu.begin(), obu.end()}});
        });
    }

private:
    struct Setting {
        ObuType type;
        std::uint32_t slots;  // slots originally set by this OBU
        std::uint32_t live;   // slots not yet overwritten (entry dropped when 0)
        std::vector<std::uint8_t> obu;
    };
    // Active setting OBUs in decode order (bounded by total slots: 8 + 15 + 15).
    std::vector<Setting> settings_;
    // Deduplicated buffer shared across consecutive keyframes with identical carried settings.
    std::shared_ptr<const std::vector<std::uint8_t>> last_;
};

// Inserts carried `settings` OBUs into `unit` right after its sequence header
// (or temporal delimiter if no sequence header is present).
void put_in(std::vector<std::uint8_t>& unit, const std::vector<std::uint8_t>& settings) {
    std::size_t at = 0;
    each_obu(unit, [&](std::size_t, std::size_t header, std::size_t end) {
        const ObuType type = type_of(unit[header]);
        if (type == ObuType::sequence_header || (type == ObuType::temporal_delimiter && at == 0)) {
            at = end;
        }
    });
    unit.insert(unit.begin() + static_cast<std::ptrdiff_t>(at), settings.begin(), settings.end());
}

}  // namespace

UnitKind kind_of(std::span<const std::uint8_t> unit) {
    UnitKind kind;
    each_obu(unit, [&](std::size_t, std::size_t header, std::size_t) {
        switch (type_of(unit[header])) {
            case ObuType::closed_loop_key:
                kind.closed_key = true;
                break;
            case ObuType::open_loop_key:
                kind.open_key = true;
                break;
            case ObuType::leading_tile_group:
            case ObuType::leading_sef:
            case ObuType::leading_tip:
                kind.leading = true;
                break;
            default:
                break;
        }
    });
    return kind;
}

std::optional<Container> container_of(const std::filesystem::path& path) {
    std::ifstream file(path, std::ios::binary);
    std::array<std::uint8_t, 512> start{};
    file.read(reinterpret_cast<char*>(start.data()), start.size());
    const std::size_t got = static_cast<std::size_t>(file.gcount());
    if (got >= 12 && std::memcmp(start.data(), "DKIF", 4) == 0) {
        return std::memcmp(start.data() + 8, "AV02", 4) == 0 ? std::optional(Container::ivf) : std::nullopt;
    }
    if (got >= 4 && std::memcmp(start.data(), "\x1A\x45\xDF\xA3", 4) == 0) {
        // Matroska/WebM: treat as AV2 only if it contains an AV2 video track.
        file.clear();
        file.seekg(0);
        return matroska_av2_track(file) ? std::optional(Container::matroska) : std::nullopt;
    }
    return starts_as_section5(std::span(start).first(got)) ? std::optional(Container::section5) : std::nullopt;
}

Reader::Reader(const std::filesystem::path& path, Payloads payloads)
    : file_(path, std::ios::binary), payloads_(payloads) {
    const std::optional<Container> container = container_of(path);
    std::error_code error;
    file_size_ = std::filesystem::file_size(path, error);
    if (!file_ || !container || error) {
        throw Av2StreamError("not an AV2 IVF, Matroska or OBU stream");
    }
    container_ = *container;
    if (container_ == Container::ivf) {
        std::array<std::uint8_t, ivf_header_bytes> header{};
        file_.read(reinterpret_cast<char*>(header.data()), header.size());
        const std::uint32_t header_size = header[6] | (header[7] << 8);
        if (file_.gcount() != static_cast<std::streamsize>(header.size()) || header_size < ivf_header_bytes) {
            throw Av2StreamError("its IVF header is cut short");
        }
        width_ = header[12] | (header[13] << 8);
        height_ = header[14] | (header[15] << 8);
        const std::uint32_t denominator = le32(header.data() + 16);
        const std::uint32_t numerator = le32(header.data() + 20);
        if (denominator > 0 && numerator > 0) {
            time_base_ = {numerator, denominator};
        }
        file_.seekg(header_size);
    } else if (container_ == Container::matroska) {
        const std::optional<MatroskaTrack> track = matroska_av2_track(file_);
        if (!track) {
            throw Av2StreamError("its Matroska headers could not be read");
        }
        track_ = track->number;
        frame_duration_ns_ = track->frame_duration_ns;
        colour_ = track->colour;
        width_ = track->width;
        height_ = track->height;
        // Convert Matroska timecode scale (ns/tick) to a reduced rational time base.
        const long long divisor = std::gcd(track->timecode_scale, 1'000'000'000LL);
        time_base_ = {track->timecode_scale / divisor, 1'000'000'000LL / divisor};
        file_.clear();
        file_.seekg(track->first_cluster);
    }
}

std::optional<TemporalUnit> Reader::next() {
    if (ended_) {
        return std::nullopt;
    }
    std::optional<TemporalUnit> unit = container_ == Container::section5 ? next_section5() : next_framed();
    if (!unit) {
        ended_ = true;
    } else if (carried_) {
        put_in(unit->data, *carried_);
    }
    carried_.reset();
    return unit;
}

namespace {

// Finds the end offset of the temporal unit starting at `from` (at the next
// temporal delimiter or end of `bytes`). Reserved OBUs before a delimiter belong
// to its unit where no unit precedes them.
std::size_t unit_end(const std::vector<std::uint8_t>& bytes, std::size_t from) {
    std::size_t at = from;
    bool begun = false;
    while (at < bytes.size()) {
        const auto size = leb128(std::span(bytes).subspan(at));
        if (!size || size->first == 0 || size->first > bytes.size() - at - size->second) {
            return bytes.size();  // truncated/corrupt: consume remaining bytes as one unit
        }
        const ObuType type = type_of(bytes[at + size->second]);
        if (begun && type == ObuType::temporal_delimiter) {
            return at;
        }
        begun = begun || !is_reserved(type);
        at += size->second + size->first;
    }
    return bytes.size();
}

}  // namespace

bool Reader::read_ivf_frame() {
    std::array<std::uint8_t, ivf_frame_header_bytes> header{};
    std::uint32_t size = 0;
    while (size == 0) {  // a record without data holds no picture
        frame_offset_ = static_cast<std::int64_t>(file_.tellg());
        file_.read(reinterpret_cast<char*>(header.data()), header.size());
        if (file_.gcount() != static_cast<std::streamsize>(header.size())) {
            return false;
        }
        size = le32(header.data());
    }
    if (size > largest_unit) {
        return false;
    }
    frame_pts_ = static_cast<long long>(le32(header.data() + 4)) | (static_cast<long long>(le32(header.data() + 8)) << 32);
    frame_at_ = 0;
    frame_units_ = 0;
    // Truncated payload ends the stream cleanly at the previous frame.
    return read_payload(size, frame_);
}

bool Reader::read_payload(std::uint64_t size, std::vector<std::uint8_t>& into) {
    const std::int64_t end = position(file_) + static_cast<std::int64_t>(size);
    if (!file_ || end > static_cast<std::int64_t>(file_size_)) {
        return false;
    }
    if (payloads_ == Payloads::read) {
        into.resize(size);
        file_.read(reinterpret_cast<char*>(into.data()), static_cast<std::streamsize>(size));
        return file_.gcount() == static_cast<std::streamsize>(size);
    }
    // Payloads::skipped mode: keep stateful setting OBUs intact and replace all
    // other OBUs with 1-byte header-only stubs to skip reading picture data.
    into.clear();
    while (position(file_) < end) {
        std::array<std::uint8_t, 8> field{};
        std::size_t length = 0;
        while (length < field.size()) {
            const int byte = file_.get();
            if (byte == std::char_traits<char>::eof()) {
                return false;
            }
            field[length++] = static_cast<std::uint8_t>(byte);
            if (!(byte & 0x80)) {
                break;
            }
        }
        const auto obu_size = leb128(std::span(field).first(length));
        const std::int64_t payload = position(file_);
        if (!obu_size || obu_size->first == 0 || payload + static_cast<std::int64_t>(obu_size->first) > end) {
            break;
        }
        const auto header = static_cast<std::uint8_t>(file_.get());
        if (is_kept_setting(type_of(header))) {
            const std::size_t begin = into.size();
            into.insert(into.end(), field.begin(), field.begin() + static_cast<std::ptrdiff_t>(length));
            into.push_back(header);
            const std::size_t rest = into.size();
            const auto payload_size = static_cast<std::streamsize>(obu_size->first - 1);
            into.resize(rest + obu_size->first - 1);
            file_.read(reinterpret_cast<char*>(into.data() + rest), payload_size);
            if (file_.gcount() != payload_size) {
                into.resize(begin);  // truncated at EOF: discard incomplete setting OBU
                return false;
            }
        } else {
            into.push_back(1);
            into.push_back(header);
        }
        file_.seekg(payload + static_cast<std::int64_t>(obu_size->first));
    }
    file_.clear();
    file_.seekg(end);
    return static_cast<bool>(file_);
}

// Scans Matroska elements flatly (entering Clusters/BlockGroups without needing
// cluster sizes, skipping non-AV2 tracks) so seeks can jump to any block.
// Laced blocks (unused by avmenc) or corrupt elements end reading.
bool Reader::read_matroska_block() {
    while (true) {
        const std::int64_t start = position(file_);
        const std::optional<Element> element = read_element(file_);
        if (!element || element->id == mkv::segment || element->id == mkv::ebml) {
            return false;  // EOF or next segment
        }
        if (element->id == mkv::cluster || element->id == mkv::block_group) {
            continue;
        }
        if (element->size == mkv::unknown_size) {
            return false;
        }
        if (element->id == mkv::timecode) {
            const std::optional<std::uint64_t> time = read_unsigned(file_, element->size);
            if (!time) {
                return false;
            }
            cluster_time_ = static_cast<long long>(*time);
            continue;
        }
        if (element->id != mkv::simple_block && element->id != mkv::block) {
            file_.seekg(end_of(file_, *element));
            if (!file_) {
                return false;
            }
            continue;
        }
        const std::int64_t end = end_of(file_, *element);
        if (element->size > largest_unit || end > static_cast<std::int64_t>(file_size_)) {
            return false;  // corrupt or truncated block
        }
        // Matroska block header: VINT track number, signed 16-bit relative timecode, flags byte (bits 1..2 = lacing).
        const std::optional<std::uint64_t> track = ebml_number(
            [this] {
                const int byte = file_.get();
                return byte == std::char_traits<char>::eof() ? -1 : byte;
            },
            false, 8);
        std::array<std::uint8_t, 3> fields{};
        file_.read(reinterpret_cast<char*>(fields.data()), fields.size());
        if (!track || !file_ || position(file_) > end) {
            return false;
        }
        if (*track != track_) {
            file_.seekg(end);
            continue;  // non-AV2 track (e.g. audio)
        }
        const long long relative = static_cast<std::int16_t>((fields[0] << 8) | fields[1]);
        if ((fields[2] & 0x06) != 0) {
            return false;
        }
        if (sought_time_) {
            // Reconstruct cluster timebase after seeking directly to a block.
            cluster_time_ = *sought_time_ - relative;
            sought_time_.reset();
        }
        if (!read_payload(static_cast<std::uint64_t>(end - position(file_)), frame_)) {
            return false;
        }
        frame_pts_ = cluster_time_ + relative;
        frame_offset_ = start;
        frame_at_ = 0;
        frame_units_ = 0;
        if (!frame_.empty()) {
            return true;
        }
    }
}

std::optional<TemporalUnit> Reader::next_framed() {
    if (frame_at_ >= frame_.size()) {
        frame_.clear();
        if (!read_frame()) {
            frame_.clear();
            return std::nullopt;
        }
    }
    TemporalUnit unit;
    const std::size_t end = unit_end(frame_, frame_at_);
    unit.data.assign(frame_.begin() + static_cast<std::ptrdiff_t>(frame_at_),
                     frame_.begin() + static_cast<std::ptrdiff_t>(end));
    unit.number = units_read_++;
    unit.container_pts = frame_pts_;
    unit.offset = frame_offset_;
    unit.index = frame_units_++;
    unit.kind = kind_of(unit.data);
    frame_at_ = end;
    return unit;
}

void Reader::seek(const TemporalUnit& unit) {
    ended_ = false;
    carried_ = unit.carried;
    sought_time_.reset();
    file_.clear();
    file_.seekg(unit.offset);
    units_read_ = unit.number - unit.index;
    if (container_ != Container::section5) {
        frame_.clear();
        frame_at_ = 0;
        if (container_ == Container::matroska) {
            sought_time_ = unit.container_pts;
        }
        if (!read_frame()) {
            frame_.clear();
            return;
        }
        // Skip earlier temporal units in the same container frame while keeping unit indices aligned.
        for (int skipped = 0; skipped < unit.index && frame_at_ < frame_.size(); skipped++) {
            frame_at_ = unit_end(frame_, frame_at_);
            frame_units_++;
            units_read_++;
        }
    } else {
        pending_.clear();
    }
}

Reader::ObuRead Reader::read_obu(std::vector<std::uint8_t>& obu) {
    obu.clear();
    // Read LEB128 size prefix (up to 8 bytes).
    for (int i = 0; i < 8; i++) {
        const int byte = file_.get();
        if (byte == std::char_traits<char>::eof()) {
            return obu.empty() ? ObuRead::ended : ObuRead::cut;
        }
        obu.push_back(static_cast<std::uint8_t>(byte));
        if (!(byte & 0x80)) {
            break;
        }
    }
    const auto size = leb128(obu);
    if (!size || size->first == 0 || size->first > largest_unit) {
        return ObuRead::ended;
    }
    const std::size_t field = obu.size();
    if (payloads_ == Payloads::skipped && !is_kept_setting(type_of(static_cast<std::uint8_t>(file_.peek())))) {
        // Payloads::skipped: retain only a 1-byte header stub and seek past the payload.
        const std::int64_t next = position(file_) + static_cast<std::int64_t>(size->first);
        obu = {1, static_cast<std::uint8_t>(file_.get())};
        file_.seekg(next);
        return file_ && next <= static_cast<std::int64_t>(file_size_) ? ObuRead::whole : ObuRead::cut;
    }
    obu.resize(field + size->first);
    file_.read(reinterpret_cast<char*>(obu.data() + field), static_cast<std::streamsize>(size->first));
    return file_.gcount() == static_cast<std::streamsize>(size->first) ? ObuRead::whole : ObuRead::cut;
}

std::optional<TemporalUnit> Reader::next_section5() {
    TemporalUnit unit;
    std::vector<std::uint8_t> obu;
    if (pending_.empty()) {
        pending_offset_ = static_cast<std::int64_t>(file_.tellg());
        if (read_obu(obu) != ObuRead::whole) {
            return std::nullopt;
        }
        pending_ = std::move(obu);
    }
    unit.offset = pending_offset_;
    unit.data = std::move(pending_);
    pending_.clear();
    const std::size_t delimiter_bytes = unit.data.size();
    // Accumulate OBUs until the next temporal delimiter (or EOF/corruption).
    while (true) {
        const std::int64_t at = position(file_);
        const ObuRead result = read_obu(obu);
        if (result != ObuRead::whole) {
            if (result == ObuRead::cut || unit.data.size() == delimiter_bytes) {
                return std::nullopt;  // the file was cut inside this unit, which gives no whole picture
            }
            ended_ = true;
            break;
        }
        const std::size_t header = leb128(obu)->second;
        if (type_of(obu[header]) == ObuType::temporal_delimiter) {
            pending_ = std::move(obu);
            pending_offset_ = at;
            break;
        }
        append(unit.data, obu);
    }
    unit.number = units_read_++;
    unit.container_pts = unit.number;
    unit.kind = kind_of(unit.data);
    return unit;
}

std::shared_ptr<const std::vector<TemporalUnit>> closed_keyframes(const std::filesystem::path& path) {
    const std::string key = platform::file_key(path);
    static std::mutex mutex;
    static std::map<std::string, std::shared_ptr<const std::vector<TemporalUnit>>> scanned;
    {
        const std::lock_guard lock(mutex);
        if (const auto found = scanned.find(key); found != scanned.end()) {
            return found->second;
        }
    }
    // Scan outside the cache mutex so concurrent scans of other files aren't blocked.
    auto keyframes = std::make_shared<std::vector<TemporalUnit>>();
    Reader scan(path, Payloads::skipped);
    KeptSettings settings;
    while (std::optional<TemporalUnit> unit = scan.next()) {
        if (unit->kind.closed_key) {
            unit->carried = settings.carried_into(unit->data);
        }
        // Ignore leading-picture settings: AOM drops them at the next non-leading picture.
        if (!unit->kind.leading) {
            settings.add(unit->data);
        }
        if (unit->kind.closed_key) {
            keyframes->push_back(std::move(*unit));
        }
    }
    const std::lock_guard lock(mutex);
    return scanned.emplace(key, std::move(keyframes)).first->second;
}

}  // namespace vml::av2
