// Native AV2 container and OBU stream reader (FFmpeg 9 lacks AV2 demuxing/decoding).
// Supports WebM/Matroska ("V_AV2"), IVF ("AV02"), and raw Section 5 OBU streams,
// splitting multi-unit container frames into individual numbered temporal units
// in decode order with seek support and carried decoder state OBUs.
#pragma once

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <vector>

#include "vml/frame_sync.h"

namespace vml::av2 {

// AV2 OBU types inspected by this reader.
enum class ObuType : int {
    reserved = 0,  // as are 26 to 31
    sequence_header = 1,
    temporal_delimiter = 2,
    multi_frame_header = 3,    // carried state OBU (TemporalUnit::carried)
    closed_loop_key = 4,       // random-access keyframe
    open_loop_key = 5,         // open-GOP keyframe (leading frames depend on prior frames)
    leading_tile_group = 6,
    leading_sef = 11,
    leading_tip = 13,
    layer_configuration = 16,
    atlas_segment = 17,
    operating_points = 18,
    multi_stream = 20,         // multi-stream decoder operation
    quantization_matrix = 22,  // carried state OBU
    film_grain = 23,           // carried state OBU (film grain models)
};

// Classification of a temporal unit's keyframe/leading OBUs.
struct UnitKind {
    bool closed_key = false;
    bool open_key = false;
    bool leading = false;
};

// Scans complete OBUs in `unit` (stopping at any truncated OBU) to classify it.
UnitKind kind_of(std::span<const std::uint8_t> unit);

// Thrown when a file is not a supported AV2 stream or is corrupt before its first unit.
class Av2StreamError : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

enum class Container { ivf, matroska, section5 };

// H.273 colour codes; 2 is unspecified, and limited range is the default.
struct Colour {
    static constexpr int unspecified = 2;
    int primaries = unspecified;
    int transfer = unspecified;
    int matrix = unspecified;
    bool full_range = false;
    bool operator==(const Colour&) const = default;
};

// Sniffs the container format from the file's header bytes, or nullopt if not AV2.
std::optional<Container> container_of(const std::filesystem::path& path);

struct TemporalUnit {
    std::vector<std::uint8_t> data;
    // 0-based decode-order index (display order is resolved by av2/display_order.h).
    long long number = 0;
    // Enclosing IVF/Matroska timestamp in `time_base()` units (or unit index for Section 5).
    long long container_pts = 0;
    UnitKind kind;
    // Seek target: byte offset of the IVF frame / Matroska block / Section 5 OBU,
    // plus sub-unit index within that frame (0 for Section 5).
    std::int64_t offset = 0;
    int index = 0;
    // Persistent state OBUs (film grain models, quantization matrices, multi-frame
    // headers) from earlier units needed when starting decode at this closed-loop
    // keyframe via Reader::seek(). Only includes OBUs that last updated all slots
    // (partial updates cannot be safely re-injected without slot conflicts).
    std::shared_ptr<const std::vector<std::uint8_t>> carried;
};

// Controls whether Reader loads full OBU payloads or skips picture payloads
// (keeping headers and small carried-state OBUs for fast keyframe scanning).
enum class Payloads { read, skipped };

// Sequential and seekable reader of AV2 temporal units.
class Reader {
public:
    // Throws Av2StreamError if `path` is not a supported AV2 container.
    explicit Reader(const std::filesystem::path& path, Payloads payloads = Payloads::read);

    Container container() const { return container_; }
    // Container-reported dimensions and time base (0x0 and 1/1 for Section 5).
    int width() const { return width_; }
    int height() const { return height_; }
    Rational time_base() const { return time_base_; }
    // What a Matroska track states beside the stream: its frames' duration in ns (0: not stated) and its colour.
    long long frame_duration_ns() const { return frame_duration_ns_; }
    const Colour& colour() const { return colour_; }

    // Returns the next temporal unit, or nullopt at EOF or corruption (until seek()).
    std::optional<TemporalUnit> next();

    // Seeks to `unit` (injecting any `unit.carried` OBUs after its sequence header).
    void seek(const TemporalUnit& unit);

private:
    std::optional<TemporalUnit> next_framed();
    std::optional<TemporalUnit> next_section5();
    bool read_frame() { return container_ == Container::ivf ? read_ivf_frame() : read_matroska_block(); }
    bool read_ivf_frame();
    bool read_matroska_block();
    // Reads `size` bytes of OBUs (or headers only under Payloads::skipped); false on EOF.
    bool read_payload(std::uint64_t size, std::vector<std::uint8_t>& into);
    enum class ObuRead {
        whole,
        ended,  // the end of the file, or bytes that are no OBU
        cut,    // the file ends inside this OBU
    };
    // Reads one Section 5 OBU (including its LEB128 size prefix).
    ObuRead read_obu(std::vector<std::uint8_t>& obu);

    std::ifstream file_;
    std::uint64_t file_size_ = 0;
    Payloads payloads_ = Payloads::read;
    bool ended_ = false;  // true after EOF or parse error until seek()
    Container container_ = Container::ivf;
    int width_ = 0;
    int height_ = 0;
    Rational time_base_{1, 1};
    long long frame_duration_ns_ = 0;
    Colour colour_;
    long long units_read_ = 0;
    // Matroska track number, active cluster timestamp, and seek-restored block timestamp.
    std::uint64_t track_ = 0;
    long long cluster_time_ = 0;
    std::optional<long long> sought_time_;
    // Current IVF frame / Matroska block buffer and sub-unit split cursor.
    std::vector<std::uint8_t> frame_;
    long long frame_pts_ = 0;
    std::int64_t frame_offset_ = 0;
    std::size_t frame_at_ = 0;
    int frame_units_ = 0;
    // Section 5 lookahead OBU starting the next temporal unit.
    std::vector<std::uint8_t> pending_;
    std::int64_t pending_offset_ = 0;
    // Carried state OBUs to inject on the next unit returned after seek().
    std::shared_ptr<const std::vector<std::uint8_t>> carried_;
};

// Scans and caches all closed-loop keyframes (with carried state OBUs) for `path`
// in decode order, keyed by (path, size, mtime) for the process lifetime.
// Throws Av2StreamError if `path` is not AV2.
std::shared_ptr<const std::vector<TemporalUnit>> closed_keyframes(const std::filesystem::path& path);

}  // namespace vml::av2
