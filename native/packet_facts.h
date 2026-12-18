// Packet-listing structs shared between `native/software_frames` (`nvf_list_packets`) and `cpp/core`'s `packet_listing.h`.
#pragma once

// Per-packet metadata matching `ffprobe -show_packets` (`pts`/`dts`/`duration` in stream time base,
// `pos` byte offset or -1, `flags` = K/D/C bitmask, stream index/time base, and side-data element count).
struct PacketFacts {
    long long pts = 0, dts = 0, duration = 0, pos = -1;
    int size = 0, flags = 0, stream_index = 0, time_base_num = 0, time_base_den = 1, side_data = 0;
};
static_assert(sizeof(PacketFacts) == 56, "PacketFacts");

// Stream selection mode matching ffprobe's `-select_streams` (all streams, `v:0`, or `V:0`).
enum class PacketStreams { all = 0, first_video = 1, first_video_not_picture = 2 };

// Query options passed to `nvf_list_packets`.
struct PacketQuery {
    int size = sizeof(PacketQuery);  // Struct-size guard against mismatched DLL/app builds.
    PacketStreams streams = PacketStreams::all;
    int analysed = 1;           // 0 passes `-probesize 32 -analyzeduration 0`.
    int export_film_grain = 1;  // Non-zero passes `-export_side_data film_grain`.
    // Optional `-read_intervals` window: `start` (us) and `end` (us, or packet count if `end_is_packets`),
    // relative to the first packet when `end_is_offset` is set.
    int has_start = 0, has_end = 0, end_is_offset = 0, end_is_packets = 0;
    long long start = 0, end = 0;
};
static_assert(sizeof(PacketQuery) == 48, "PacketQuery");
