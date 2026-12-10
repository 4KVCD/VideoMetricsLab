// A file's packets as the software decoder's library lists them for the app (nvf_list_packets): the part of
// decoder_abi.h that the app's public packet_listing.h needs, without that header's other names.
#pragma once

// One packet as `ffprobe -show_packets` gives it: its times in its stream's time base (FFmpeg's AV_NOPTS_VALUE
// where it has none), its place in the file (-1 where unknown), its size, its flags (AV_PKT_FLAG_KEY, _DISCARD,
// _CORRUPT: ffprobe's K, D and C), its stream and that stream's time base, and how many pieces of side data it
// carries (ffprobe lists them).
struct PacketFacts {
    long long pts = 0, dts = 0, duration = 0, pos = -1;
    int size = 0, flags = 0, stream_index = 0, time_base_num = 0, time_base_den = 1, side_data = 0;
};
static_assert(sizeof(PacketFacts) == 56, "PacketFacts");

// The streams an ffprobe packet listing lists: every stream (no -select_streams), `v:0` (the first video
// stream) or `V:0` (the first that is not an attached picture such as cover art).
enum class PacketStreams { all = 0, first_video = 1, first_video_not_picture = 2 };

// An ffprobe packet listing's options, as nvf_list_packets takes them.
struct PacketQuery {
    int size = sizeof(PacketQuery);  // a library and an app of other builds refuse each other
    PacketStreams streams = PacketStreams::all;
    int analysed = 1;           // 0: -probesize 32 -analyzeduration 0
    int export_film_grain = 1;  // -export_side_data film_grain
    // -read_intervals' one interval, as ffprobe's parse_read_interval keeps it: a start (microseconds), an end
    // in microseconds or, with end_is_packets, in packets, which with end_is_offset counts from the first
    // packet read
    int has_start = 0, has_end = 0, end_is_offset = 0, end_is_packets = 0;
    long long start = 0, end = 0;
};
static_assert(sizeof(PacketQuery) == 48, "PacketQuery");
