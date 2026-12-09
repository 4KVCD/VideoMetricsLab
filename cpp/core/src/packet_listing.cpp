#include "vml/packet_listing.h"

#include <array>
#include <charconv>
#include <cstdint>

#include "vml/app_log.h"
#include "vml/platform/system.h"

namespace vml {

namespace {

// ffprobe's -show_entries packet names, in the order show_packet prints
// them, and the bits PacketListing::entries keeps for them.
constexpr std::array<std::string_view, 10> packet_entries{
    "stream_index", "pts", "pts_time", "dts", "dts_time", "duration", "duration_time", "size", "pos", "flags"};

// Which of packet_entries `entries` names (bit i: packet_entries[i]);
// nothing for a name the app does not write.
std::optional<unsigned> entry_bits(const std::vector<std::string>& entries) {
    unsigned bits = 0;
    for (const std::string& entry : entries) {
        unsigned bit = 0;
        while (bit < packet_entries.size() && packet_entries[bit] != entry) {
            ++bit;
        }
        if (bit == packet_entries.size()) {
            return std::nullopt;
        }
        bits |= 1U << bit;
    }
    return bits == 0 ? std::nullopt : std::optional(bits);
}

// Seconds as av_parse_time reads a duration the app writes ("53",
// "2.042"): whole seconds and up to 6 decimals, further ones dropped, in
// microseconds. Nothing for anything else (a sign, minutes, units).
std::optional<long long> microseconds(std::string_view text) {
    long long whole = 0;
    const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), whole);
    if (error != std::errc() || end == text.data() || whole < 0 || whole > INT64_MAX / 1'000'000) {
        return std::nullopt;
    }
    std::string_view rest(end, static_cast<std::size_t>(text.data() + text.size() - end));
    long long fraction = 0;
    if (!rest.empty()) {
        if (rest.front() != '.') {
            return std::nullopt;
        }
        rest.remove_prefix(1);
        long long digit_value = 100'000;
        for (const char c : rest) {
            if (c < '0' || c > '9') {
                return std::nullopt;
            }
            fraction += digit_value * (c - '0');
            digit_value /= 10;
        }
    }
    return whole * 1'000'000 + fraction;
}

// A time as print_time prints it: `ts` in the stream's time base, as "%f"
// gives av_q2d(time base) * ts in the C locale; N/A for none, and for a
// duration of 0.
void append_time(std::string& line, long long ts, const PacketFacts& packet, bool is_duration) {
    if ((!is_duration && ts == no_timestamp) || (is_duration && ts == 0)) {
        line += "N/A";
        return;
    }
    const double seconds = (static_cast<double>(packet.time_base_num) / static_cast<double>(packet.time_base_den)) *
                           static_cast<double>(ts);
    std::array<char, 512> text{};  // room for any double's 6 decimals
    const std::to_chars_result written =
        std::to_chars(text.data(), text.data() + text.size(), seconds, std::chars_format::fixed, 6);
    line.append(text.data(), written.ptr);
}

// A timestamp as print_ts prints it: N/A for none, and for a duration of 0.
void append_timestamp(std::string& line, long long ts, bool is_duration) {
    if ((!is_duration && ts == no_timestamp) || (is_duration && ts == 0)) {
        line += "N/A";
    } else {
        line += std::to_string(ts);
    }
}

}  // namespace

std::optional<PacketQuery> packet_query(const PacketListing& listing) {
    if (!entry_bits(listing.entries)) {
        return std::nullopt;
    }
    PacketQuery query;
    query.streams = static_cast<int>(listing.streams);
    query.analysed = listing.analysed ? 1 : 0;
    query.export_film_grain = listing.film_grain_option ? 1 : 0;
    if (listing.read_intervals.empty()) {
        return query;
    }
    // parse_read_interval: "[START]%[+][#]END" (a start with '+' is not
    // written by the app)
    const std::string_view interval = listing.read_intervals;
    const std::size_t split = interval.find('%');
    if (split == std::string_view::npos) {
        return std::nullopt;
    }
    if (split > 0) {
        const std::optional<long long> start = microseconds(interval.substr(0, split));
        if (!start) {
            return std::nullopt;
        }
        query.has_start = 1;
        query.start = *start;
    }
    std::string_view end = interval.substr(split + 1);
    if (end.empty()) {
        return std::nullopt;
    }
    query.has_end = 1;
    if (end.front() == '+') {
        query.end_is_offset = 1;
        end.remove_prefix(1);
        if (!end.empty() && end.front() == '#') {
            end.remove_prefix(1);
            long long packets = 0;
            const auto [last, error] = std::from_chars(end.data(), end.data() + end.size(), packets);
            if (error != std::errc() || last != end.data() + end.size() || packets < 0) {
                return std::nullopt;
            }
            query.end_is_packets = 1;
            query.end = packets;
            return query;
        }
    }
    const std::optional<long long> time = microseconds(end);
    if (!time) {
        return std::nullopt;
    }
    query.end = *time;
    return query;
}

namespace {

// packet_line, its entries given as entry_bits gives them.
const std::string& write_line(const PacketFacts& packet, unsigned bits, bool compact, std::string& line) {
    line.clear();
    for (std::size_t i = 0; i < packet_entries.size(); i++) {
        if ((bits & (1U << i)) == 0) {
            continue;
        }
        if (!line.empty()) {
            line += compact ? '|' : ',';
        }
        if (compact) {
            line += packet_entries[i];
            line += '=';
        }
        switch (i) {
        case 0: line += std::to_string(packet.stream_index); break;
        case 1: append_timestamp(line, packet.pts, false); break;
        case 2: append_time(line, packet.pts, packet, false); break;
        case 3: append_timestamp(line, packet.dts, false); break;
        case 4: append_time(line, packet.dts, packet, false); break;
        case 5: append_timestamp(line, packet.duration, true); break;
        case 6: append_time(line, packet.duration, packet, true); break;
        case 7: line += std::to_string(packet.size); break;
        case 8: line += packet.pos == -1 ? std::string("N/A") : std::to_string(packet.pos); break;
        default:
            line += (packet.flags & packet_flag_key) ? 'K' : '_';
            line += (packet.flags & packet_flag_discard) ? 'D' : '_';
            line += (packet.flags & packet_flag_corrupt) ? 'C' : '_';
        }
    }
    // Its side data's list, none of whose entries is asked for: the list's
    // separator alone (compact_print_section_header)
    if (packet.side_data > 0) {
        line += compact ? '|' : ',';
    }
    return line;
}

}  // namespace

const std::string& packet_line(const PacketFacts& packet, const PacketListing& listing, std::string& line) {
    return write_line(packet, entry_bits(listing.entries).value_or(0), listing.compact, line);
}

PacketsRead list_packets_here(const std::filesystem::path& path, const std::string& format_name,
                              const PacketListing& listing, const std::function<bool()>& stop,
                              const std::function<bool(std::string_view)>& on_line) {
    std::string why;
    PacketsRead read = PacketsRead::refused;
    if (const std::optional<PacketQuery> query = packet_query(listing)) {
        const unsigned bits = *entry_bits(listing.entries);  // packet_query checked them
        std::string line;
        read = software_list_packets(
            path, format_name, *query, stop,
            [&](const PacketFacts* packets, int count) {
                for (int i = 0; i < count; i++) {
                    if (!on_line(write_line(packets[i], bits, listing.compact, line))) {
                        return false;
                    }
                }
                return true;
            },
            why);
    } else {
        why = "its listing's options are not read here (-read_intervals " + listing.read_intervals + ")";
    }
    if (read == PacketsRead::refused) {
        app_log::Logger("vml.ffprobe").info(platform::path_text(path.filename()) + ": its packets listed by ffprobe: " +
                                            why);
    }
    return read;
}

std::optional<std::string> packets_listed_here(const std::filesystem::path& path, const std::string& format_name,
                                               const PacketListing& listing, const std::function<bool()>& stop) {
    std::string text;
    const PacketsRead read = list_packets_here(path, format_name, listing, stop, [&text](std::string_view line) {
        text.append(line);
        text += '\n';
        return true;
    });
    return read == PacketsRead::read ? std::optional(std::move(text)) : std::nullopt;
}

}  // namespace vml
