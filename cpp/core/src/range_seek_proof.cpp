// Range-seek verification and caching (range_seek_proof.h, range_seek.h): proves
// that packet timestamps map cleanly to frame indices, verifies seek landing keyframes,
// and precomputes proofs ahead of scoring passes.

#include "vml/range_seek_proof.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <exception>
#include <future>
#include <map>
#include <mutex>
#include <set>
#include <system_error>
#include <tuple>

#include "bitstream.h"
#include "packet_reader.h"
#include "vml/annex_b.h"
#include "vml/app_log.h"
#include "vml/decoding_trust.h"
#include "vml/ffprobe.h"
#include "vml/film_grain_detect.h"
#include "vml/film_grain_scoring.h"
#include "vml/grain_feed.h"
#include "vml/frame_sync.h"
#include "vml/number_format.h"
#include "vml/platform/system.h"
#include "vml/python_text.h"

namespace vml {

using namespace frames_parts;

namespace {

// Packets to scan from the start to find the earliest displayed PTS (past leading
// pictures and B-frame reordering).
constexpr int packets_for_first_picture = 64;
constexpr const char* tail_seconds = "-10";  // -sseof window for locating the last picture

// Verified constant-FPS timestamp grid for a video file.
struct PictureGrid {
    long long first_pts = 0;
    Rational time_base;
};

// Returns the minimum displayed PTS among the first `limit` packets, or nullopt if
// none exist or any packet has discard_flag (e.g. MP4 edit-list pre-roll, which a
// linear decode drops and would shift frame numbering after a seek).
std::optional<long long> lowest_pts(PacketReader& reader, int limit) {
    std::optional<long long> lowest;
    std::vector<std::uint8_t> data;
    long long pts = 0;
    int flags = 0;
    for (int read = 0; read < limit && reader.next(data, pts, flags); ++read) {
        if (flags & discard_flag) {
            return std::nullopt;
        }
        if (!(flags & no_picture_flag) && (!lowest || pts < *lowest)) {
            lowest = pts;
        }
    }
    return lowest;
}

std::optional<long long> highest_pts_to_the_end(PacketReader& reader) {
    std::optional<long long> highest;
    std::vector<std::uint8_t> data;
    long long pts = 0;
    int flags = 0;
    while (reader.next(data, pts, flags)) {
        if (!(flags & no_picture_flag) && (!highest || pts > *highest)) {
            highest = pts;
        }
    }
    return highest;
}

// Returns container-stated frame count, or counts packets when `may_count` is true and worthwhile.
std::optional<long long> packets_in_file(const VideoInfo& info, long long decode_start, bool may_count,
                                         const std::string& ffprobe, const CancelToken& cancel) {
    if (const std::optional<long long> stated = stated_frame_count(info.path, ffprobe, cancel)) {
        return stated;
    }
    std::error_code size_error;
    const auto bytes = static_cast<long long>(std::filesystem::file_size(info.path, size_error));
    if (!may_count || size_error || !counting_packets_pays(bytes, decode_start)) {
        return std::nullopt;
    }
    const long long counted = count_video_packets(info.path, ffprobe, cancel);
    return counted > 0 ? std::optional(counted) : std::nullopt;
}

// Proves the timestamp grid by checking first PTS, last PTS, and total frame count.
std::optional<PictureGrid> prove_whole_file(const VideoInfo& info, std::string_view codec, long long decode_start,
                                            bool may_count, const std::string& ffmpeg, const std::string& ffprobe,
                                            const CancelToken& cancel) {
    const std::optional<long long> packets = packets_in_file(info, decode_start, may_count, ffprobe, cancel);
    if (!packets) {
        return std::nullopt;
    }
    PacketReader start(ffmpeg, info.path, codec, {"-copyts"});
    start.start_within(cancel);
    const std::optional<Rational> time_base = start.wait_time_base(cancel);
    const std::optional<long long> first = lowest_pts(start, packets_for_first_picture);
    PacketReader tail(ffmpeg, info.path, codec, {"-copyts", "-sseof", tail_seconds});
    tail.start_within(cancel);
    const std::optional<long long> last = highest_pts_to_the_end(tail);
    if (!time_base || !first || !last ||
        !pictures_fill_grid(*first, *last, *packets - start.leading_passed_over(), *time_base, frame_rate(info))) {
        return std::nullopt;
    }
    return PictureGrid{*first, *time_base};
}

// Proves the timestamp grid up to `decode_start` by scanning packet headers from the
// start with PacketReader (much faster than decoding frames; saved ~1.5 s on an MKV
// film at frame 1440 on RTX 5090).
std::optional<PictureGrid> prove_to_the_range(const VideoInfo& info, std::string_view codec, long long decode_start,
                                              const std::string& ffmpeg, const CancelToken& cancel) {
    PacketReader reader(ffmpeg, info.path, codec, {"-copyts"});
    reader.start_within(cancel);
    const std::optional<Rational> time_base = reader.wait_time_base(cancel);
    if (!time_base) {
        return std::nullopt;
    }
    PicturesBeforeRange proof(decode_start, *time_base, frame_rate(info), packets_for_first_picture);
    std::vector<std::uint8_t> data;
    long long pts = 0;
    int flags = 0;
    PicturesBeforeRange::Verdict verdict = PicturesBeforeRange::Verdict::reading;
    while (verdict == PicturesBeforeRange::Verdict::reading) {
        if (!reader.next(data, pts, flags)) {
            verdict = proof.end();
        } else if (flags & discard_flag) {
            return std::nullopt;  // edit-list discarded packet: linear decode skips these (see lowest_pts)
        } else {
            verdict = proof.add(pts, !(flags & no_picture_flag));
        }
    }
    if (verdict != PicturesBeforeRange::Verdict::proved) {
        return std::nullopt;
    }
    return PictureGrid{proof.origin(), *time_base};
}

// Runs the requested grid proof: tries the fast whole-file metadata check first,
// then falls back to scanning packets up to `decode_start` for to_the_range.
std::optional<PictureGrid> prove_picture_grid(const VideoInfo& info, std::string_view codec, long long decode_start,
                                              GridReach reach, const std::string& ffmpeg, const std::string& ffprobe,
                                              const CancelToken& cancel) {
    const bool whole_file = reach == GridReach::whole_file;
    if (std::optional<PictureGrid> grid =
            prove_whole_file(info, codec, decode_start, whole_file, ffmpeg, ffprobe, cancel);
        grid || whole_file) {
        return grid;
    }
    return prove_to_the_range(info, codec, decode_start, ffmpeg, cancel);
}

// Map key identifying a file version, codec, and frame rate (RangeProofFile).
using FileKey = std::tuple<std::filesystem::path, platform::FileStamp, std::string, long long, long long>;

FileKey key_of(const RangeProofFile& file) {
    return {file.path, file.stamp, file.codec, file.frame_rate.numerator, file.frame_rate.denominator};
}

RangeProofFile file_of(const FileKey& key) {
    const auto& [path, stamp, codec, numerator, denominator] = key;
    return {path, stamp, codec, Rational{numerator, denominator}};
}

// Builds a FileKey for `info` using its current file stamp (empty stamp if unreadable).
FileKey file_as_it_is(const VideoInfo& info, std::string_view codec) {
    const Rational rate = frame_rate(info);
    return {info.path, platform::file_stamp(info.path).value_or(platform::FileStamp{}), std::string(codec),
            rate.numerator, rate.denominator};
}

// Result of probing where a seek lands: either a refusal reason, or the landed frame
// number, seek timestamp, and film-grain SEI/OBU kinds present in that access unit.
struct Landing {
    std::optional<std::string> refusal;
    unsigned grain = 0;
    double seconds = 0;    // seek target timestamp that succeeded
    long long landed = 0;  // frame index of the landed keyframe
};

// Process-wide cache of grid and landing proofs (shared across passes and populated
// from child/parent via note_range_proofs()). Whole-file proofs are keyed by whether
// packet counting paid off; to_the_range proofs are keyed by target decode_start.
struct Proofs {
    using GridAsked = std::tuple<FileKey, GridReach, long long>;  // (file, reach, proof_of)
    std::mutex mutex;
    std::map<GridAsked, std::optional<PictureGrid>> grids;
    std::map<std::pair<FileKey, long long>, Landing> landings;  // keyed by (file, decode_start)
};

Proofs& proofs() {
    static Proofs kept;
    return kept;
}

// Looks up a cached grid proof under `kept.mutex`. For to_the_range, a positive proof
// to any later frame D also proves all earlier frames (a failed proof to D does not).
std::optional<std::optional<PictureGrid>> known_grid(const Proofs& kept, const Proofs::GridAsked& asked) {
    if (const auto found = kept.grids.find(asked); found != kept.grids.end()) {
        return found->second;
    }
    const FileKey& file = std::get<0>(asked);
    if (std::get<1>(asked) != GridReach::to_the_range) {
        return std::nullopt;
    }
    for (auto later = kept.grids.upper_bound(asked); later != kept.grids.end() &&
                                                      std::get<0>(later->first) == file &&
                                                      std::get<1>(later->first) == GridReach::to_the_range;
         ++later) {
        if (later->second) {
            return later->second;
        }
    }
    return std::nullopt;
}

// Returns a cached or newly computed PictureGrid proof; sets `known` if served from cache.
std::optional<PictureGrid> picture_grid(const VideoInfo& info, std::string_view codec, long long decode_start,
                                        GridReach reach, const std::string& ffmpeg, const std::string& ffprobe,
                                        const CancelToken& cancel, bool& known) {
    const FileKey file = file_as_it_is(info, codec);
    const auto bytes = static_cast<long long>(std::get<platform::FileStamp>(file).size);
    const long long proof_of =
        reach == GridReach::whole_file ? counting_packets_pays(bytes, decode_start) : decode_start;
    const Proofs::GridAsked asked{file, reach, proof_of};
    Proofs& kept = proofs();
    {
        const std::lock_guard lock(kept.mutex);
        if (std::optional<std::optional<PictureGrid>> grid = known_grid(kept, asked)) {
            known = true;
            return *grid;
        }
    }
    known = false;
    // Run I/O outside the mutex so both videos of a pair can be proved concurrently.
    std::optional<PictureGrid> grid;
    try {
        grid = prove_picture_grid(info, codec, decode_start, reach, ffmpeg, ffprobe, cancel);
    } catch (const Cancelled&) {
        throw;
    } catch (const std::exception& error) {
        cancel.throw_if_cancelled();
        logger.info(platform::path_text(info.path.filename()) + ": no seek to the range: " + error.what());
    }
    // Do not cache an incomplete result if cancelled mid-read.
    cancel.throw_if_cancelled();
    const std::lock_guard lock(kept.mutex);
    return kept.grids.try_emplace(asked, grid).first->second;
}

// Returns true if a seek landing on `packet` decodes cleanly from that picture onward
// without referencing earlier pictures:
// - ProRes and DNx: all intra frames.
// - H.264: IDR or recovery-point I-frame (Blu-ray open-GOP keyframes; pre-point frames
//   are dropped/skipped before the range).
// - HEVC/VVC: IRAP (IDR/BLA/CRA; leading RASL pictures are skipped by LeadingPictures).
// - AV1: shown keyframe.
bool opens_without_earlier_pictures(std::string_view codec, const std::vector<std::uint8_t>& packet) {
    if (codec == "prores" || codec == "dnxhd") {
        return true;
    }
    if (codec == "h264") {
        return h264_opens_cleanly(packet);
    }
    if (codec == "av1") {
        return av1_opens_with_shown_key_frame(
            std::string_view(reinterpret_cast<const char*>(packet.data()), packet.size()));
    }
    const std::optional<bitstream::NalCodec> units = bitstream::nal_codec(codec);
    const std::optional<int> picture = units ? bitstream::base_layer_picture(packet, *units) : std::nullopt;
    if (!picture) {
        return false;
    }
    return *units == bitstream::NalCodec::vvc
               ? *picture >= vvc_unit::idr_w_radl && *picture <= vvc_unit::cra
               : *picture >= hevc_unit::first_random_access && *picture <= hevc_unit::cra;
}

// Probes where `-ss <seconds>` lands; returns a Landing if it hits a clean random-access
// picture at or before `decode_start` on the verified grid, along with its film-grain flags.
std::optional<Landing> landing_at(const VideoInfo& info, std::string_view codec, double seconds,
                                  long long decode_start, const PictureGrid& grid, const std::string& ffmpeg,
                                  const CancelToken& cancel) {
    PacketReader probe(ffmpeg, info.path, codec, {"-copyts", "-ss", format_fixed(seconds, 9)});
    probe.start_within(cancel);
    std::vector<std::uint8_t> data;
    long long pts = 0;
    int flags = 0;
    if (!probe.next(data, pts, flags)) {
        return std::nullopt;
    }
    const long long landed = picture_number_at(pts, grid.first_pts, grid.time_base, frame_rate(info));
    if (landed < 0 || landed > decode_start || !opens_without_earlier_pictures(codec, data)) {
        return std::nullopt;
    }
    const unsigned grain =
        film_grain_in_annex_b(std::string_view(reinterpret_cast<const char*>(data.data()), data.size()), codec);
    return Landing{std::nullopt, grain, seconds, landed};
}

// Finds and caches the first valid seek landing from seek_aims(); sets `known` if cached.
Landing landing_of(const VideoInfo& info, std::string_view codec, long long decode_start, const PictureGrid& grid,
                   const std::string& ffmpeg, const CancelToken& cancel, bool& known) {
    const std::pair asked{file_as_it_is(info, codec), decode_start};
    Proofs& kept = proofs();
    {
        const std::lock_guard lock(kept.mutex);
        if (const auto found = kept.landings.find(asked); found != kept.landings.end()) {
            known = true;
            return found->second;
        }
    }
    known = false;
    Landing landing{"decoded from its start to the range (a seek there lands past it, or on a picture that needs "
                    "earlier ones)"};
    try {
        for (const double seconds : seek_aims(info.start_offset, decode_start, frame_rate(info))) {
            if (std::optional<Landing> found = landing_at(info, codec, seconds, decode_start, grid, ffmpeg, cancel)) {
                landing = *found;
                break;
            }
        }
    } catch (const GpuDecodeFailedError& error) {
        landing.refusal = std::string("no seek to the range: ") + error.what();
    }
    cancel.throw_if_cancelled();  // do not cache a cancelled probe
    const std::lock_guard lock(kept.mutex);
    return kept.landings.try_emplace(asked, landing).first->second;
}

// Codecs with verified random-access landing checks (opens_without_earlier_pictures).
bool codec_seeks(std::string_view codec) {
    return codec == "hevc" || codec == "vvc" || codec == "h264" || codec == "av1" || codec == "prores" ||
           codec == "dnxhd";
}

// Decoder consuming the seeked stream: in-app GpuFrameStream or FFmpeg.
enum class SeekReader { app, ffmpeg };

// Returns a refusal reason if `info` cannot use range seeking regardless of timestamps.
std::optional<std::string> seek_refusal(const VideoInfo& info, std::string_view codec, SeekReader reader) {
    if (info.is_raw_stream()) {
        return "a raw stream's pictures have no timestamps to number them by";
    }
    if (!codec_seeks(codec)) {
        return "where a seek lands is not checked in " + std::string(codec);
    }
    if (reader == SeekReader::ffmpeg && (decoded_by_the_app(info) || fed_to_ffmpeg(info))) {
        return "the app's decoder feeds FFmpeg its pictures";
    }
    return std::nullopt;
}

// Bitmask of film-grain types that must be refreshed at the seek keyframe so grain
// matches a linear decode. H.274 and AFGS1 persist across frames until replaced;
// AV1 film grain is always re-sent on shown keyframes and seeded per frame.
unsigned grain_a_landing_must_restart(bool grain_applied, unsigned kinds) {
    return grain_applied ? kinds & ~static_cast<unsigned>(film_grain_av1) : 0;
}

// Verifies and returns a RangeSeek for `decode_start`, or nullopt if seeking is unsafe.
std::optional<RangeSeek> find_range_seek(const VideoInfo& info, std::string_view codec, long long decode_start,
                                         GridReach reach, unsigned grain_to_restart, SeekReader reader,
                                         const std::string& ffmpeg, const std::string& ffprobe,
                                         const CancelToken& cancel) {
    const Rational rate = frame_rate(info);
    if (!range_may_seek(decode_start, rate)) {
        return std::nullopt;
    }
    if (const std::optional<std::string> refusal = seek_refusal(info, codec, reader)) {
        logger.info(platform::path_text(info.path.filename()) + ": decoded from its start to the range (" +
                    *refusal + ")");
        return std::nullopt;
    }
    bool grid_known = false;
    const std::optional<PictureGrid> grid =
        picture_grid(info, codec, decode_start, reach, ffmpeg, ffprobe, cancel, grid_known);
    if (!grid) {
        logger.info(platform::path_text(info.path.filename()) +
                    (reach == GridReach::whole_file
                         ? ": decoded from its start to the range (its pictures' numbers cannot be proved from their "
                           "timestamps without reading it through)"
                         : ": decoded from its start to the range (its pictures' timestamps before the range do not "
                           "give their numbers)"));
        return std::nullopt;
    }
    bool landing_known = false;
    const Landing landing = landing_of(info, codec, decode_start, *grid, ffmpeg, cancel, landing_known);
    if (landing.refusal) {
        logger.info(platform::path_text(info.path.filename()) + ": " + *landing.refusal);
        return std::nullopt;
    }
    if ((grain_to_restart & ~landing.grain) != 0) {
        logger.info(platform::path_text(info.path.filename()) +
                    ": decoded from its start to the range (its film grain carries over from earlier pictures: the "
                    "keyframe a seek there lands on brings no grain message of its own)");
        return std::nullopt;
    }
    logger.info(platform::path_text(info.path.filename()) + ": reading starts near the range, " +
                format_fixed(landing.seconds, 3) + " s in, at picture " + std::to_string(landing.landed) +
                (grid_known && landing_known ? " (proved earlier in the run)" : ""));
    return RangeSeek{landing.seconds, grid->first_pts, grid->time_base, rate, landing.landed};
}

// In-flight background proof tasks launched by prove_range_seeks_ahead(), keyed by path.
struct ProvingAhead {
    std::mutex mutex;
    std::map<std::filesystem::path, std::shared_future<void>> files;
};

ProvingAhead& proving_ahead() {
    static ProvingAhead running;
    return running;
}

bool done(const std::shared_future<void>& proving) {
    return proving.wait_for(std::chrono::seconds(0)) == std::future_status::ready;
}

}  // namespace

bool range_may_seek(long long decode_start, Rational frame_rate) {
    return !range_seek_turned_off() && seek_is_worthwhile(decode_start, frame_rate);
}

void plan_range_seek(DecodePlan& plan, const VideoInfo& info, long long decode_start, const std::string& ffmpeg,
                     const std::string& ffprobe, const CancelToken& cancel, GridReach reach) {
    plan.seek = find_range_seek(info, plan.codec, decode_start, reach,
                                grain_a_landing_must_restart(plan.film_grain != 0, plan.film_grain_kinds),
                                SeekReader::app, ffmpeg, ffprobe, cancel);
}

std::optional<RangeSeek> ffmpeg_range_seek(const VideoInfo& info, long long decode_start, const std::string& ffmpeg,
                                           const std::string& ffprobe, const CancelToken& cancel) {
    const FilmGrainScoring grain = effective_film_grain(info);
    return find_range_seek(info, ascii_lower(info.codec_name), decode_start, GridReach::whole_file,
                           grain_a_landing_must_restart(grain.scoring != GrainScoring::without, grain.kinds),
                           SeekReader::ffmpeg, ffmpeg, ffprobe, cancel);
}

void plan_pair_seek(std::vector<DecodePlan>& plans, const VideoInfo& test, const VideoInfo& source,
                    const FrameRange& range, const std::string& ffmpeg, const std::string& ffprobe,
                    const CancelToken& cancel) {
    // Probe both videos concurrently (each runs a few short FFmpeg reads).
    // If the source probe throws, test_seek's destructor still joins the async task.
    std::future<void> test_seek = std::async(std::launch::async, [&] {
        plan_range_seek(plans[0], test, test_frames(range).decode_start, ffmpeg, ffprobe, cancel);
    });
    plan_range_seek(plans[1], source, source_frames(range).decode_start, ffmpeg, ffprobe, cancel);
    test_seek.get();
}

std::size_t range_proof_count() {
    Proofs& kept = proofs();
    const std::lock_guard lock(kept.mutex);
    return kept.grids.size() + kept.landings.size();
}

RangeProofs range_proofs_of(const std::vector<std::filesystem::path>& files) {
    const auto wanted = [&files](const FileKey& file) {
        return std::find(files.begin(), files.end(), std::get<0>(file)) != files.end();
    };
    RangeProofs out;
    Proofs& kept = proofs();
    const std::lock_guard lock(kept.mutex);
    for (const auto& [asked, grid] : kept.grids) {
        const auto& [file, reach, proof_of] = asked;
        if (wanted(file)) {
            out.grids.push_back({file_of(file), reach == GridReach::whole_file, proof_of,
                                 grid ? std::optional(std::pair(grid->first_pts, grid->time_base)) : std::nullopt});
        }
    }
    for (const auto& [asked, landing] : kept.landings) {
        if (wanted(asked.first)) {
            out.landings.push_back(
                {file_of(asked.first), asked.second, landing.refusal, landing.grain, landing.seconds, landing.landed});
        }
    }
    return out;
}

void note_range_proofs(const RangeProofs& proofs_made) {
    Proofs& kept = proofs();
    const std::lock_guard lock(kept.mutex);
    for (const GridProof& proof : proofs_made.grids) {
        const GridReach reach = proof.whole_file ? GridReach::whole_file : GridReach::to_the_range;
        kept.grids.try_emplace(Proofs::GridAsked{key_of(proof.file), reach, proof.proof_of},
                               proof.grid ? std::optional(PictureGrid{proof.grid->first, proof.grid->second})
                                          : std::nullopt);
    }
    for (const LandingProof& proof : proofs_made.landings) {
        kept.landings.try_emplace(std::pair{key_of(proof.file), proof.decode_start},
                                  Landing{proof.refusal, proof.grain, proof.seconds, proof.landed});
    }
}

void prove_range_seeks_ahead(const VideoInfo& source, const VideoInfo& distorted, const std::vector<FrameRange>& ranges,
                             const std::string& ffmpeg, const std::string& ffprobe, const CancelToken& cancel) {
    for (const auto& [info, is_test] : {std::pair{&source, false}, std::pair{&distorted, true}}) {
        const std::string codec = ascii_lower(info->codec_name);
        const Rational rate = frame_rate(*info);
        long long last_first = 0;  // latest range start: proving up to here covers all earlier starts
        std::set<long long> starts;
        for (const FrameRange& range : ranges) {
            const FrameRange own = is_test ? test_frames(range) : source_frames(range);
            last_first = std::max(last_first, own.start);
            if (range_may_seek(own.decode_start, rate)) {
                starts.insert(own.decode_start);
            }
        }
        if (starts.empty() || seek_refusal(*info, codec, SeekReader::app)) {
            continue;
        }
        ProvingAhead& ahead = proving_ahead();
        const std::lock_guard lock(ahead.mutex);
        if (const auto found = ahead.files.find(info->path); found != ahead.files.end() && !done(found->second)) {
            continue;  // another job already has an in-flight proof for this file
        }
        ahead.files[info->path] = std::async(std::launch::async, [video = *info, codec, last_first, starts, ffmpeg,
                                                                  ffprobe, token = cancel.child()] {
            try {
                bool known = false;
                const std::optional<PictureGrid> grid = picture_grid(video, codec, last_first, GridReach::to_the_range,
                                                                     ffmpeg, ffprobe, token, known);
                if (!grid) {
                    return;
                }
                for (const long long start : starts) {
                    static_cast<void>(landing_of(video, codec, start, *grid, ffmpeg, token, known));
                }
            } catch (const std::exception&) {  // including Cancelled; the pass will prove on demand if needed
            }
        }).share();
    }
}

void wait_range_proofs_ahead(const std::vector<std::filesystem::path>& files, const CancelToken& cancel) {
    ProvingAhead& ahead = proving_ahead();
    for (const std::filesystem::path& file : files) {
        std::shared_future<void> proving;
        {
            const std::lock_guard lock(ahead.mutex);
            if (const auto found = ahead.files.find(file); found != ahead.files.end()) {
                proving = found->second;
            }
        }
        if (!proving.valid()) {
            continue;
        }
        while (proving.wait_for(std::chrono::milliseconds(20)) != std::future_status::ready) {
            cancel.throw_if_cancelled();
        }
        const std::lock_guard lock(ahead.mutex);
        if (const auto found = ahead.files.find(file); found != ahead.files.end() && done(found->second)) {
            ahead.files.erase(found);
        }
    }
}

}  // namespace vml
