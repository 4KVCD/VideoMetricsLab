// Whether a range late in a video may be read from a seek (range_seek_proof.h,
// range_seek.h): the proofs that a file's pictures have the numbers their
// timestamps give, where a seek lands, and the proofs started ahead.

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

#include "packet_reader.h"
#include "vml/annex_b.h"
#include "vml/app_log.h"
#include "vml/decoding_trust.h"
#include "vml/ffprobe.h"
#include "vml/film_grain_detect.h"
#include "vml/film_grain_scoring.h"
#include "vml/grain_feed.h"
#include "vml/frame_sync.h"
#include "vml/hevc.h"
#include "vml/number_format.h"
#include "vml/platform/system.h"
#include "vml/python_text.h"
#include "vml/vvc.h"

namespace vml {

using namespace frames_parts;

namespace {

// How many packets to read for a video's first shown picture: past its leading
// pictures and its reordering.
constexpr int packets_for_first_picture = 64;
constexpr const char* tail_seconds = "-10";  // back from the video's end, for its last picture

// A file's pictures, as proved to lie on its frame rate's grid.
struct PictureGrid {
    long long first_pts = 0;
    Rational time_base;
};

// The lowest shown timestamp among the packets `reader` gives, up to `limit`, as
// the reader gives them: its packets come in decode order. Nothing without one,
// and nothing for a file whose packets are marked to be discarded (an MP4 cut
// mid-GOP by stream copy, whose edit list hides the pictures before the cut): a
// run from the start never hands them out, so counting from them would number
// every picture after a seek too high.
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

// The packets of the file's video: stated, or counted where `may_count` and that pays.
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

// Reads the file's first and last pictures and compares them with its count.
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

// Reads the file from its start only as far as PicturesBeforeRange needs (range_seek.h), with the reader the
// decoding uses: the same packets, the same leading pictures passed over. Reading packets costs a fraction of
// decoding them, in every pass of a run (an FFmpeg-made Matroska film's default metric set, 1440 pictures in:
// started 1.5 s sooner, RTX 5090).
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
            return std::nullopt;  // pictures a run from the start never hands out (lowest_pts)
        } else {
            verdict = proof.add(pts, !(flags & no_picture_flag));
        }
    }
    if (verdict != PicturesBeforeRange::Verdict::proved) {
        return std::nullopt;
    }
    return PictureGrid{proof.origin(), *time_base};
}

// How far a file's pictures must be proved to have the numbers their timestamps give.
enum class GridReach {
    whole_file,    // FFmpeg's graph, which cuts the range by time at both ends
    to_the_range,  // a decoded stream, which pairs the pictures in the range by their order
};

// The proof `reach` asks for. To the range: the whole-file proof where the file states its count (two short
// reads), else, or where that fails, the read to the range.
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

// A file as its proofs read it (RangeProofFile), ordered for the maps below.
using FileKey = std::tuple<std::filesystem::path, std::uintmax_t, long long, std::string, long long, long long>;

FileKey key_of(const RangeProofFile& file) {
    return {file.path, file.bytes, file.time, file.codec, file.frame_rate.numerator, file.frame_rate.denominator};
}

RangeProofFile file_of(const FileKey& key) {
    const auto& [path, bytes, time, codec, numerator, denominator] = key;
    return {path, bytes, time, codec, Rational{numerator, denominator}};
}

// `info`'s file as it is now, read by `codec`. A file that cannot be read has no size or time, and fails to prove.
FileKey file_as_it_is(const VideoInfo& info, std::string_view codec) {
    std::error_code ignored;
    const std::uintmax_t bytes = std::filesystem::file_size(info.path, ignored);
    const long long time = std::filesystem::last_write_time(info.path, ignored).time_since_epoch().count();
    const Rational rate = frame_rate(info);
    return {info.path, bytes, time, std::string(codec), rate.numerator, rate.denominator};
}

// Where a seek lands (landing_of): why it is not used, as the log says it, or the film grain messages (kinds) of
// the access unit it lands on.
struct Landing {
    std::optional<std::string> refusal;
    unsigned grain = 0;
    double seconds = 0;    // the aim that landed (seek_aims)
    long long landed = 0;  // the number of the picture it landed on
};

// A process's proofs: its own, and those another process of the run handed it (note_range_proofs). A pass of each
// metric's task asks for the same files. The whole-file proofs are kept apart by whether counting the packets pays,
// which depends on the range: a range near the start gets none for a file without a stated count, and a range
// further in still gets its own. A proof to the range is kept by the picture it reached.
struct Proofs {
    using GridAsked = std::tuple<FileKey, GridReach, long long>;  // the file, the reach, proof_of
    std::mutex mutex;
    std::map<GridAsked, std::optional<PictureGrid>> grids;
    std::map<std::pair<FileKey, long long>, Landing> landings;  // by decode start
};

Proofs& proofs() {
    static Proofs kept;
    return kept;
}

// The grid known for `asked` (under the lock): its own answer, or to the range, a proof to a later picture: proved
// to D, the pictures are numbered up to any picture before D too (PicturesBeforeRange reads the same packets and
// checks more). A file not proved to D says nothing of a picture before D.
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

// The proof `reach` asks for, once a process for each file (as it is), codec, rate and reach (`known`: whether it
// was known already, made here before or handed to this process).
std::optional<PictureGrid> picture_grid(const VideoInfo& info, std::string_view codec, long long decode_start,
                                        GridReach reach, const std::string& ffmpeg, const std::string& ffprobe,
                                        const CancelToken& cancel, bool& known) {
    const FileKey file = file_as_it_is(info, codec);
    const long long proof_of = reach == GridReach::whole_file
                                   ? counting_packets_pays(static_cast<long long>(std::get<1>(file)), decode_start)
                                   : decode_start;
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
    // Not under the lock: it reads the file, and two videos are asked at once.
    std::optional<PictureGrid> grid;
    try {
        grid = prove_picture_grid(info, codec, decode_start, reach, ffmpeg, ffprobe, cancel);
    } catch (const Cancelled&) {
        throw;
    } catch (const std::exception& error) {
        cancel.throw_if_cancelled();
        logger.info(platform::path_text(info.path.filename()) + ": no seek to the range: " + error.what());
    }
    // A Cancel ended the reading: that says nothing about the file, so it is not kept.
    cancel.throw_if_cancelled();
    const std::lock_guard lock(kept.mutex);
    return kept.grids.try_emplace(asked, grid).first->second;
}

// Whether a packet's picture needs none before it, for the pictures from it on in display order. H.264's: an
// IDR picture, or an I picture with a recovery point that says the pictures from it on in output order decode
// exactly (h264_opens_cleanly: a Blu-ray's keyframes, which are not IDR pictures). The pictures fed after such
// an I picture but shown before it may refer to pictures before it, as an HEVC CRA's RASL pictures do: FFmpeg's
// decoder and the GPU's drop them, and the checks let them (PictureChecks' optional); any that come out are
// before the range, and passed over (skip_after_seek, FFmpeg's trim). HEVC's and VVC's random access pictures
// need none; the leading pictures that follow them come before them, so before the range, and LeadingPictures
// passes them over. AV1's: a shown key frame (a packet is a temporal unit, its pictures in output order).
bool opens_without_earlier_pictures(std::string_view codec, const std::vector<std::uint8_t>& packet) {
    if (codec == "h264") {
        return h264_opens_cleanly(packet);
    }
    if (codec == "av1") {
        return av1_opens_with_shown_key_frame(
            std::string_view(reinterpret_cast<const char*>(packet.data()), packet.size()));
    }
    constexpr int vvc_first_idr = 7;
    if (codec == "vvc") {
        const std::optional<int> picture = vvc_picture(packet);
        return picture && *picture >= vvc_first_idr && *picture <= vvc_unit::cra;
    }
    for (std::size_t at = 0; at + 4 < packet.size(); ++at) {
        if (packet[at] != 0 || packet[at + 1] != 0 || packet[at + 2] != 1) {
            continue;
        }
        {
            const int type = hevc_unit::type_of(packet[at + 3]);
            if (type <= hevc_unit::last_picture && hevc_unit::layer_of(packet[at + 3], packet[at + 4]) == 0) {
                return type >= hevc_unit::first_random_access && type <= hevc_unit::cra;
            }
        }
        at += 2;
    }
    return false;
}

// Where a seek aimed at `seconds` lands, if at or before the range on a picture that needs none before it: the
// picture's number and the film grain messages its access unit carries (film_grain_detect.h's kinds), which restart
// the grain from there (find_range_seek's grain_to_restart). Nothing where it lands past the range, where the
// pictures would be numbered wrongly where nothing checks them one by one (FFmpeg's graph), or on a picture that
// needs earlier ones.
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

// Where a seek for a range from `decode_start` lands: the first of seek_aims' aims whose landing is used
// (landing_at), once a process for each file, codec, rate and range. `known` as picture_grid's.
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
    cancel.throw_if_cancelled();  // a read Cancel ended says nothing about the file: not kept
    const std::lock_guard lock(kept.mutex);
    return kept.landings.try_emplace(asked, landing).first->second;
}

// The codecs whose seeks are checked (opens_without_earlier_pictures).
bool codec_seeks(std::string_view codec) {
    return codec == "hevc" || codec == "vvc" || codec == "h264" || codec == "av1";
}

// What decodes a seeked video: the app's decoders (GpuFrameStream), or FFmpeg (ffmpeg_range_seek).
enum class SeekReader { app, ffmpeg };

// Why `info`'s video is decoded from its start to any range whatever its file holds, as the log says it; nothing
// where a seek may be proved (picture_grid, landing_of). One rule for every pass and the proofs made ahead.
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

// The film grain kinds a seek must land on a message of, so that the grain from there is a decode from the start's
// (none where the grain is not applied). An H.274 or AFGS1 message's grain carries over to the pictures after it
// until another replaces it; a message in the access unit a seek lands on replaces it there, in the decode from the
// start too, and each picture's seed is its own (order count, slice data). AV1's own grain is sent anew by the shown
// key frame a seek lands on and seeded per frame (av1_opens_with_shown_key_frame).
unsigned grain_a_landing_must_restart(bool grain_applied, unsigned kinds) {
    return grain_applied ? kinds & ~static_cast<unsigned>(film_grain_av1) : 0;
}

// The seek for a range starting at `decode_start`, where the codec and the file allow one. `grain_to_restart`:
// grain_a_landing_must_restart's.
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

// The proofs started ahead (prove_range_seeks_ahead), by file, until a pass waited for them.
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
                     const std::string& ffprobe, const CancelToken& cancel) {
    plan.seek = find_range_seek(info, plan.codec, decode_start, GridReach::to_the_range,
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
    // The two at once: a proof not made already is a few short reads by FFmpeg, mostly spent waiting for them.
    // (Where the source's throws, the test video's is waited for as its future ends.)
    std::future<void> test_seek = std::async(std::launch::async, [&] {
        plan_range_seek(plans[0], test, test_frames(range).decode_start, ffmpeg, ffprobe, cancel);
    });
    plan_range_seek(plans[1], source, source_frames(range).decode_start, ffmpeg, ffprobe, cancel);
    test_seek.get();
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
        long long last_first = 0;  // the latest first frame compared: its proof answers every decode start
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
            continue;  // the run's other job of the same video proves it already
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
            } catch (const std::exception&) {  // Cancelled too: a pass then proves it itself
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
