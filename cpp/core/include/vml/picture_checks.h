// The checks of a stream's packets and of the pictures a decoder makes of them.
#pragma once

#include <cstddef>
#include <cstdint>
#include <mutex>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace vml {

// FFmpeg's hevc_mp4toannexb and vvc_mp4toannexb put the stream's whole
// configuration before every packet with a random access picture, where it
// replaces newer in-band parameter sets that the packet does not repeat
// (issue #23). Where that copy (`size` bytes with this Adler-32, as the
// packet listing's "#extradata" line says) is in `packet`, [start, end): the
// first run of whole units that matches before the picture's first slice.
// Nothing for a packet whose first slice is not a random access picture's,
// or without the copy.
std::optional<std::pair<std::size_t, std::size_t>> find_inserted_configuration(const std::vector<std::uint8_t>& packet,
                                                                               std::string_view codec,
                                                                               std::size_t size, std::uint32_t adler);

// The pictures at a video's start that FFmpeg's decoding drops, so that the
// packet reader does not give them to the decoders either (which may decode
// them, and could not be checked: their packets have no timestamps). An HEVC
// stream that starts at a CRA or BLA picture (a stream copy cut at an
// open-GOP random access point) can have RASL pictures after it, which refer
// to pictures before the cut; FFmpeg's decoder drops them, and reads only the
// parameter sets in their packets (H.265's NoRaslOutputFlag). They come
// before the first picture that is neither RASL nor RADL, in decode order.
// Only RASL pictures refer to them. A VVC stream that starts at a CRA picture
// (VVenC's encodes are open-GOP: every seek starts at one) has them too, and
// they may carry adaptation parameter sets later pictures use, so they are
// given to VVdeC, which drops them as FFmpeg's decoding does (H.266's
// NoOutputBeforeRecoveryFlag), marked to give no picture (hide); a VVC
// stream that starts at a GDR picture is refused. Other codecs' packets are
// all fed.
class LeadingPictures {
public:
    enum class Verdict { feed, skip, hide, refuse };

    explicit LeadingPictures(std::string_view codec)
        : vvc_(codec == "vvc"), open_(codec == "hevc" || codec == "vvc") {}

    // Decides the next packet (Annex B, in decode order): skip one of an HEVC
    // stream's first picture's RASL pictures, hide one of a VVC stream's;
    // refuse an HEVC one that carries parameter sets too, which FFmpeg's
    // decoder would read, and a VVC stream's first GDR picture (FFmpeg then
    // decodes the video).
    Verdict take(const std::vector<std::uint8_t>& packet);

    // How many packets take() has said to skip or hide.
    int skipped() const { return skipped_; }

private:
    bool vvc_;
    bool open_;  // still deciding: the video's first picture, or its leading pictures
    bool first_ = true;
    int skipped_ = 0;
};

// Whether a line of FFmpeg's error output while it copies a video's packets
// warns that the timestamps it copied may not be the ones its decoding would
// give a picture (it rewrites ones that do not go up as it muxes). Not the
// note that a packet has none: the reader refuses such a packet itself,
// unless it is one LeadingPictures skips.
bool warns_of_changed_timestamps(std::string_view line);

// The check of a decoder's pictures against the packets it was fed: they
// must come out in timestamp order, each the next packet's (every packet
// stamped earlier has had its picture), and at the end every packet must
// have had one. Checked as each picture comes out, a picture the decoder
// dropped or made up fails at once, not a whole pass later.
class PictureChecks {
public:
    // `decoder` names it in messages ("the GPU's decoder").
    explicit PictureChecks(std::string decoder) : decoder_(std::move(decoder)) {}

    // A packet fed to the decoder; `discard`: one the demuxer marked so (the
    // frames an MP4 edit list cuts off), decoded but never handed out, as
    // FFmpeg's decoding drops them. Called by the thread that feeds it.
    // `optional`: one whose picture the decoder may never give (an H.264 stream sought to an I picture with a
    // recovery point: the leading pictures fed after it but shown before it, which FFmpeg's decoder and the GPU's
    // drop); its picture is checked where it comes, and its absence is no failure.
    void fed(long long pts, bool discard, bool optional = false);

    // Checks the picture stamped `pts` as it comes out. Returns whether it
    // is one to drop. Throws GpuDecodeFailedError, which says so where
    // repeated timestamps are why (DecodeFailure::timestamps_repeat).
    bool take(long long pts);

    // The smallest timestamp of the packets fed whose pictures have not come
    // out; nothing when there is none. An untimed stream's picture is
    // stamped with it (DecodePlan::untimed).
    std::optional<long long> earliest_waiting();

    // Throws GpuDecodeFailedError unless every packet fed has had its
    // picture. Call it at the stream's end.
    void check_end();

private:
    std::string decoder_;
    std::mutex mutex_;  // fed() comes from another thread than take()
    // The timestamps of the packets fed whose pictures have not come out
    // yet, smallest first.
    std::multiset<long long> waiting_;
    // The timestamps fed while a packet with the same one was waiting: a
    // damaged file's. Its pictures cannot be matched to its packets, so such
    // a stream always fails, and the message then says why.
    std::set<long long> repeated_;
    long long fed_count_ = 0;
    std::set<long long> discard_;
    std::multiset<long long> optional_;  // waiting, but needn't come (fed's `optional`)
    long long dropped_count_ = 0;        // optional ones passed over, their pictures not given
    long long shown_count_ = 0;
    std::optional<long long> last_shown_;
};

}  // namespace vml
