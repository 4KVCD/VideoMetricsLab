// Match separate LCEVC tracks by presentation time, retaining base decode order.
// Use the same reader for keyframes, scoring and playback.
#pragma once

#include <cmath>
#include <cstring>
#include <deque>
#include <map>
#include <memory>
#include <vector>

namespace vml_lcevc {

using Bytes = std::vector<uint8_t>;

struct PacketApi {
    decltype(&::av_read_frame) read;
    decltype(&::av_packet_alloc) alloc;
    decltype(&::av_packet_free) free;
    decltype(&::av_packet_unref) unref;
    decltype(&::av_packet_ref) ref;
    decltype(&::av_packet_new_side_data) side;
};

class Tracks {
    struct Release {
        decltype(&::av_packet_free) free;
        void operator()(AVPacket* p) const { free(&p); }
    };
    int base_ = -1, layer_ = -1;
    std::deque<std::unique_ptr<AVPacket, Release>> pending_;
    std::map<int64_t, Bytes> layers_;

    static int64_t key(const AVFormatContext& input, const AVPacket& packet) {
        const auto clock = input.streams[packet.stream_index]->time_base;
        return static_cast<int64_t>(std::round(static_cast<long double>(packet.pts) * clock.num * 1000000 / clock.den));
    }

public:
    void clear() {
        pending_.clear();
        layers_.clear();
    }

    void select(AVFormatContext& input, int base) {
        base_ = base;
        layer_ = -1;
        clear();
        for (unsigned i = 0; i < input.nb_stream_groups; ++i) {
            const auto& group = *input.stream_groups[i];
            if (group.type != AV_STREAM_GROUP_PARAMS_LCEVC || group.nb_streams != 2) continue;
            for (unsigned j = 0; j < 2; ++j) {
                if (group.streams[j]->index == base) {
                    auto& other = *group.streams[1-j];
                    other.discard = AVDISCARD_NONE;
                    layer_ = other.index;
                    return;
                }
            }
        }
    }

    int read(const PacketApi& api, AVFormatContext* input, AVPacket* out) {
        if (layer_ < 0) return api.read(input, out);
        for (;;) {
            if (!pending_.empty()) {
                const auto& front = *pending_.front();
                auto it = layers_.find(key(*input, front));
                if (it != layers_.end()) {
                    if (api.ref(out, &front) < 0) return AVERROR(ENOMEM);
                    const auto& data = it->second;
                    auto* to = api.side(out, AV_PKT_DATA_LCEVC, data.size());
                    if (!to) {
                        api.unref(out);
                        return AVERROR(ENOMEM);
                    }
                    std::memcpy(to, data.data(), data.size());
                    pending_.pop_front();
                    layers_.erase(it);
                    return 0;
                }
            }
            // Limit read-ahead on a damaged or incorrectly interleaved track.
            if (pending_.size() >= 256 || layers_.size() >= 256) return AVERROR_INVALIDDATA;
            const int status = api.read(input, out);
            if (status < 0) return status == AVERROR_EOF && !pending_.empty() ? AVERROR_INVALIDDATA : status;
            if (out->stream_index == base_ || out->stream_index == layer_) {
                if (out->pts == AV_NOPTS_VALUE || out->size <= 0) {
                    api.unref(out);
                    return AVERROR_INVALIDDATA;
                }
                if (out->stream_index == base_) {
                    std::unique_ptr<AVPacket, Release> copy(api.alloc(), Release{api.free});
                    if (!copy || api.ref(copy.get(), out) < 0) {
                        api.unref(out);
                        return AVERROR(ENOMEM);
                    }
                    pending_.push_back(std::move(copy));
                } else {
                    auto& data = layers_[key(*input, *out)];
                    data.assign(out->data, out->data + out->size);
                    // MP4 length-prefixed enhancement NAL units use the same
                    // Annex B representation as the decoder's SEI input.
                    if (data.size() > 4 && ((uint32_t(data[0]) << 24 | uint32_t(data[1]) << 16 | uint32_t(data[2]) << 8 | data[3]) == data.size() - 4)) {
                        data[0] = data[1] = data[2] = 0;
                        data[3] = 1;
                    }
                }
            }
            api.unref(out);
        }
    }
};
} // namespace vml_lcevc
