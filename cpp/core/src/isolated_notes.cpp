// Cross-process sharing of cached video facts (range-seek proofs, repeated-timestamp flags,
// and in-app decoder refusals) so isolated child processes do not re-probe them.

#include "isolated_parts.h"

#include <nlohmann/json.hpp>

#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "vml/decode_facts.h"
#include "vml/decoding_trust.h"
#include "vml/isolated.h"
#include "vml/platform/paths.h"
#include "vml/range_seek_proof.h"
#include "vml/video.h"

namespace vml {

using namespace isolated_parts;

namespace {

// Serializes RangeProofFile as {"path", "bytes", "time", "codec", "rate": [num, den]}.
nlohmann::json proof_file_json(const RangeProofFile& file) {
    return {{"path", platform::path_text(file.path)},
            {"bytes", file.stamp.size},
            {"time", file.stamp.modified_ns},
            {"codec", file.codec},
            {"rate", {file.frame_rate.numerator, file.frame_rate.denominator}}};
}

RangeProofFile proof_file_from(const nlohmann::json& text) {
    const nlohmann::json& rate = text.at("rate");
    return {platform::path_from_text(text.at("path").get<std::string>()),
            platform::FileStamp{text.at("bytes").get<std::uintmax_t>(), text.at("time").get<long long>()},
            text.at("codec").get<std::string>(),
            Rational{rate.at(0).get<long long>(), rate.at(1).get<long long>()}};
}

}  // namespace

namespace isolated_parts {

nlohmann::json range_proofs_json(const RangeProofs& proofs) {
    nlohmann::json grids = nlohmann::json::array();
    for (const GridProof& proof : proofs.grids) {
        grids.push_back({{"file", proof_file_json(proof.file)},
                         {"whole_file", proof.whole_file},
                         {"proof_of", proof.proof_of},
                         {"grid", proof.grid ? nlohmann::json{proof.grid->first, proof.grid->second.numerator,
                                                              proof.grid->second.denominator}
                                             : nlohmann::json(nullptr)}});
    }
    nlohmann::json landings = nlohmann::json::array();
    for (const LandingProof& proof : proofs.landings) {
        landings.push_back({{"file", proof_file_json(proof.file)},
                            {"decode_start", proof.decode_start},
                            {"refusal", proof.refusal ? nlohmann::json(*proof.refusal) : nlohmann::json(nullptr)},
                            {"grain", proof.grain},
                            {"seconds", proof.seconds},
                            {"landed", proof.landed}});
    }
    return {{"grids", std::move(grids)}, {"landings", std::move(landings)}};
}

}  // namespace isolated_parts

namespace {

RangeProofs range_proofs_from(const nlohmann::json& text) {
    RangeProofs proofs;
    for (const nlohmann::json& proof : text.at("grids")) {
        GridProof grid{proof_file_from(proof.at("file")), proof.at("whole_file").get<bool>(),
                       proof.at("proof_of").get<long long>(), std::nullopt};
        if (const nlohmann::json& found = proof.at("grid"); !found.is_null()) {
            grid.grid = std::pair(found.at(0).get<long long>(),
                                  Rational{found.at(1).get<long long>(), found.at(2).get<long long>()});
        }
        proofs.grids.push_back(std::move(grid));
    }
    for (const nlohmann::json& proof : text.at("landings")) {
        const nlohmann::json& refusal = proof.at("refusal");
        proofs.landings.push_back({proof_file_from(proof.at("file")), proof.at("decode_start").get<long long>(),
                                   refusal.is_null() ? std::nullopt : std::optional(refusal.get<std::string>()),
                                   proof.at("grain").get<unsigned>(), proof.at("seconds").get<double>(),
                                   proof.at("landed").get<long long>()});
    }
    return proofs;
}

}  // namespace

namespace isolated_parts {

// Imports range-seek proofs sent by another process; ignores malformed JSON so proofs are simply recomputed.
void take_range_proofs(const nlohmann::json& text) {
    try {
        note_range_proofs(range_proofs_from(text));
    } catch (const nlohmann::json::exception&) {
    }
}

// Extracts "source" and "distorted" video paths from `request`, or empty if either is absent.
std::vector<std::filesystem::path> request_videos(const nlohmann::json& request) {
    std::vector<std::filesystem::path> videos;
    for (const char* side : {"source", "distorted"}) {
        const auto video = request.find(side);
        if (video == request.end() || !video->is_object() || !video->contains("path") ||
            !(*video)["path"].is_string()) {
            return {};
        }
        videos.push_back(platform::path_from_text((*video)["path"].get<std::string>()));
    }
    return videos;
}

}  // namespace isolated_parts

void add_pair_facts(nlohmann::json& request, const std::string& ffprobe, const VideoInfo& source,
                    const VideoInfo& distorted) {
    request["app_decoding_refused"] = app_decoding_refused(source.path, distorted.path);
    nlohmann::json answers = nlohmann::json::object();
    for (const auto& [side, file] : {std::pair{"source", &source}, std::pair{"distorted", &distorted}}) {
        if (file->timed_raw) {
            answers[side] = nullptr;  // No container timestamps to check or cache.
            continue;
        }
        timestamps_repeat_early(ffprobe, file->path);
        const std::optional<bool> known = timestamps_repeat_known(file->path);
        answers[side] = known ? nlohmann::json(*known) : nlohmann::json(nullptr);
    }
    request["timestamps_repeat"] = std::move(answers);
}

namespace isolated_parts {

// Applies cached video facts forwarded by the parent process in `request`.
void apply_parent_notes(const nlohmann::json& request) {
    if (request.value("range_seek_off", false) && !range_seek_turned_off()) {
        turn_off_range_seek("its parent process turned them off");
    }
    // Cached repeated-timestamp checks (add_pair_facts).
    if (const auto repeats = request.find("timestamps_repeat"); repeats != request.end() && repeats->is_object() &&
                                                                request.contains("source") &&
                                                                request.contains("distorted")) {
        for (const char* side : {"source", "distorted"}) {
            if (const auto answer = repeats->find(side); answer != repeats->end() && answer->is_boolean()) {
                note_timestamps_repeat(platform::path_from_text(request[side].value("path", "")), answer->get<bool>());
            }
        }
    }
    // Cached range-seek proofs (range_proofs_of).
    if (const auto proofs = request.find("range_proofs"); proofs != request.end()) {
        take_range_proofs(*proofs);
    }
    // Cached in-app decoder refusal for this pair (go straight to FFmpeg).
    if (request.value("app_decoding_refused", false) && request.contains("source") && request.contains("distorted")) {
        note_app_decoding_refused(platform::path_from_text(request["source"].value("path", "")),
                                  platform::path_from_text(request["distorted"].value("path", "")));
    }
}

}  // namespace isolated_parts

}  // namespace vml
