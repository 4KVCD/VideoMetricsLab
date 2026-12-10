// What a run's processes tell each other of its two videos beside the request itself: the
// proofs of their seeks, whether their packets repeat timestamps, and that the app's
// decoders refused them, so that none asks again.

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

namespace vml {

using namespace isolated_parts;

namespace {

// RangeProofs (gpu_frames.h) as a request or a message carries them; a file as {"path", "bytes", "time", "codec",
// "rate": [numerator, denominator]}.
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

// Proofs another process of the run handed over, kept as this process's own; where they cannot be read, the
// proofs are made here as before.
void take_range_proofs(const nlohmann::json& text) {
    try {
        note_range_proofs(range_proofs_from(text));
    } catch (const nlohmann::json::exception&) {
    }
}

// The paths of a request's two videos ("source" and "distorted"), where it names both.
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

void add_pair_facts(nlohmann::json& request, const std::string& ffprobe, const std::filesystem::path& source,
                    const std::filesystem::path& distorted) {
    request["app_decoding_refused"] = app_decoding_refused(source, distorted);
    nlohmann::json answers = nlohmann::json::object();
    for (const auto& [side, file] : {std::pair{"source", &source}, std::pair{"distorted", &distorted}}) {
        timestamps_repeat_early(ffprobe, *file);  // remembered here: asked once a file
        const std::optional<bool> known = timestamps_repeat_known(*file);
        answers[side] = known ? nlohmann::json(*known) : nlohmann::json(nullptr);
    }
    request["timestamps_repeat"] = std::move(answers);
}

namespace isolated_parts {

// What the parent noted for its child in the request, taken as this process's own.
void apply_parent_notes(const nlohmann::json& request) {
    if (request.value("range_seek_off", false) && !range_seek_turned_off()) {
        turn_off_range_seek("its parent process turned them off");
    }
    // Its parent's answers to whether the videos repeat timestamps (add_pair_facts): not asked again.
    if (const auto repeats = request.find("timestamps_repeat"); repeats != request.end() && repeats->is_object() &&
                                                                request.contains("source") &&
                                                                request.contains("distorted")) {
        for (const char* side : {"source", "distorted"}) {
            if (const auto answer = repeats->find(side); answer != repeats->end() && answer->is_boolean()) {
                note_timestamps_repeat(platform::path_from_text(request[side].value("path", "")), answer->get<bool>());
            }
        }
    }
    // Its parent's proofs of the videos' seeks (range_proofs_of): not made again.
    if (const auto proofs = request.find("range_proofs"); proofs != request.end()) {
        take_range_proofs(*proofs);
    }
    // Its parent's note that the app's decoders can't take the pair (app_decoding_refused): FFmpeg at once.
    if (request.value("app_decoding_refused", false) && request.contains("source") && request.contains("distorted")) {
        note_app_decoding_refused(platform::path_from_text(request["source"].value("path", "")),
                                  platform::path_from_text(request["distorted"].value("path", "")));
    }
}

}  // namespace isolated_parts

}  // namespace vml
