#include "vml/comparison_list_file.h"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <map>
#include <set>
#include <sstream>
#include <string_view>

#include "vml/crop_detect.h"
#include "vml/ffmpeg_run.h"
#include "vml/metrics.h"
#include "vml/model_select.h"
#include "vml/option_values.h"
#include "vml/pair_job.h"
#include "vml/platform/system.h"
#include "vml/results_summary.h"
#include "vml/temp_files.h"

namespace vml {

namespace {

using Json = nlohmann::ordered_json;

// Format identifier (`<kind>-<version>`); see docs/RESULTS_JSON.md.
constexpr std::string_view format_kind = "comparison-list-";
constexpr std::string_view format_name = "comparison-list-1";

[[noreturn]] void refuse(const std::string& why) { throw ComparisonListError(why); }

template <class Value, std::size_t count>
std::string word_of(const std::array<Choice<Value>, count>& choices, Value value) {
    const Choice<Value>* found = choice_of(choices, value);
    if (found == nullptr) {
        throw std::logic_error("a value with no word of its own");
    }
    return std::string(found->word);
}

template <class Value, std::size_t count>
Value value_of(const std::array<Choice<Value>, count>& choices, const std::string& word, const std::string& where) {
    const auto found = std::ranges::find(choices, word, &Choice<Value>::word);
    if (found == choices.end()) {
        refuse(where + ": \"" + word + "\" is not one of its words");
    }
    return found->value;
}

// Converts between internal model choices and CLI/JSON model names.
std::string model_word(const std::vector<ModelChoice>& choices, const std::string& choice) {
    const auto found = std::ranges::find(choices, choice, &ModelChoice::choice);
    if (found == choices.end() || found->word.empty()) {
        throw std::logic_error("a model choice with no word: " + choice);
    }
    return found->word;
}

std::string model_choice(const std::vector<ModelChoice>& choices, const std::string& word, const std::string& where) {
    const auto found = std::ranges::find(choices, word, &ModelChoice::word);
    if (word.empty() || found == choices.end()) {
        refuse(where + ": \"" + word + "\" is not one of its models");
    }
    return found->choice;
}

std::filesystem::path path_in(const std::filesystem::path& folder, const std::string& text) {
    const std::filesystem::path path = platform::path_from_text(text);
    return path.is_absolute() ? path : folder / path;
}

// ------------------------------------------------------------------ writing

// Writes all measurement fields explicitly (including defaults) so future
// default changes never alter a saved comparison list.
void write_measure(Json& json, const ComparisonEntry& entry) {
    const VmafOptions& options = entry.options;
    json["metrics"] = entry.metrics;
    json["model"] = options.model_choice == custom_model_choice
                        ? options.custom_model_path
                        : model_word(vmaf_model_choices(), options.model_choice);
    json["model_v1"] = model_word(v1_model_choices(), options.model_choice_v1);
    json["model_hdr"] = model_word(hdr_model_choices(), options.model_choice_hdr);
    json["subsample"] = options.n_subsample;
    json["scaler"] = options.scale_algorithm;
    json["scale_to"] = word_of(scale_direction_choices, options.scale_direction);
    const ComparedRange range = options.compared_range();
    json["range"] = {{"start", range.start}, {"end", range.end}, {"unit", range_unit_text(range.unit)}};
    if (options.pair_leads().any()) {
        // Omit when zero to keep non-offset lists compact and backward-compatible.
        json["start_offset_frames"] = {{"source", options.leads.source}, {"test", options.leads.test}};
    } else if ((options.source_lead_near > 0 || options.test_lead_near > 0) && !options.resample_test &&
               range.whole()) {
        // Store an unresolved time-based offset only when exact frame offsets have
        // not yet been resolved by alignment.
        json["start_offset_seconds"] = options.source_lead_near > 0 ? Json{{"source", options.source_lead_near}}
                                                                    : Json{{"test", options.test_lead_near}};
    }
    json["black_bars"] = word_of(crop_mode_choices, options.crop_mode);
    json["source_crop"] = crop_edges_text(options.manual_source_crop);
    json["test_crop"] = crop_edges_text(options.manual_test_crop);
    if (options.resample_test) {
        json["resolution_test"] = {{"width", options.resample_test->width}, {"scaler", options.resample_test->scaler}};
    }
    if (entry.cvvdp_automatic) {
        json["cvvdp"] = {{"automatic", true}, {"fill", entry.cvvdp.resize_to_display}};
    } else {
        json["cvvdp"] = {{"preset", entry.cvvdp_preset}, {"settings", cvvdp_settings_json(entry.cvvdp)}};
    }
    if (entry.with_film_grain) {
        json["film_grain"] = word_of(film_grain_choices, *entry.with_film_grain);
    }
}

// Checks that a deserialized entry matches the written entry's identity, links,
// and film grain choice (runtime-only options come from the reader and are ignored).
bool reads_as_written(const ComparisonEntry& written, const ComparisonEntry& read) {
    return read.path == written.path && read.media_path == written.media_path &&
           read.film_grain_twin_of == written.film_grain_twin_of && read.cvvdp_display_of == written.cvvdp_display_of &&
           read.with_film_grain == written.with_film_grain;
}

}  // namespace

void make_paths_absolute(ComparisonList& list) {
    const auto absolute = [](std::filesystem::path& path) {
        if (!path.is_absolute()) path = platform::absolute_path(path);
    };
    absolute(list.reference);
    for (ComparisonEntry& entry : list.entries) {
        absolute(entry.path);
        for (auto* link : {&entry.media_path, &entry.film_grain_twin_of, &entry.cvvdp_display_of}) {
            if (*link) absolute(**link);
        }
    }
}

static std::string list_text(const ComparisonList& list) {
    auto text = comparison_list_json(list).dump(2);
    text.push_back('\n');
    return text;
}

PreparedList prepare_list_for_saving(ComparisonList& list) {
    LeftOutOfList left_out = place_variants_after_entries(list);
    while (!list.entries.empty()) {
        auto text = list_text(list);
        const auto read = comparison_list_from(nlohmann::json::parse(text), list.reference.parent_path(), VmafOptions{});
        if (read.entries.size() != list.entries.size()) {
            throw std::logic_error("a comparison list read back with another number of entries");
        }
        auto& entries = list.entries;
        std::size_t kept = 0;
        for (std::size_t index = 0; index < entries.size(); ++index) {
            if (!reads_as_written(entries[index], read.entries[index])) {
                left_out.read_otherwise.push_back(std::move(entries[index].path));
                continue;
            }
            if (kept != index) entries[kept] = std::move(entries[index]);
            ++kept;
        }
        if (kept == entries.size()) return {std::move(left_out), std::move(text)};
        entries.resize(kept);
        // Drop variants orphaned by entries removed above.
        const LeftOutOfList variants = place_variants_after_entries(list);
        left_out.without_original.insert(left_out.without_original.end(), variants.without_original.begin(),
                                         variants.without_original.end());
    }
    return {std::move(left_out), {}};
}

Json comparison_list_json(const ComparisonList& list) {
    Json json = document_head(std::string(format_name));
    json["reference"] = platform::path_text(list.reference);
    if (list.reference_film_grain) {
        json["reference_film_grain"] = word_of(film_grain_choices, *list.reference_film_grain);
    }
    json["metrics_named"] = list.metrics_named;
    std::map<std::filesystem::path, int> ids;  // Entry path -> 1-based JSON id.
    const bool linked = std::ranges::any_of(list.entries, [](const auto& entry) {
        return entry.film_grain_twin_of || entry.cvvdp_display_of;
    });
    Json entries = Json::array();
    entries.get_ref<Json::array_t&>().reserve(list.entries.size());
    for (const ComparisonEntry& entry : list.entries) {
        const int id = static_cast<int>(entries.size()) + 1;
        const auto id_of = [&ids](const std::filesystem::path& path) {
            const auto found = ids.find(path);
            if (found == ids.end()) {
                throw std::logic_error("a variant whose entry is not before it: " + platform::path_text(path));
            }
            return found->second;
        };
        Json written{{"id", id}, {"video", platform::path_text(entry.identity_path())}};
        if (entry.scale_direction_pinned) {
            written["other_direction"] = true;
        }
        if (entry.film_grain_twin_of) {
            written["film_grain_twin_of"] = id_of(*entry.film_grain_twin_of);
        }
        if (entry.cvvdp_display_of) {
            written["cvvdp_display_of"] = id_of(*entry.cvvdp_display_of);
        }
        write_measure(written, entry);
        if (linked) ids.emplace(entry.path, id);
        entries.push_back(std::move(written));
    }
    json["entries"] = std::move(entries);
    return json;
}

namespace {

// ------------------------------------------------------------------ reading

// Deserializes and validates a comparison list, reconstructing synthetic
// variant paths from previously read parent entries.
class ListReader {
public:
    ListReader(const std::filesystem::path& folder, const VmafOptions& run_options)
        : folder_(folder), run_options_(run_options) {}

    ComparisonList read(const nlohmann::json& json) {
        if (!json.is_object()) {
            refuse("it is not a comparison list: a JSON object is expected");
        }
        const auto format = json.find("format");
        if (format == json.end() || !format->is_string() || !format->get<std::string>().starts_with(format_kind)) {
            refuse("it is not a comparison list: its \"format\" is not " + std::string(format_name));
        }
        if (format->get<std::string>() != format_name) {
            refuse("it is a comparison list of a later format (" + format->get<std::string>() +
                   "), which this version cannot read");
        }
        keys_known(
            json,
            {"app", "version", "commit", "format", "reference", "reference_film_grain", "metrics_named", "entries"},
            "the list");
        ComparisonList list;
        list.reference = path_in(folder_, text(json, "reference", "the list"));
        if (json.contains("reference_film_grain")) {
            list.reference_film_grain =
                value_of(film_grain_choices, text(json, "reference_film_grain", "the list"), "reference_film_grain");
        }
        list.metrics_named = json.value("metrics_named", false);
        const auto entries = json.find("entries");
        if (entries == json.end() || !entries->is_array() || entries->empty()) {
            refuse("the list has no entries");
        }
        reference_ = list.reference;
        for (const nlohmann::json& entry : *entries) {
            list.entries.push_back(read_entry(entry, list.entries));
        }
        return list;
    }

private:
    static void keys_known(const nlohmann::json& json, const std::set<std::string>& known, const std::string& where) {
        for (const auto& [key, value] : json.items()) {
            if (!known.contains(key)) {
                refuse(where + " has a field \"" + key + "\" that a comparison list does not have");
            }
        }
    }

    static std::string text(const nlohmann::json& json, const char* key, const std::string& where) {
        const auto found = json.find(key);
        if (found == json.end() || !found->is_string()) {
            refuse(where + ": \"" + key + "\" must be given, as text");
        }
        return found->get<std::string>();
    }

    static long long number(const nlohmann::json& json, const char* key, const std::string& where) {
        const auto found = json.find(key);
        if (found == json.end() || !found->is_number_integer()) {
            refuse(where + ": \"" + key + "\" must be given, as a whole number");
        }
        return found->get<long long>();
    }

    ComparisonEntry read_entry(const nlohmann::json& json, const std::vector<ComparisonEntry>& before) {
        const std::string where = "entry " + std::to_string(before.size() + 1);
        if (!json.is_object()) {
            refuse(where + " is not a JSON object");
        }
        keys_known(json,
                   {"id", "video", "other_direction", "film_grain_twin_of", "cvvdp_display_of", "metrics", "model",
                    "model_v1", "model_hdr", "subsample", "scaler", "scale_to", "range", "start_offset_frames",
                    "start_offset_seconds", "lead_frames", "lead_seconds",
                    "black_bars", "source_crop", "test_crop", "resolution_test", "cvvdp", "film_grain"},
                   where);
        const long long id = number(json, "id", where);
        if (!ids_.emplace(id, before.size()).second) {
            refuse(where + ": id " + std::to_string(id) + " is another entry's");
        }
        ComparisonEntry entry;
        entry.options = run_options_;
        read_measure(json, entry, where);
        const std::filesystem::path video = path_in(folder_, text(json, "video", where));
        entry.path = video;
        if (entry.options.resample_test) {
            if (video != reference_) {
                refuse(where + ": a resolution test's video must be the reference");
            }
            entry.path = synthetic_resample_distorted_path(reference_, *entry.options.resample_test);
            entry.media_path = reference_;
        }
        if (json.value("other_direction", false)) {
            entry.path = synthetic_scale_direction_variant_path(video, entry.options.scale_direction);
            entry.media_path = video;
            entry.scale_direction_pinned = true;
        }
        if (const ComparisonEntry* parent = linked(json, "film_grain_twin_of", before, video, where)) {
            if (!entry.with_film_grain || parent->with_film_grain == entry.with_film_grain) {
                refuse(where + ": a film grain twin needs the film grain choice its entry does not have");
            }
            entry.path = synthetic_film_grain_variant_path(parent->path, *entry.with_film_grain);
            entry.media_path = video;
            entry.film_grain_twin_of = parent->path;
        }
        if (const ComparisonEntry* parent = linked(json, "cvvdp_display_of", before, video, where)) {
            if (entry.cvvdp_automatic || entry.metrics != std::vector<std::string>{"cvvdp"}) {
                refuse(where + ": CVVDP on another display has the metrics [\"cvvdp\"] and a display of its own");
            }
            entry.path = synthetic_cvvdp_display_variant_path(parent->path, entry.cvvdp_preset);
            entry.media_path = video;
            entry.cvvdp_display_of = parent->path;
        }
        return entry;
    }

    // Resolves a parent-entry ID link (`key`) and verifies it refers to the same video.
    const ComparisonEntry* linked(const nlohmann::json& json, const char* key,
                                  const std::vector<ComparisonEntry>& before, const std::filesystem::path& video,
                                  const std::string& where) const {
        if (!json.contains(key)) {
            return nullptr;
        }
        const auto found = ids_.find(number(json, key, where));
        if (found == ids_.end() || found->second >= before.size()) {
            refuse(where + ": \"" + key + "\" names no entry before it");
        }
        const ComparisonEntry& parent = before[found->second];
        if (parent.identity_path() != video) {
            refuse(where + ": \"" + key + "\" names an entry of another video");
        }
        return &parent;
    }

    void read_measure(const nlohmann::json& json, ComparisonEntry& entry, const std::string& where) const {
        VmafOptions& options = entry.options;
        const auto metrics = json.find("metrics");
        if (metrics == json.end() || !metrics->is_array() || metrics->empty()) {
            refuse(where + ": \"metrics\" must list the metrics compared");
        }
        for (const nlohmann::json& key : *metrics) {
            if (!key.is_string() || find_metric(key.get<std::string>()) == nullptr) {
                refuse(where + ": " + key.dump() + " is not a metric");
            }
            entry.metrics.push_back(key.get<std::string>());
        }
        const std::string model = text(json, "model", where);
        if (const ModelChoice* named = vmaf_model_named(model)) {
            options.model_choice = named->choice;
            options.custom_model_path.clear();
        } else {
            options.model_choice = std::string(custom_model_choice);
            options.custom_model_path = platform::path_text(path_in(folder_, model));
        }
        options.model_choice_v1 = model_choice(v1_model_choices(), text(json, "model_v1", where), where + ": model_v1");
        options.model_choice_hdr =
            model_choice(hdr_model_choices(), text(json, "model_hdr", where), where + ": model_hdr");
        const long long subsample = number(json, "subsample", where);
        if (subsample < subsample_range.min || subsample > subsample_range.max) {
            refuse(where + ": \"subsample\" is from " + std::to_string(subsample_range.min) + " to " +
                   std::to_string(subsample_range.max));
        }
        options.n_subsample = static_cast<int>(subsample);
        options.scale_algorithm = text(json, "scaler", where);
        if (!is_scaler(options.scale_algorithm)) {
            refuse(where + ": \"" + options.scale_algorithm + "\" is not a scaler");
        }
        options.scale_direction =
            value_of(scale_direction_choices, text(json, "scale_to", where), where + ": scale_to");
        read_range(json, options, where);
        options.leads = {};
        // Accept both `start_offset_frames` and legacy `lead_frames`.
        const auto frames_new = json.find("start_offset_frames");
        const auto frames_old = json.find("lead_frames");
        if (frames_new != json.end() && frames_old != json.end()) {
            refuse(where + ": \"start_offset_frames\" and legacy \"lead_frames\" cannot both be given");
        }
        const auto leads = frames_new != json.end() ? frames_new : frames_old;
        const std::string frames_key = frames_new != json.end() ? "start_offset_frames" : "lead_frames";
        if (leads != json.end()) {
            if (!leads->is_object()) {
                refuse(where + ": \"" + frames_key + "\" must be an object");
            }
            keys_known(*leads, {"source", "test"}, where + ": " + frames_key);
            for (auto [key, lead] : {std::pair{"source", &options.leads.source},
                                     std::pair{"test", &options.leads.test}}) {
                if (leads->contains(key)) {
                    *lead = number(*leads, key, where);
                    if (*lead < 0) {
                        refuse(where + ": \"" + frames_key + "\" are frames from 0");
                    }
                }
            }
        }
        read_lead_time(json, options, where);
        options.crop_mode = value_of(crop_mode_choices, text(json, "black_bars", where), where + ": black_bars");
        options.manual_source_crop = crop(json, "source_crop", where);
        options.manual_test_crop = crop(json, "test_crop", where);
        options.resample_test.reset();
        if (const auto test = json.find("resolution_test"); test != json.end()) {
            if (!test->is_object()) {
                refuse(where + ": \"resolution_test\" must be an object");
            }
            keys_known(*test, {"width", "scaler"}, where + ": resolution_test");
            ResampleTarget target = resample_target_of_width(static_cast<int>(number(*test, "width", where)));
            target.scaler = text(*test, "scaler", where);
            if (!is_scaler(target.scaler)) {
                refuse(where + ": \"" + target.scaler + "\" is not a scaler");
            }
            if (options.leads.any() || options.source_lead_near > 0 || options.test_lead_near > 0) {
                refuse(where + ": a resolution test has no lead");
            }
            options.resample_test = std::move(target);
        }
        read_cvvdp(json, entry, where);
        if (json.contains("film_grain")) {
            entry.with_film_grain =
                value_of(film_grain_choices, text(json, "film_grain", where), where + ": film_grain");
        }
        options = options_for_metrics(std::move(options), entry.metrics);
    }

    // Parses an approximate time-based offset (`start_offset_seconds` or legacy `lead_seconds`),
    // enforcing the same mutual-exclusion rules as the CLI (no frame offsets, no custom range).
    static void read_lead_time(const nlohmann::json& json, VmafOptions& options, const std::string& where) {
        options.source_lead_near = 0.0;
        options.test_lead_near = 0.0;
        const auto seconds_new = json.find("start_offset_seconds");
        const auto seconds_old = json.find("lead_seconds");
        if (seconds_new != json.end() && seconds_old != json.end()) {
            refuse(where + ": \"start_offset_seconds\" and legacy \"lead_seconds\" cannot both be given");
        }
        const auto leads = seconds_new != json.end() ? seconds_new : seconds_old;
        if (leads == json.end()) {
            return;
        }
        const std::string key_name = seconds_new != json.end() ? "start_offset_seconds" : "lead_seconds";
        if (!leads->is_object() || leads->size() != 1) {
            refuse(where + ": \"" + key_name + "\" must be an object with one offset, \"source\" or \"test\"");
        }
        keys_known(*leads, {"source", "test"}, where + ": " + key_name);
        const auto lead = leads->begin();  // Named variable avoids a GCC 13 dangling-reference warning on value().
        const nlohmann::json& seconds = lead.value();
        if (!seconds.is_number() || !(seconds.get<double>() > 0) || !std::isfinite(seconds.get<double>())) {
            refuse(where + ": \"" + key_name + "\" is a time above 0, in seconds");
        }
        if (json.contains("start_offset_frames") || json.contains("lead_frames")) {
            refuse(where +
                   ": a start offset given as a time cannot go with \"start_offset_frames\": lining them up finds both "
                   "offsets");
        }
        if (!options.compared_range().whole()) {
            refuse(where + ": a start offset given as a time cannot go with a range: lining them up sets the range");
        }
        (lead.key() == "source" ? options.source_lead_near : options.test_lead_near) =
            seconds.get<double>();
    }

    static void read_range(const nlohmann::json& json, VmafOptions& options, const std::string& where) {
        const auto found = json.find("range");
        if (found == json.end() || !found->is_object()) {
            refuse(where + ": \"range\" must be given, as an object");
        }
        keys_known(*found, {"unit", "start", "end"}, where + ": range");
        ComparedRange range;
        range.start = number(*found, "start", where + ": range");
        range.end = number(*found, "end", where + ": range");
        const std::string unit = text(*found, "unit", where + ": range");
        const std::optional<RangeUnit> named = range_unit_named(unit);
        if (!named) {
            refuse(where + ": range: \"" + unit + "\" is not a unit (seconds, frames, milliseconds)");
        }
        if (range.start < 0 || range.end < 0 || (range.end != 0 && range.end <= range.start)) {
            refuse(where + ": range: it ends before it starts");
        }
        range.unit = *named;
        options.set_compared_range(range);
    }

    static CropEdges crop(const nlohmann::json& json, const char* key, const std::string& where) {
        const std::optional<CropEdges> edges = parse_crop_edges(text(json, key, where));
        if (!edges) {
            refuse(where + ": \"" + key + "\" is not a crop (top:bottom:left:right)");
        }
        return *edges;
    }

    static void read_cvvdp(const nlohmann::json& json, ComparisonEntry& entry, const std::string& where) {
        const auto found = json.find("cvvdp");
        if (found == json.end() || !found->is_object()) {
            refuse(where + ": \"cvvdp\" must be given, as an object");
        }
        entry.cvvdp = CvvdpSettings{};
        entry.cvvdp_preset.clear();
        entry.cvvdp_automatic = found->value("automatic", false);
        if (entry.cvvdp_automatic) {
            keys_known(*found, {"automatic", "fill"}, where + ": cvvdp");
            entry.cvvdp.resize_to_display = found->value("fill", false);
            return;
        }
        keys_known(*found, {"preset", "settings"}, where + ": cvvdp");
        entry.cvvdp_preset = text(*found, "preset", where + ": cvvdp");
        const auto settings = found->find("settings");
        if (settings == found->end()) {
            refuse(where + ": cvvdp: \"settings\" must be given");
        }
        try {
            entry.cvvdp = cvvdp_settings_from(*settings);
        } catch (const std::invalid_argument& error) {
            refuse(where + ": cvvdp: " + error.what());
        }
    }

    const std::filesystem::path folder_;
    const VmafOptions& run_options_;
    std::filesystem::path reference_;
    std::map<long long, std::size_t> ids_;  // Entry id -> index in `before`.
};

}  // namespace

ComparisonList comparison_list_from(const nlohmann::json& json, const std::filesystem::path& folder,
                                    const VmafOptions& run_options) {
    try {
        return ListReader(folder, run_options).read(json);
    } catch (const nlohmann::json::exception& error) {
        throw ComparisonListError(std::string("a value of the wrong kind: ") + error.what());
    }
}

void write_comparison_list(const std::filesystem::path& file, const ComparisonList& list) {
    write_comparison_list(file, list_text(list));
}

void write_comparison_list(const std::filesystem::path& file, const std::string& text) {
    try {
        write_file_whole(file, [&text](std::ostream& out) { out << text; });
    } catch (const std::runtime_error& error) {
        throw ComparisonListError(error.what());
    }
}

ComparisonList read_comparison_list(const std::filesystem::path& file, const VmafOptions& run_options) {
    std::ifstream in(file, std::ios::binary);
    if (!in) {
        throw ComparisonListError("it could not be opened");
    }
    std::ostringstream text;
    text << in.rdbuf();
    const nlohmann::json json = nlohmann::json::parse(text.str(), nullptr, false);
    if (json.is_discarded()) {
        throw ComparisonListError("it is not JSON");
    }
    std::error_code error;
    const std::filesystem::path absolute = std::filesystem::absolute(file, error);
    return comparison_list_from(json, (error ? file : absolute).parent_path(), run_options);
}

}  // namespace vml
