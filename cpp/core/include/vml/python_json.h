// Python `json`-compatible serialization and value helpers for byte-stable
// saved files, cache hashes, and CLI `--json` output.
#pragma once

#include <nlohmann/json.hpp>

#include <string>
#include <string_view>

namespace vml {

// Formats `value` like `json.dumps(value, indent=indent)`: preserves key order,
// escapes non-ASCII as `\uXXXX`, formats floats via python_repr(), and emits
// Python `NaN`/`Infinity`/`-Infinity`.
std::string python_json_dumps(const nlohmann::ordered_json& value, int indent = 2);

// Formats `value` like `json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)`
// (used for cache identity hashing; throws std::invalid_argument on NaN/Inf).
std::string python_json_compact(const nlohmann::json& value);

// Formats `value` as single-line `json.dumps(value, allow_nan=False)` preserving
// key order (used in run files; throws std::invalid_argument on NaN/Inf).
std::string python_json_line(const nlohmann::ordered_json& value);

// Replaces lone Python surrogate escapes (`\udcXX` from non-UTF-8 Linux paths)
// with U+FFFD so nlohmann::json can parse the rest of the file.
std::string python_json_readable(std::string text);

// Python-style `str()` for a JSON value (unquoted string, or JSON serialization).
std::string python_str(const nlohmann::json& value);

// Python-style `repr()` for a JSON value (`None`, `True`, `'text'`, `{'a': 1}`).
std::string python_repr_of(const nlohmann::json& value);

// Looks up `data[name]`, throwing std::invalid_argument with Python KeyError
// formatting if missing.
const nlohmann::json& python_item(const nlohmann::json& data, std::string_view name);

// Python-style `bool()` truthiness for a JSON value.
template <typename Json>
bool python_truthy(const Json& value) {
    switch (value.type()) {
        case Json::value_t::null:
            return false;
        case Json::value_t::boolean:
            return value.template get<bool>();
        case Json::value_t::number_integer:
        case Json::value_t::number_unsigned:
        case Json::value_t::number_float:
            return value.template get<double>() != 0.0;  // NaN is truthy, matching Python
        case Json::value_t::string:
            return !value.template get_ref<const std::string&>().empty();
        case Json::value_t::array:
        case Json::value_t::object:
            return !value.empty();
        default:
            return true;
    }
}

}  // namespace vml
