// Bidirectional field visitors for parent-child IPC JSON (both sides are the same executable).
// Private to vml_core.
#pragma once

#include <optional>
#include <utility>

#include <nlohmann/json.hpp>

namespace vml::ipc_json {

struct Out {
    nlohmann::json text = nlohmann::json::object();

    template <class T>
    void operator()(const char* key, const T& value) {
        text[key] = value;
    }
    template <class Enum>
    void enum_int(const char* key, Enum value) {
        text[key] = static_cast<int>(value);
    }
    template <class T, class To, class From>
    void custom(const char* key, const T& value, To&& to_json, From&&) {
        text[key] = to_json(value);
    }
    template <class T, class To, class From>
    void optional(const char* key, const std::optional<T>& value, To&& to_json, From&&) {
        if (value) {
            text[key] = to_json(*value);
        }
    }
};

struct In {
    const nlohmann::json& text;

    template <class T>
    void operator()(const char* key, T& value) {
        text.at(key).get_to(value);
    }
    template <class Enum>
    void enum_int(const char* key, Enum& value) {
        value = static_cast<Enum>(text.at(key).get<int>());
    }
    template <class T, class To, class From>
    void custom(const char* key, T& value, To&&, From&& from_json) {
        value = from_json(text.at(key));
    }
    template <class T, class To, class From>
    void optional(const char* key, std::optional<T>& value, To&&, From&& from_json) {
        if (const auto found = text.find(key); found != text.end() && !found->is_null()) {
            value = from_json(*found);
        }
    }
};

}  // namespace vml::ipc_json
