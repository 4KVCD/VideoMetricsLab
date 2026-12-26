#pragma once

#include <nlohmann/json.hpp>

#include <algorithm>
#include <string>
#include <vector>
#include <cstdint>
#include <fstream>
#include <stdexcept>

namespace vml {

// Validate the entire worker file before any score vector is resized.
// Debit the remaining bytes by column to avoid overflowing a product of dimensions.
class ScorePayload {
public:
    explicit ScorePayload(std::ifstream& file) {
        file.seekg(0, std::ios::end);
        const std::streamoff end = file.tellg();
        file.seekg(0);
        if (end < 0 || !file) {
            throw std::runtime_error("Could not measure the worker's score file.");
        }
        remaining_ = static_cast<std::uint64_t>(end);
    }

    static std::size_t count(const nlohmann::json& value) {
        if (!value.is_number_integer() || (!value.is_number_unsigned() && value.get<std::int64_t>() < 0) ||
            value.get<std::uint64_t>() > SIZE_MAX) {
            throw std::runtime_error("Invalid worker score count.");
        }
        return value.get<std::size_t>();
    }

    // A duplicate name would silently replace a column after validating
    // its bytes. Exact columns must refine one of the ordinary scores.
    void column(const std::string& key) {
        if (key.empty() || std::ranges::find(keys_, key) != keys_.end())
            throw std::runtime_error("Empty or duplicate worker score column.");
        keys_.push_back(key);
    }

    void gpu(std::size_t frames, const std::vector<std::string>& keys, const std::vector<std::string>& exact) {
        take(frames, sizeof(int));
        for (const auto& key : keys) {
            column(key);
            take(frames, sizeof(float));
        }
        for (const auto& key : exact) {
            if (std::ranges::count(exact, key) != 1 || std::ranges::find(keys, key) == keys.end())
                throw std::runtime_error("Unexpected exact worker score column.");
            take(frames, sizeof(double));
        }
        finish();
    }

    template<class T>
    static void read(std::ifstream& file, std::size_t count, std::vector<T>& values) {
        values.resize(count);
        if (count && !file.read(reinterpret_cast<char*>(values.data()), static_cast<std::streamsize>(count * sizeof(T))))
            throw std::runtime_error("The worker score file changed during reading.");
    }

    void take(std::size_t entries, std::size_t width) {
        if (entries > remaining_ / width) {
            throw std::runtime_error("Incomplete worker score file.");
        }
        remaining_ -= entries * width;
    }

    void finish() const {
        if (remaining_ != 0) {
            throw std::runtime_error("Unexpected trailing worker scores.");
        }
    }

private:
    std::vector<std::string> keys_;
    std::uint64_t remaining_ = 0;
};

}  // namespace vml
