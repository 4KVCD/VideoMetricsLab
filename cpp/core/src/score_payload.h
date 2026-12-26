#pragma once

#include <nlohmann/json.hpp>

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
    std::uint64_t remaining_ = 0;
};

}  // namespace vml
