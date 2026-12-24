#include "vml/cpu_pair_scorer.h"

#include <array>
#include <cmath>
#include <cstdio>
#include <new>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <system_error>

#include "vml/butteraugli.h"
#include "vml/jxl_linear.h"
#include "vml/perceptual.h"
#include "vml/perceptual_cpu.h"
#include "vml/python_text.h"
#include "vml/ssimulacra2.h"
#include "vml/structural.h"

namespace vml {
namespace {

// H.273 transfer codes treated as absolute luminance by libjxl.
constexpr int pq_transfer = 16;
constexpr int hlg_transfer = 18;

// Builds the linear-RGB converter for `colour` (jxl_linear.cpp covers all
// transfers and primaries returned by video_colour).
JxlLinearRgb reading_of(const VideoColour& colour) {
    std::optional<JxlLinearRgb> reading =
        JxlLinearRgb::make(colour.transfer, colour.primaries, Ssimulacra2::fused_multiply_add());
    if (!reading) {
        throw std::logic_error("no reading for transfer " + std::to_string(colour.transfer) + " with primaries " +
                               std::to_string(colour.primaries));
    }
    return *reading;
}

// Error reported when allocation fails during setup or per-thread scratch growth.
PerceptualRunError out_of_memory(std::size_t width, std::size_t height) {
    return PerceptualRunError("There is not enough memory to score " + std::to_string(width) + "x" +
                              std::to_string(height) + " pictures with SSIMULACRA2 or Butteraugli.");
}

// Error reported when worker threads cannot be created.
PerceptualRunError no_thread(const std::system_error& error) {
    return PerceptualRunError(std::string("SSIMULACRA2 or Butteraugli could not start its threads: ") + error.what());
}

}  // namespace

float butteraugli_intensity_of(const VideoColour& source, const VideoColour& test) {
    if (!source.hdr() && !test.hdr()) {
        // SDR pairs use the configured intensity target (matching --intensity_target).
        return static_cast<float>(butteraugli_intensity_nits);
    }
    // HDR pairs match butteraugli_main.cc: use the source's target for PQ/HLG, else 80 nits.
    if (source.transfer == pq_transfer || source.transfer == hlg_transfer) {
        return reading_of(source).intensity_target();
    }
    return 80.0f;
}

double as_printed_by_ssimulacra2(double score) {
    std::array<char, 64> printed{};
    std::snprintf(printed.data(), printed.size(), "%.8f", score);
    // Windows formats NaN as "-nan(ind)", which python_float rejects.
    const std::optional<double> rounded = python_float(printed.data());
    if (!rounded || !std::isfinite(*rounded)) {
        throw PerceptualRunError(std::string("ssimulacra2 did not produce a numeric score: ") + printed.data());
    }
    return *rounded;
}

struct CpuPairScorer::State {
    std::vector<std::string> keys;
    std::size_t width = 0;
    std::size_t height = 0;
    std::vector<std::uint16_t> source;
    std::vector<std::uint16_t> test;
    std::optional<Ssimulacra2> ssimulacra2;
    std::optional<Butteraugli> butteraugli;

    StructuralOptions structural;
    StructuralScratch scratch;
    double ssimulacra2_score() {
        return as_printed_by_ssimulacra2(ssimulacra2->score(source.data(), test.data(), width * 3));
    }

    // Accumulate 3-norm bottom-to-top to match libjxl's PFM map order down to the last bit.
    double butteraugli_score() {
        const std::vector<float>& map = butteraugli->distortion_map(source.data(), test.data(), width * 3);
        return butteraugli_norm3_top_row_first(std::span<const float>(map), width, &*butteraugli);
    }
};

CpuPairScorer::CpuPairScorer(const std::vector<std::string>& keys, const VideoColour& source_colour,
                             const VideoColour& test_colour, int width, int height, std::size_t threads)
    : state_(std::make_unique<State>()) {
    State& s = *state_;
    s.keys = keys;
    s.width = static_cast<std::size_t>(width);
    s.height = static_cast<std::size_t>(height);
    const std::size_t rows = s.height;
    s.structural.matrix = source_colour.matrix;
    s.structural.test_matrix = test_colour.matrix;
    s.structural.primaries = source_colour.primaries;
    const JxlLinearRgb source_reading = reading_of(source_colour);
    const JxlLinearRgb test_reading = reading_of(test_colour);
    try {
        s.source.resize(s.width * rows * 3);
        s.test.resize(s.width * rows * 3);
        for (const std::string& key : keys) {
            if (key == "ssimulacra2") {
                s.ssimulacra2.emplace(source_reading, test_reading, s.width, rows, Ssimulacra2::Terms::weighted, threads);
            } else if (key == "butteraugli") {
                s.butteraugli.emplace(source_reading, test_reading, s.width, rows,
                                      butteraugli_intensity_of(source_colour, test_colour), threads);
            } else if (key == "3ssim") {
                s.structural.three = true;
            } else if (key == "hdr_psnr") {
                s.structural.psnr = true;
            } else if (key == "hdr_ssim") {
                s.structural.ssim = true;
            } else if (key == "hdr_ms_ssim") {
                s.structural.multi = true;
            } else {
                throw std::invalid_argument("the in-app engines do not score " + key);
            }
        }
    } catch (const std::bad_alloc&) {
        throw out_of_memory(s.width, s.height);
    } catch (const std::system_error& error) {
        throw no_thread(error);
    }
}

CpuPairScorer::~CpuPairScorer() = default;

std::uint16_t* CpuPairScorer::source_samples() { return state_->source.data(); }

std::uint16_t* CpuPairScorer::test_samples() { return state_->test.data(); }

std::vector<double> CpuPairScorer::score() {
    State& s = *state_;
    std::vector<double> values;
    try {
        const auto& o = s.structural;
        StructuralScores scores;
        if (o.three || o.psnr || o.ssim || o.multi) {
            scores = structural_scores(o, s.source.data(), s.test.data(), s.width, s.height, s.scratch);
        }
        for (const std::string& key : s.keys) {
            if (key == "3ssim") values.push_back(scores.three);
            else if (key == "hdr_psnr") values.push_back(scores.psnr);
            else if (key == "hdr_ssim") values.push_back(scores.ssim);
            else if (key == "hdr_ms_ssim") values.push_back(scores.multi);
            else values.push_back(key == "ssimulacra2" ? s.ssimulacra2_score() : s.butteraugli_score());
        }
    } catch (const std::bad_alloc&) {
        throw out_of_memory(s.width, s.height);  // per-thread scratch growth failed
    }
    return values;
}

}  // namespace vml
