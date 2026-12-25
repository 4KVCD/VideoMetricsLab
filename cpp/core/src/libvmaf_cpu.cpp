#include "vml/libvmaf_cpu.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <initializer_list>
#include <limits>
#include <stdexcept>
#include <string_view>

#include "vml/app_log.h"
#include "vml/beside_scorer.h"
#include "vml/chroma_vmaf.h"
#include "structural_beside.h"
#include "vml/colour.h"
#include "vml/geometry.h"
#include "vml/gpu_cpu_metrics.h"
#include "vml/gpu_decoders.h"
#include "vml/gpu_frames.h"
#include "vml/gpu_plan.h"
#include "vml/hardware_decoding.h"
#include "vml/host_frames.h"
#include "vml/memory_fit.h"
#include "vml/metrics.h"
#include "vml/number_format.h"
#include "vml/pair_pass.h"
#include "vml/python_text.h"

namespace vml {

namespace {

const app_log::Logger logger("vml.libvmaf_cpu");

using Value = CpuFeature::Value;
using enum CpuMetricsCost;
using enum ExtractorStart;

// Wraps a VmafPicture's plane pointers and strides as FramePlanes.
FramePlanes planes_of(const VmafPicture& picture) {
    FramePlanes planes{};
    for (std::size_t plane = 0; plane < planes.size(); ++plane) {
        planes[plane] = {static_cast<const std::uint8_t*>(picture.data[plane]),
                         static_cast<std::ptrdiff_t>(picture.stride[plane])};
    }
    return planes;
}

// Wraps a GPU scorer exception as GpuMetricsFailed for the pass caller to handle.
GpuMetricsFailed gpu_failed(const std::vector<std::string>& metrics, const std::exception& error) {
    return GpuMetricsFailed(metric_labels(metrics, " and ") + " on the GPU failed: " + error.what());
}

// Default libvmaf CAMBI feature name when no options are set (otherwise derived by cambi_feature()).
constexpr std::string_view cambi_default_feature = "Cambi_feature_cambi_score";

// Table mapping metric keys to their libvmaf CPU extractors, feature names, rounding, and cost class.
constexpr std::array<CpuFeature, 25> cpu_features{{
    {"psnr", "psnr", "psnr_y", 6, light, with_options},
    {"ssim", "float_ssim", "float_ssim", 6, light, with_options},
    {"xpsnr", "xpsnr", "xpsnr_y", 4, light, with_options},
    {"psnr_yuv", "psnr", "psnr_y", 6, light, with_options, Value::planes_611, "psnr_cb", "psnr_cr"},
    {"psnr_yuv_mse", "psnr", "psnr_y", 6, light, with_options, Value::planes_611_mse, "psnr_cb", "psnr_cr"},
    {"psnr_yuv_y", "psnr", "psnr_y", 6, light, with_options},
    {"psnr_yuv_u", "psnr", "psnr_cb", 6, light, with_options},
    {"psnr_yuv_v", "psnr", "psnr_cr", 6, light, with_options},
    {"ssim_yuv", "float_ssim", "float_ssim", 6, light, with_options, Value::planes_611, "float_ssim_cb",
     "float_ssim_cr"},
    {"ssim_yuv_y", "float_ssim", "float_ssim", 6, light, with_options},
    {"ssim_yuv_u", "float_ssim", "float_ssim_cb", 6, light, with_options},
    {"ssim_yuv_v", "float_ssim", "float_ssim_cr", 6, light, with_options},
    {"cambi", "cambi", cambi_default_feature, 6, heavy, with_options},
    {"ms_ssim", "float_ms_ssim", "float_ms_ssim", 6, heavy, with_options},
    {"ms_ssim_yuv", "float_ms_ssim", "float_ms_ssim", 6, heavy, with_options, Value::planes_611, "float_ms_ssim_cb",
     "float_ms_ssim_cr"},
    {"ms_ssim_yuv_y", "float_ms_ssim", "float_ms_ssim", 6, heavy, with_options},
    {"ms_ssim_yuv_u", "float_ms_ssim", "float_ms_ssim_cb", 6, heavy, with_options},
    {"ms_ssim_yuv_v", "float_ms_ssim", "float_ms_ssim_cr", 6, heavy, with_options},
    {"psnr_hvs", "psnr_hvs", "psnr_hvs", 6, medium, with_defaults},
    {"psnr_hvs_y", "psnr_hvs", "psnr_hvs_y", 6, medium, with_defaults},
    {"psnr_hvs_u", "psnr_hvs", "psnr_hvs_cb", 6, medium, with_defaults},
    {"psnr_hvs_v", "psnr_hvs", "psnr_hvs_cr", 6, medium, with_defaults},
    {"ciede2000", "ciede", "ciede2000", 6, heavy, with_defaults, Value::delta_e},
    {"vmaf_yuv_u", "", "", 6, light, with_defaults, Value::chroma_vmaf},
    {"vmaf_yuv_v", "", "", 6, light, with_defaults, Value::chroma_vmaf},
}};

// Computes 6:1:1 MSE-weighted PSNR (in dB) from per-plane PSNR values; the common peak cancels out.
double psnr_of_weighted_mse(double y, double cb, double cr) {
    const auto error = [](double psnr) { return std::pow(10.0, -psnr / 10.0); };
    return -10.0 * std::log10((6 * error(y) + error(cb) + error(cr)) / 8);
}

// Combines raw extractor values (`value`, `cb`, `cr`) according to `feature.value`.
double combined(const CpuFeature& feature, double value, double cb, double cr) {
    switch (feature.value) {
    case CpuFeature::Value::planes_611:
        return (6 * value + cb + cr) / 8;
    case CpuFeature::Value::planes_611_mse:
        return psnr_of_weighted_mse(value, cb, cr);
    case CpuFeature::Value::delta_e:
        return std::pow(10.0, (45.0 - value) / 20.0);  // +inf (identical) maps to 0.
    default:
        return value;
    }
}

// Dimension and bit-depth limits enforced by cpu_metrics_unfit(), matching libvmaf's extractors.
constexpr int ms_ssim_smallest_plane = 176;             // 11 * 2^4 for the 5th scale window.
constexpr int cambi_smallest_side = 216;                // CAMBI_MIN_WIDTH_HEIGHT in cambi.c.
constexpr int cambi_largest_width_plus_height = 6092;   // Keeps CAMBI window within its 4226-entry lookup tables.
constexpr int cambi_option_smallest = 144;              // Valid enc_width / enc_height bounds.
constexpr int cambi_option_largest = 7680;
constexpr int psnr_hvs_smallest_side = 16;              // Two 8x8 blocks of 4:2:0 chroma.
constexpr int psnr_hvs_deepest = 12;
constexpr int vmaf_smallest_plane = 32;                 // Minimum VMAF plane dimension (per chroma plane).

// Picture-pool memory budgets for CpuScorer (sized so decoders stay saturated without excess RAM):
// - light (PSNR/SSIM): 200 MB (~6 pairs at 4K 10-bit); XPSNR gets 270 MB (~9 pairs) due to temporal state.
constexpr std::size_t picture_memory = std::size_t{200} << 20;
constexpr std::size_t xpsnr_picture_memory = std::size_t{270} << 20;
// - medium (PSNR-HVS-M): up to 12 threads and 420 MB (~13 pairs at 4K 10-bit).
constexpr int medium_threads = 12;
constexpr std::size_t medium_picture_memory = std::size_t{420} << 20;
// - heavy (MS-SSIM, CAMBI, CIEDE2000, CPU VMAF): 800 MB (~1 pair per thread up to 24 at 4K 10-bit).
constexpr std::size_t heavy_picture_memory = std::size_t{800} << 20;
// Max threads sharing a single MS-SSIM frame pair (1 frame thread + 2 helpers).
constexpr int ms_ssim_threads_per_pair = 3;

bool has(const std::vector<std::string>& metrics, std::string_view key) {
    return std::find(metrics.begin(), metrics.end(), key) != metrics.end();
}

// libvmaf feature extractor name and its key/value options.
using ExtractorOptions = std::vector<std::pair<std::string, std::string>>;
struct Extractor {
    std::string name;
    ExtractorOptions options;
};

// Returns CAMBI's enc_width/enc_height when the test video was upscaled to `width`x`height` and fits CAMBI's bounds.
std::optional<std::pair<int, int>> cambi_encode_size(const CambiInput& cambi, int width, int height) {
    const auto in_range = [](int side) { return side >= cambi_option_smallest && side <= cambi_option_largest; };
    if (cambi.width <= 0 || cambi.height <= 0 || cambi.width > width || cambi.height > height ||
        (cambi.width == width && cambi.height == height) || !in_range(cambi.width) || !in_range(cambi.height)) {
        return std::nullopt;
    }
    return std::pair(cambi.width, cambi.height);
}

// Builds the libvmaf CAMBI feature name for `options`, matching vmaf_feature_name_from_options().
std::string cambi_feature(const ExtractorOptions& options) {
    if (options.empty()) {
        return std::string(cambi_default_feature);
    }
    static const std::map<std::string, std::string, std::less<>> short_names{
        {"enc_bitdepth", "encbd"}, {"enc_height", "ench"}, {"enc_width", "encw"}, {"eotf", "eotf"}};
    std::string name = "cambi";
    for (const auto& [option, value] : options) {
        name += "_" + short_names.at(option) + "_" + value;
    }
    return name;
}

// Builds the deduplicated list of libvmaf extractors for `requested`.
// Fuses luma PSNR into XPSNR (`psnr=true`) when both are requested, and skips luma on PSNR/SSIM when only chroma is needed.
std::vector<Extractor> extractors_for(const std::vector<std::string>& requested, int frame_rate,
                                      const ExtractorOptions& cambi) {
    std::vector<std::string> metrics;
    for (const std::string& metric : requested) {
        if (is_vmaf_model_key(metric)) {
            continue;  // VMAF models register their own features via use_features_from_model().
        }
        if (cpu_feature(metric) == nullptr) {
            throw std::invalid_argument(metric + " is not scored with libvmaf's CPU extractors");
        }
        metrics.emplace_back(scored_by(metric));
    }
    const auto asked = [&requested](std::initializer_list<std::string_view> keys) {
        return std::any_of(keys.begin(), keys.end(), [&requested](std::string_view key) {
            return std::find(requested.begin(), requested.end(), key) != requested.end();
        });
    };
    const bool psnr_yuv = has(metrics, "psnr_yuv") || has(metrics, "psnr_yuv_mse");  // Chroma planes requested.
    const bool ssim_yuv = has(metrics, "ssim_yuv");
    const bool psnr_luma = asked({"psnr", "psnr_yuv", "psnr_yuv_mse", "psnr_yuv_y"});
    const bool ssim_luma = asked({"ssim", "ssim_yuv", "ssim_yuv_y"});
    const bool xpsnr = has(metrics, "xpsnr");
    std::vector<Extractor> extractors;
    if (psnr_yuv || (psnr_luma && !xpsnr)) {
        // Explicitly set both flags because libvmaf's psnr enables chroma by default for 4:2:0.
        extractors.push_back({"psnr", {{"enable_chroma", psnr_yuv ? "true" : "false"},
                                       {"enable_luma", psnr_luma && !xpsnr ? "true" : "false"}}});
    }
    if (ssim_yuv || ssim_luma) {
        extractors.push_back({"float_ssim", {}});
        if (ssim_yuv) {
            extractors.back().options.emplace_back("enable_chroma", "true");
        }
        if (!ssim_luma) {
            extractors.back().options.emplace_back("enable_luma", "false");  // libvmaf-fast extension.
        }
    }
    if (xpsnr) {
        // Default activity weighting uses the reference (first input), matching FFmpeg's xpsnr filter.
        extractors.push_back({"xpsnr", {{"frame_rate", std::to_string(frame_rate)}}});
        if (psnr_luma) {
            extractors.back().options.emplace_back("psnr", "true");
        }
    }
    if (has(metrics, "cambi")) {
        extractors.push_back({"cambi", cambi});
    }
    // MS-SSIM chroma planes share decimated pyramid buffers with luma.
    const bool ms_ssim_yuv = has(metrics, "ms_ssim_yuv");
    if (ms_ssim_yuv || has(metrics, "ms_ssim")) {
        extractors.push_back({"float_ms_ssim", {}});
        if (ms_ssim_yuv) {
            extractors.back().options.emplace_back("enable_chroma", "true");
        }
    }
    for (const std::string& key : requested) {
        const CpuFeature* const feature = cpu_feature(key);
        if (feature == nullptr || feature->extractor.empty()) {
            continue;  // Handled by VMAF models or ChromaVmaf.
        }
        const bool started = std::ranges::any_of(
            extractors, [feature](const Extractor& extractor) { return extractor.name == feature->extractor; });
        if (started || (xpsnr && feature->extractor == "psnr")) {  // Luma PSNR is already folded into XPSNR.
            continue;
        }
        if (feature->start == with_options) {
            throw std::logic_error("extractors_for starts no " + std::string(feature->extractor) + " for " + key);
        }
        extractors.push_back({std::string(feature->extractor), {}});
    }
    return extractors;
}

// RAII guard for a temporary VmafContext.
struct Context {
    const Libvmaf& library;
    VmafContext* context = nullptr;
    ~Context() {
        if (context != nullptr) {
            library.close(context);
        }
    }
};

bool scores_xpsnr_and_psnr() {
    const Libvmaf& library = libvmaf();
    Context made{library};
    // vmaf_init() frees the context on error but leaves the out-pointer non-null; only store it on success.
    VmafContext* context = nullptr;
    check_libvmaf(library.init(&context, VmafConfiguration{VMAF_LOG_LEVEL_ERROR, 0, 1, 0, 0}), "Starting libvmaf");
    made.context = context;
    VmafFeatureDictionary* options = nullptr;
    check_libvmaf(library.feature_dictionary_set(&options, "psnr", "true"), "Setting an option");
    if (library.use_feature(context, "xpsnr", options) != 0) {
        return false;
    }
    check_libvmaf(library.preallocate_pictures(context, VmafPictureConfiguration{{64, 64, 8, VMAF_PIX_FMT_YUV400P}, 2}),
                  "Allocating pictures");
    PooledPair(library, context).score(0);
    check_libvmaf(library.read_pictures(context, nullptr, nullptr, 0), "Finishing");
    double value = 0;
    return library.feature_score_at_index(context, "xpsnr_y", &value, 0) == 0 &&
           library.feature_score_at_index(context, "psnr_y", &value, 0) == 0;
}

}  // namespace

CambiInput cambi_input(const VideoInfo& source, const VideoInfo& distorted,
                       const std::optional<CropBox>& distorted_crop) {
    const auto [width, height] =
        distorted.resample_via ? *distorted.resample_via : content_size(distorted, distorted_crop);
    const std::string transfer = with_shared_colours(source, distorted).second.color_transfer;
    return {width, height, bit_depth(distorted.pix_fmt), ascii_lower(transfer) == "smpte2084"};
}

ExtractorOptions cambi_options(const CambiInput& cambi, int width, int height, int bit_depth) {
    ExtractorOptions options;
    if (cambi.bit_depth > 0 && cambi.bit_depth < bit_depth) {
        options.emplace_back("enc_bitdepth", std::to_string(cambi.bit_depth));
    }
    if (const std::optional<std::pair<int, int>> size = cambi_encode_size(cambi, width, height)) {
        options.emplace_back("enc_height", std::to_string(size->second));
        options.emplace_back("enc_width", std::to_string(size->first));
    }
    if (cambi.pq) {
        options.emplace_back("eotf", "pq");
    }
    return options;
}

const CpuFeature* cpu_feature(std::string_view key) {
    const auto found = std::find_if(cpu_features.begin(), cpu_features.end(),
                                    [&](const CpuFeature& feature) { return feature.key == key; });
    return found == cpu_features.end() ? nullptr : &*found;
}

bool keeps_exact(std::string_view key) {
    const std::string_view metric = scored_by(key);
    return key == "psnr" || key == "ssim" || (key != metric && (metric == "psnr_yuv" || metric == "ssim_yuv"));
}

bool made_of_exact_planes(std::string_view key) {
    return key == "psnr_yuv" || key == "psnr_yuv_mse" || key == "ssim_yuv";
}

double yuv_score(std::string_view key, double y, double u, double v) {
    const CpuFeature* feature = cpu_feature(key);
    if (feature == nullptr || !made_of_exact_planes(key)) {
        throw std::invalid_argument(std::string(key) + " is not made of its planes' scores");
    }
    return python_round(combined(*feature, y, u, v), feature->decimals);
}

bool helpers_share_pairs(std::string_view key) {
    const CpuFeature* feature = cpu_feature(key);
    return feature != nullptr && feature->extractor == "float_ms_ssim";
}

bool cpu_metrics_read_chroma(const std::vector<std::string>& metrics) {
    return std::any_of(metrics.begin(), metrics.end(), [](const std::string& metric) {
        const CpuFeature* feature = cpu_feature(metric);
        // VMAF v1 requires U/V planes (libvmaf returns -22 without them).
        return (feature != nullptr || is_vmaf_model_key(metric)) && metric_definition(metric).reads_chroma;
    });
}

CpuMetricsCost cpu_metrics_cost(const std::vector<std::string>& metrics) {
    CpuMetricsCost cost = CpuMetricsCost::light;
    for (const std::string& key : metrics) {
        if (is_vmaf_model_key(key)) {
            return CpuMetricsCost::heavy;
        }
        if (const CpuFeature* feature = cpu_feature(scored_by(key))) {
            cost = std::max(cost, feature->cost);
        }
    }
    return cost;
}

std::map<std::string, std::string> cpu_metrics_unfit(const std::vector<std::string>& metrics, int width,
                                                     int height, int bit_depth, const CambiInput& cambi) {
    const std::string size = std::to_string(width) + "x" + std::to_string(height);
    const auto square = [](int side) { return std::to_string(side) + "x" + std::to_string(side); };
    std::map<std::string, std::string> unfit;
    for (const std::string& key : metrics) {
        const std::string_view metric = scored_by(key);  // Plane metrics inherit their parent's limits.
        if ((metric == "ms_ssim" && std::min(width, height) < ms_ssim_smallest_plane) ||
            (metric == "ms_ssim_yuv" && std::min(width, height) < 2 * ms_ssim_smallest_plane)) {
            const int side = metric == "ms_ssim" ? ms_ssim_smallest_plane : 2 * ms_ssim_smallest_plane;
            unfit[key] = (metric == "ms_ssim" ? "MS-SSIM" : "MS-SSIM YUV") + std::string(" needs pictures of at least ") +
                         square(side) + "; these are " + size + ".";
        } else if (metric == "cambi") {
            const std::pair<int, int> scored = cambi_encode_size(cambi, width, height).value_or(std::pair(width, height));
            if (std::max(width, height) < cambi_smallest_side ||
                std::max(scored.first, scored.second) < cambi_smallest_side) {
                unfit[key] = "CAMBI needs a video at least " + std::to_string(cambi_smallest_side) +
                             " pixels wide or high.";
            } else if (width + height > cambi_largest_width_plus_height) {
                unfit[key] = "CAMBI is calculated for pictures up to 3840x2160 (width plus height at most " +
                             std::to_string(cambi_largest_width_plus_height) + "); these are " + size + ".";
            }
        } else if (metric == "psnr_hvs" && std::min(width, height) < psnr_hvs_smallest_side) {
            unfit[key] = "PSNR-HVS-M needs pictures of at least " + square(psnr_hvs_smallest_side) +
                         "; these are " + size + ".";
        } else if (metric == "psnr_hvs" && bit_depth > psnr_hvs_deepest) {
            unfit[key] = "PSNR-HVS-M is calculated up to " + std::to_string(psnr_hvs_deepest) +
                         " bits; these videos are compared at " + std::to_string(bit_depth) + ".";
        } else if (is_chroma_vmaf(key) && std::min(width / 2, height / 2) < vmaf_smallest_plane) {
            unfit[key] = "VMAF YUV needs pictures of at least " + square(2 * vmaf_smallest_plane) +
                         " (chroma planes of " + square(vmaf_smallest_plane) + "); these are " + size + ".";
        } else if (metric == "ciede2000" && bit_depth != 8 && bit_depth != 10 && bit_depth != 12 && bit_depth != 16) {
            unfit[key] = "CIEDE2000 is calculated at 8, 10, 12 or 16 bits; these videos are compared at " +
                         std::to_string(bit_depth) + ".";
        }
    }
    return unfit;
}

std::string cpu_library_build() { return "libvmaf-fast " + libvmaf_fast_version() + " (CPU)"; }

CpuScorer::CpuScorer(int width, int height, int bit_depth, std::vector<std::string> metrics, int n_subsample,
                     const CpuPart& how, const std::vector<std::pair<std::string, std::string>>& vmaf_models,
                     GpuFrameStream* shared_decoder)
    : library_(libvmaf()), metrics_(std::move(metrics)), step_(static_cast<unsigned>(std::max(1, n_subsample))) {
    const int threads = std::max(0, how.threads);
    odd_ = width % 2 != 0 || height % 2 != 0;
    sample_ = bytes_per_sample(bit_depth);
    packed_ = PackedFrame(width, height, bit_depth);
    frame_bytes_ = packed_.bytes();
    const ExtractorOptions cambi_with = cambi_options(how.cambi, width, height, bit_depth);
    start_gpu(width, height, bit_depth, how, cambi_with, shared_decoder);
    // libvmaf applies one interval to both extractors. Keep every XPSNR pair,
    // feeding only selected luma planes to a small independent SSIM context.
    if (step_ == 1 && how.ssim_step > 1 && has(libvmaf_metrics_, "xpsnr") && has(libvmaf_metrics_, "ssim")) {
        ssim_step_ = static_cast<unsigned>(how.ssim_step);
        sampled_ssim_.emplace(library_);
        sampled_ssim_->start(1, 1);
        check_libvmaf(library_.use_feature(sampled_ssim_->context, "float_ssim", nullptr), "Starting sampled SSIM");
        std::erase(libvmaf_metrics_, "ssim");
    }
    // Run VMAF YUV U/V in dedicated ChromaVmaf contexts when not handled on GPU.
    std::vector<std::string> chroma_vmaf;
    std::ranges::copy_if(libvmaf_metrics_, std::back_inserter(chroma_vmaf), is_chroma_vmaf);
    if (!chroma_vmaf.empty()) {
        chroma_vmaf_ = std::make_unique<ChromaVmaf>(width, height, bit_depth, how.vmaf_model, chroma_vmaf, n_subsample,
                                                    threads);
        std::erase_if(libvmaf_metrics_, is_chroma_vmaf);
    }
    // Allocate chroma planes if any CPU metric or host-fed GPU metric reads them.
    chroma_ = chroma_vmaf_ || cpu_metrics_read_chroma(libvmaf_metrics_) ||
              (gpu_ && !gpu_->takes_shared() && cpu_metrics_read_chroma(gpu_->metrics()));
    decoded_bytes_ = chroma_ ? frame_bytes_ : static_cast<std::size_t>(width) * static_cast<std::size_t>(height) * sample_;
    const CpuThreads split = cpu_threads(width, height, bit_depth, threads, libvmaf_metrics_, chroma_);
    // Each context can retain two different history frames. Leave one
    // additional pair available so the decoder can always make progress.
    const int pairs = sampled_ssim_ ? std::max(5, split.pairs) : split.pairs;
    const VmafConfiguration configuration{VMAF_LOG_LEVEL_ERROR, split.frame_threads, step_, 0, 0};
    VmafContext* context = nullptr;
    check_libvmaf(library_.init(&context, configuration), "Starting libvmaf");
    context_ = context;
    try {
        check_libvmaf(library_.set_helper_threads(split.helpers), "Starting libvmaf's helper threads");
        cambi_feature_ = cambi_feature(cambi_with);
        for (const Extractor& extractor : extractors_for(libvmaf_metrics_, how.frame_rate, cambi_with)) {
            VmafFeatureDictionary* options = nullptr;
            for (const auto& [key, value] : extractor.options) {
                if (library_.feature_dictionary_set(&options, key.c_str(), value.c_str()) != 0) {
                    library_.feature_dictionary_free(&options);
                    throw LibvmafError("Setting " + extractor.name + "'s " + key + " failed");
                }
            }
            // Ownership of `options` transfers to vmaf_use_feature().
            check_libvmaf(library_.use_feature(context_, extractor.name.c_str(), options),
                          "Starting " + extractor.name);
        }
        for (const std::string& key : libvmaf_metrics_) {
            if (!is_vmaf_model_key(key)) {
                continue;
            }
            const auto given = std::find_if(vmaf_models.begin(), vmaf_models.end(),
                                            [&key](const auto& model) { return model.first == key; });
            if (given == vmaf_models.end()) {
                throw std::invalid_argument(key + " is asked for without its model");
            }
            models_.emplace_back(key, load_vmaf_model(library_, given->second, key));
            check_libvmaf(library_.use_features_from_model(context_, models_.back().second),
                          "Starting " + key + "'s features");
        }
        const VmafPictureConfiguration pool{
            {static_cast<unsigned>(width), static_cast<unsigned>(height), static_cast<unsigned>(bit_depth),
             chroma_ ? VMAF_PIX_FMT_YUV420P : VMAF_PIX_FMT_YUV400P},
            static_cast<unsigned>(2 * pairs)};
        check_libvmaf(library_.preallocate_pictures(context_, pool), "Allocating pictures");
    } catch (...) {
        release();
        throw;
    }
}

CpuScorer::~CpuScorer() { release(); }

std::vector<std::string> CpuScorer::gpu_metrics() const {
    return gpu_ ? gpu_->metrics() : std::vector<std::string>{};
}

bool CpuScorer::takes_shared() const { return gpu_ && gpu_->takes_shared(); }

void CpuScorer::start_gpu(int width, int height, int bit_depth, const CpuPart& how, const ExtractorOptions& cambi_with,
                          GpuFrameStream* shared_decoder) {
    libvmaf_metrics_ = metrics_;
    if (!how.gpu) {
        return;
    }
    std::vector<std::string> wanted = gpu_metrics_of(metrics_, cambi_with, how.kept_on_cpu);
    if (how.vmaf_on_vulkan && chroma_vmaf_fits_gpu(bit_depth, how.vmaf_model)) {
        std::ranges::copy_if(metrics_, std::back_inserter(wanted), is_chroma_vmaf);
    }
    if (wanted.empty()) {
        return;
    }
    try {
        gpu_ = std::make_unique<GpuMetricsScorer>(width, height, bit_depth, *how.gpu, wanted, static_cast<int>(step_),
                                                  cambi_with, how.vmaf_model, shared_decoder, how.frame_rate);
    } catch (const LibvmafError& error) {  // Includes VmafVulkanError.
        if (memory_refused(error) == true) {
            // Propagate OOM so the pass caller can retry alone on the GPU before falling back to CPU.
            throw gpu_failed(wanted, error);
        }
        logger.warning(metric_labels(wanted, " and ") + " are calculated on the CPU: " + error.what());
        return;
    }
    for (const std::string& key : gpu_->metrics()) {
        std::erase(libvmaf_metrics_, key);
    }
    logger.info(metric_labels(gpu_->metrics(), " and ") + " on the GPU");
}

void CpuScorer::release() {
    sampled_ssim_.reset();  // Release shared pictures before closing their pool.
    // Unpin CUDA-registered host buffers before vmaf_close() frees the underlying VmafPictures.
    for (const auto& [address, stream] : pinned_) {
        if (stream != nullptr) {
            stream->unpin(address);
        }
    }
    pinned_.clear();
    for (const auto& [key, model] : models_) {
        library_.model_destroy(model);
    }
    models_.clear();
    if (context_ != nullptr) {
        library_.close(context_);
        context_ = nullptr;
    }
    // Tear down helper threads and their scratch buffers (matters for in-process callers).
    library_.set_helper_threads(0);
}

void CpuScorer::score(PooledPair& pair) {
    if (sampled_ssim_ && count_ % ssim_step_ == 0) {
        pair.share_with(sampled_ssim_->context, count_ / ssim_step_);
    }
    // Feed every frame to ChromaVmaf (needed for temporal motion) and to host-fed GPU metrics.
    if (chroma_vmaf_) {
        chroma_vmaf_->add(pair.reference, pair.distorted);
    }
    if (gpu_ && !gpu_->takes_shared()) {  // Shared GPU metrics already received the pair in add_decoded().
        give_gpu([&] { gpu_->add(planes_of(pair.reference), planes_of(pair.distorted)); });
    }
    if (!libvmaf_metrics_.empty()) {
        pair.score(count_);
    }
    ++count_;
}

void CpuScorer::give_gpu(const std::function<void()>& give) {
    try {
        give();
    } catch (const GpuDecodeFailedError&) {
        throw;  // Propagate decoder failures directly rather than misattributing them to GPU metrics.
    } catch (const std::exception& error) {
        throw gpu_failed(gpu_->metrics(), error);
    }
}

bool CpuScorer::gpu_alone() const { return gpu_ && !chroma_vmaf_ && libvmaf_metrics_.empty(); }

void CpuScorer::fill(VmafPicture& picture, const FramePlanes& frame) const {
    if (chroma_) {
        fill_picture(picture, frame, sample_, {0, 1, 2});
    } else {
        fill_picture(picture, frame, sample_, {0});
    }
}

bool CpuScorer::laid_out_packed(const VmafPicture& picture) const {
    const auto row_bytes = [&](int plane) { return static_cast<std::ptrdiff_t>(picture.w[plane] * sample_); };
    if (picture.stride[0] != row_bytes(0)) {
        return false;
    }
    if (!chroma_) {
        return true;
    }
    // vmaf_picture_alloc() packs planes contiguously; odd widths round chroma down, unlike PackedFrame (which rounds up).
    const auto* y = static_cast<const std::uint8_t*>(picture.data[0]);
    const auto* u = static_cast<const std::uint8_t*>(picture.data[1]);
    const auto* v = static_cast<const std::uint8_t*>(picture.data[2]);
    return !odd_ && picture.stride[1] == row_bytes(1) && picture.stride[2] == row_bytes(2) &&
           u == y + picture.stride[0] * picture.h[0] && v == u + picture.stride[1] * picture.h[1];
}

void CpuScorer::add(std::span<const std::uint8_t> reference, std::span<const std::uint8_t> distorted) {
    if (std::min(reference.size(), distorted.size()) < frame_bytes_) {
        throw LibvmafError("frame " + std::to_string(count_) + " is shorter than a picture");
    }
    add_planes(packed_.planes(reference.data()), packed_.planes(distorted.data()));
}

void CpuScorer::add_planes(const FramePlanes& reference, const FramePlanes& distorted) {
    if (takes_shared()) {
        throw std::logic_error("the GPU's metrics take the decoders' pictures: the pairs go to add_decoded");
    }
    if (gpu_alone()) {
        // Copy directly from caller planes into GPU scorer without allocating a VmafPicture.
        give_gpu([&] { gpu_->add(reference, distorted); });
        ++count_;
        return;
    }
    PooledPair pair(library_, context_);
    // Copy reference and distorted planes in parallel.
    side_.both([&] { fill(pair.reference, reference); }, [&] { fill(pair.distorted, distorted); });
    score(pair);
}

void CpuScorer::add_decoded(GpuFrameStream& reference, int reference_slot, GpuFrameStream& test, int test_slot) {
    add_decoded(reference, reference_slot, test, test_slot, nullptr);
}

void CpuScorer::add_decoded(GpuFrameStream& reference, int reference_slot, GpuFrameStream& test, int test_slot,
                            const std::function<void(Plane, Plane)>& also) {
    const bool shared = takes_shared();
    if (shared) {
        give_gpu([&] { gpu_->add_shared(reference, reference_slot, test, test_slot); });
    }
    const bool only_gpu_reads = !also && gpu_alone();
    if (only_gpu_reads && (shared || give_gpu_alone(reference, reference_slot, test, test_slot))) {
        ++count_;
        return;
    }
    PooledPair pair(library_, context_);
    // Download only the sides needed (e.g. reference-only on skipped subsample frames when only GPU metrics run).
    const bool reads_reference = !only_gpu_reads || gpu_->reads_reference();
    const bool reads_test = !only_gpu_reads || gpu_->scores_next();
    if (reads_reference && reads_test) {
        download_both(pair.reference, reference, reference_slot, pair.distorted, test, test_slot);
    } else if (reads_reference) {
        download(pair.reference, reference, reference_slot, 0);
    } else {
        download(pair.distorted, test, test_slot, 1);
    }
    if (also) {
        const auto plane = [](const VmafPicture& picture) {
            return Plane{static_cast<const std::uint8_t*>(picture.data[0]),
                         static_cast<std::ptrdiff_t>(picture.stride[0])};
        };
        also(plane(pair.reference), plane(pair.distorted));
    }
    score(pair);
}

bool CpuScorer::give_gpu_alone(GpuFrameStream& reference, int reference_slot, GpuFrameStream& test, int test_slot) {
    if (!gpu_->reads_next()) {
        give_gpu([&] { gpu_->add({}, {}); });
        return true;
    }
    if (reference.gives_planes() && test.gives_planes()) {
        // Feed directly from software decoder slot planes without copying into a VmafPicture.
        give_gpu([&] { gpu_->add(reference.slot_planes(reference_slot), test.slot_planes(test_slot)); });
        return true;
    }
    // NVIDIA decoders download into CUDA-pinned VmafPictures instead (handled by download()).
    const auto pins = [](const GpuFrameStream& stream) { return gpu_decoder(stream.backend()).cuda_copies; };
    if (!gpu_->takes_luma_alone() || pins(reference) || pins(test)) {
        return false;
    }
    // Write luma directly into the GPU scorer's staging buffers.
    const Plane packed = packed_.luma(nullptr);
    const auto row_bytes = static_cast<std::size_t>(packed.stride);
    const auto write = [&](GpuFrameStream& stream, int slot, std::uint8_t* plane) {
        if (stream.gives_planes()) {
            copy_rows(stream.slot_planes(slot)[0], row_bytes, decoded_bytes_ / row_bytes, plane, packed.stride);
        } else {
            stream.download(slot, {plane, decoded_bytes_});
        }
    };
    give_gpu([&] {
        gpu_->add_decoded([&](std::uint8_t* reference_plane, std::uint8_t* test_plane) {
            side_.both([&] { write(reference, reference_slot, reference_plane); },
                       [&] { write(test, test_slot, test_plane); });
        });
    });
    return true;
}

void CpuScorer::download_both(VmafPicture& reference_picture, GpuFrameStream& reference, int reference_slot,
                              VmafPicture& distorted_picture, GpuFrameStream& test, int test_slot) {
    side_.both([&] { download(reference_picture, reference, reference_slot, 0); },
               [&] { download(distorted_picture, test, test_slot, 1); });
}

void CpuScorer::download(VmafPicture& picture, GpuFrameStream& stream, int slot, std::size_t which) {
    void* const address = picture.data[0];
    // NVIDIA's decoder rounds odd chroma dimensions up, exceeding libvmaf's rounded-down chroma planes.
    if (gpu_decoder(stream.backend()).cuda_copies && !(chroma_ && odd_)) {
        {
            const std::lock_guard lock(pinned_mutex_);  // Guard against concurrent reference/test downloads.
            if (!pinned_.contains(address)) {
                // Pin the contiguous Y(+U+V) allocation from vmaf_picture_alloc().
                const std::uint64_t bytes = static_cast<std::uint64_t>(picture.stride[0]) * picture.h[0] +
                                            (chroma_ ? 2 * static_cast<std::uint64_t>(picture.stride[1]) * picture.h[1]
                                                     : 0);
                pinned_[address] = stream.pin(address, bytes) ? &stream : nullptr;
            }
        }
        // One DMA for contiguous YUV. Keep pitched transfers for padded rows
        // and luma-only reads, which can be smaller than the decoder slot.
        if (chroma_ && laid_out_packed(picture)) {
            stream.download(slot, {static_cast<std::uint8_t*>(address), decoded_bytes_});
        } else if (chroma_) {
            stream.download_planes(slot, {address, picture.data[1], picture.data[2]},
                                   {picture.stride[0], picture.stride[1], picture.stride[2]});
        } else {
            stream.download_planes(slot, {address, nullptr, nullptr}, {picture.stride[0], 0, 0});
        }
    } else if (stream.gives_planes()) {
        fill(picture, stream.slot_planes(slot));  // Single copy directly from decoder planes.
    } else if (laid_out_packed(picture)) {
        stream.download(slot, {static_cast<std::uint8_t*>(address), decoded_bytes_});
    } else {
        std::vector<std::uint8_t>& staging = staging_[which];
        staging.resize(decoded_bytes_);
        stream.download(slot, staging);
        fill(picture, packed_.planes(staging.data()));
    }
}

PairScores CpuScorer::finish() {
    PairScores result;
    if (count_ == 0) {
        for (const std::string& metric : metrics_) {
            result.by_metric.emplace_back(metric, std::vector<double>());
        }
        return result;
    }
    if (!libvmaf_metrics_.empty()) {
        check_libvmaf(library_.read_pictures(context_, nullptr, nullptr, 0), "Finishing");
    }
    // Collect GPU and CPU chroma-VMAF results (one score per subsampled frame).
    std::map<std::string, std::vector<double>> on_gpu;
    if (gpu_) {
        give_gpu([&] { on_gpu = gpu_->finish(); });
    }
    std::map<std::string, std::vector<double>> chroma_vmaf;
    if (chroma_vmaf_) {
        chroma_vmaf = chroma_vmaf_->finish();
    }
    for (unsigned frame = 0; frame < count_; frame += step_) {
        result.frames.push_back(frame);
    }
    for (const std::string& metric : metrics_) {
        if (sampled_ssim_ && metric == "ssim") {
            // Match the full-rate child protocol. The parent discards padding
            // at the requested interval, including in the unrounded column.
            VmafContext* sampled = sampled_ssim_->context;
            check_libvmaf(library_.read_pictures(sampled, nullptr, nullptr, 0), "Finishing sampled SSIM");
            std::vector<double> column(count_, std::numeric_limits<double>::quiet_NaN());
            auto& exact = result.exact[metric];
            exact = column;
            for (unsigned i = 0; i < count_; i += ssim_step_) {
                check_libvmaf(library_.feature_score_at_index(sampled, "float_ssim", &exact[i], i / ssim_step_),
                              "Reading sampled SSIM");
                column[i] = python_round(exact[i], cpu_feature(metric)->decimals);
            }
            result.by_metric.emplace_back(metric, std::move(column));
            continue;
        }
        const auto model = std::find_if(models_.begin(), models_.end(),
                                        [&metric](const auto& loaded) { return loaded.first == metric; });
        if (model != models_.end()) {
            std::vector<double> column;
            column.reserve(result.frames.size());
            for (const unsigned frame : result.frames) {
                double score = 0;
                check_libvmaf(library_.score_at_index(context_, model->second, &score, frame),
                              "Reading " + metric + " for frame " + std::to_string(frame));
                if (column.empty()) {
                    app_log::Logger("vml.benchmark").info("First VMAF prediction available");
                }
                column.push_back(to_6_decimals(score));  // Match libvmaf JSON log precision.
            }
            result.by_metric.emplace_back(metric, std::move(column));
            continue;
        }
        const CpuFeature& feature = *cpu_feature(metric);
        const bool metric_on_gpu = gpu_ && has(gpu_->metrics(), metric);
        if (metric_on_gpu) {
            result.features_on_gpu.push_back(metric);
        }
        if (feature.value == Value::chroma_vmaf) {
            std::vector<double>& column = (metric_on_gpu ? on_gpu : chroma_vmaf).at(metric);
            if (column.size() != result.frames.size()) {
                throw LibvmafError(metric + " has " + std::to_string(column.size()) + " scores for " +
                                   std::to_string(result.frames.size()) + " frames");
            }
            result.by_metric.emplace_back(metric, std::move(column));  // Already rounded to 6 decimals.
            continue;
        }
        const auto read = [&](std::string_view feature_name, unsigned frame) {
            if (metric_on_gpu) {
                // GPU results use libvmaf feature names except CAMBI, which is keyed as "cambi".
                return on_gpu.at(metric == "cambi" ? metric : std::string(feature_name)).at(frame / step_);
            }
            const std::string name(feature_name);
            double value = 0;
            check_libvmaf(library_.feature_score_at_index(context_, name.c_str(), &value, frame),
                          "Reading " + name + " for frame " + std::to_string(frame));
            return value;
        };
        std::vector<double> column;
        column.reserve(result.frames.size());
        const bool exact = keeps_exact(metric);
        std::vector<double> exact_column;
        exact_column.reserve(exact ? result.frames.size() : 0);
        const bool of_planes = feature.value == Value::planes_611 || feature.value == Value::planes_611_mse;
        const std::string_view name = metric == "cambi" ? std::string_view(cambi_feature_) : feature.feature;
        for (const unsigned frame : result.frames) {
            // Combine at full precision, then round once.
            const double value = combined(feature, read(name, frame), of_planes ? read(feature.cb, frame) : 0.0,
                                          of_planes ? read(feature.cr, frame) : 0.0);
            column.push_back(python_round(value, feature.decimals));
            if (exact) {
                exact_column.push_back(value);
            }
        }
        result.by_metric.emplace_back(metric, std::move(column));
        if (exact) {
            result.exact.emplace(metric, std::move(exact_column));
        }
    }
    return result;
}

bool cpu_scores_xpsnr() {
    static const bool answer = [] {
        try {
            return scores_xpsnr_and_psnr();
        } catch (const LibvmafError&) {
            return false;
        }
    }();
    return answer;
}

int cpu_pairs(int width, int height, int bit_depth, int threads, bool xpsnr, bool chroma, CpuMetricsCost cost) {
    // Match vmaf_picture_alloc() 32-sample row alignment.
    const auto plane = [&](int w, int h) {
        return static_cast<std::size_t>((w + 31) & ~31) * static_cast<std::size_t>(h) * bytes_per_sample(bit_depth);
    };
    const std::size_t picture = plane(width, height) + (chroma ? 2 * plane(width / 2, height / 2) : 0);
    threads = std::max(1, threads);
    std::size_t luma_memory = xpsnr ? xpsnr_picture_memory : picture_memory;
    int busy = std::min(8, threads);
    if (cost == CpuMetricsCost::medium) {
        luma_memory = medium_picture_memory;
        busy = std::min(medium_threads, threads);
    } else if (cost == CpuMetricsCost::heavy) {
        luma_memory = heavy_picture_memory;
        busy = threads;
    }
    const std::size_t memory = chroma ? luma_memory * 3 / 2 : luma_memory;
    const auto fit = static_cast<long long>(memory / (2 * picture));
    const long long wanted = busy + 1;
    return static_cast<int>(std::max(2LL, std::min(wanted, fit))) + (xpsnr ? 1 : 0);
}

int automatic_cpu_threads(const std::vector<std::string>& keys, unsigned logical, unsigned physical) {
    // Not measured, so left alone: fewer cores, and processors that mix cores with one and two threads.
    constexpr unsigned fewest_cores = 8;
    const bool two_threads_a_core = physical >= fewest_cores && logical == 2 * physical;
    const bool ms_ssim_alone = !keys.empty() && std::all_of(keys.begin(), keys.end(), helpers_share_pairs);
    return static_cast<int>(two_threads_a_core && ms_ssim_alone ? logical * 3 / 4 : logical);
}

CpuThreads cpu_threads(int width, int height, int bit_depth, int threads, const std::vector<std::string>& metrics,
                       bool chroma) {
    threads = std::max(0, threads);
    // When all metrics run on GPU, pairs are released immediately after copy; 2 pairs suffice.
    if (metrics.empty()) {
        return {2, static_cast<unsigned>(std::min(threads, 2)), 0};
    }
    // For MS-SSIM alone, split threads as 1 frame thread + 2 helpers per pair to roughly halve peak RAM
    // (each frame thread allocates its own MS-SSIM buffers). Other metrics are not helper-split.
    const bool ms_ssim_alone = std::all_of(metrics.begin(), metrics.end(), helpers_share_pairs);
    const int busy = ms_ssim_alone ? (threads + ms_ssim_threads_per_pair - 1) / ms_ssim_threads_per_pair : threads;
    const int pairs = cpu_pairs(width, height, bit_depth, busy, has(metrics, "xpsnr"), chroma,
                                cpu_metrics_cost(metrics));
    // Never spawn more frame threads than pairs (each thread retains ~100 MB of extractor buffers at 4K).
    const int frame_threads = std::min(busy, pairs);
    // Assign leftover threads as MS-SSIM helpers (also helps mixed runs when memory caps pair count at 8K).
    const bool ms_ssim = std::any_of(metrics.begin(), metrics.end(), helpers_share_pairs);
    const int helpers = ms_ssim ? threads - frame_threads : 0;
    return {pairs, static_cast<unsigned>(frame_threads), static_cast<unsigned>(helpers)};
}

void fill_picture(VmafPicture& picture, const FramePlanes& frame, std::size_t sample,
                  std::initializer_list<int> planes) {
    for (const int plane : planes) {
        const Plane& from = frame[static_cast<std::size_t>(plane)];
        const std::size_t row_bytes = picture.w[plane] * sample;
        auto* target = static_cast<std::uint8_t*>(picture.data[plane]);
        const auto stride = static_cast<std::size_t>(picture.stride[plane]);
        for (std::size_t row = 0; row < picture.h[plane]; ++row) {
            std::memcpy(target + row * stride, from.data + static_cast<std::ptrdiff_t>(row) * from.stride, row_bytes);
        }
    }
}

PairScores score_decoded_cpu(const PairRequest& request, const GpuPlan& plan) {
    const std::vector<std::string> metrics = plan_keys(plan);
    const bool has_side = request.vship != nullptr || request.structural != nullptr;
    const bool need_chroma = cpu_metrics_read_chroma(metrics) || request.vship != nullptr ||
                             (request.structural != nullptr && !request.structural->luma_only());
    std::vector<DecodePlan> plans = pair_plans(request, !need_chroma);
    // Use vvdec-vulkan for VVC when requested; enable handover when Vship shares this pass.
    const StreamChoice choice = plain_streams(plans, request.want_vvdec, request.vship != nullptr);
    PairStreams streams(request, std::move(plans), choice);
    GpuFrameStream& test = streams.test();
    GpuFrameStream& reference = streams.reference();
    // Allow zero-copy GPU handover to Vulkan extra metrics when both streams share NVIDIA GPU memory.
    const bool shared_gpu = plan.cpu.gpu && !choice.vvdec.any() && test.shares_gpu_memory_with(reference);
    // When side scorers (Vship/Structural) share a non-NVIDIA/host pass, download once via HostPairs
    // so every scorer reads the same host planes without redundant downloads.
    const bool host_pairs = choice.vvdec.any() || (has_side && !shared_gpu);
    const bool may_share = shared_gpu && !host_pairs;
    // Declared after `streams` so it unpins/unimports memory before decoders close.
    CpuScorer scorer(request.size.first, request.size.second, request.bit_depth, metrics, request.n_subsample,
                     plan.cpu, plan.models, may_share ? &test : nullptr);
    if (plan.on_gpu_metrics) {
        plan.on_gpu_metrics(scorer.metric_keys(), scorer.gpu_metrics());
    }
    std::optional<BesideScorer> beside;
    start_vship_beside(beside, request, reference, test, host_pairs);
    start_structural_beside(beside, request, reference, test, host_pairs);
    // Declared last so its side thread joins and unpins before `scorer` and `beside` destroy.
    std::optional<HostPairs> pairs;
    if (host_pairs) {
        pairs.emplace(reference, streams.reference_plan(), test, streams.test_plan());
    }
    streams.run([&](int test_slot, int reference_slot) {
        if (pairs) {
            pairs->score(reference_slot, test_slot, scorer, beside ? &*beside : nullptr);
        } else if (beside) {
            beside->add_decoded_alongside(reference, reference_slot, test, test_slot,
                                          [&] { scorer.add_decoded(reference, reference_slot, test, test_slot); });
        } else {
            scorer.add_decoded(reference, reference_slot, test, test_slot);
        }
    });
    if (beside) {
        (void)beside->finish();
    }
    return scorer.finish();
}

}  // namespace vml
