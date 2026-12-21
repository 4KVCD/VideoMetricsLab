// Dynamic loader and RAII wrappers for the bundled libvmaf-fast library
// (resources/tools/libvmaf), used for Vulkan VMAF score prediction, CUDA VMAF,
// HDR VMAF conversion, and in-process CPU PSNR/SSIM/XPSNR extraction.
//
// Headers come from third_party/libvmaf-fast pinned to the bundled binary's
// commit so struct layouts match exactly.
#pragma once

#include <libvmaf/feature.h>
#include <libvmaf/libvmaf.h>
#include <libvmaf/libvmaf_cuda.h>
#include <libvmaf/picture_gpu_plan.h>

#include <filesystem>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "vml/platform/library.h"

namespace vml {

// Thrown on libvmaf API errors; callers fall back to FFmpeg when appropriate.
class LibvmafError : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

// Throws LibvmafError with `what` if `error != 0`.
void check_libvmaf(int error, const std::string& what);

// Rounds `value` to 6 decimal places to match libvmaf's JSON log output.
double to_6_decimals(double value);

// Dynamically loaded function table for bundled libvmaf-fast.
struct Libvmaf {
    explicit Libvmaf(const std::filesystem::path& path);

    platform::DynamicLibrary library;
    decltype(&::vmaf_version) version;
    decltype(&::vmaf_init) init;
    decltype(&::vmaf_close) close;
    decltype(&::vmaf_model_load) model_load;
    decltype(&::vmaf_model_destroy) model_destroy;
    decltype(&::vmaf_import_feature_score) import_feature_score;
    decltype(&::vmaf_score_at_index) score_at_index;
    // Feature extractors and picture pool (CPU PSNR, SSIM, XPSNR, etc.).
    decltype(&::vmaf_use_feature) use_feature;
    decltype(&::vmaf_feature_dictionary_set) feature_dictionary_set;
    decltype(&::vmaf_feature_dictionary_free) feature_dictionary_free;
    decltype(&::vmaf_preallocate_pictures) preallocate_pictures;
    decltype(&::vmaf_fetch_preallocated_picture) fetch_preallocated_picture;
    decltype(&::vmaf_picture_unref) picture_unref;
    decltype(&::vmaf_picture_wrap) picture_wrap;
    decltype(&::vmaf_read_pictures) read_pictures;
    decltype(&::vmaf_feature_score_at_index) feature_score_at_index;
    // File-based model loading and output (VMAF v1).
    decltype(&::vmaf_model_load_from_path) model_load_from_path;
    decltype(&::vmaf_use_features_from_model) use_features_from_model;
    decltype(&::vmaf_write_output) write_output;
    decltype(&::vmaf_picture_alloc) picture_alloc;
    // Per-frame helper thread pool (used by MS-SSIM and MS-SSIM YUV).
    decltype(&::vmaf_set_helper_threads) set_helper_threads;
    // Optional zimg-backed picture conversion (HDR VMAF).
    decltype(&::vmaf_picture_convert_context_init) picture_convert_context_init = nullptr;
    decltype(&::vmaf_picture_convert) picture_convert = nullptr;
    decltype(&::vmaf_picture_convert_context_close) picture_convert_context_close = nullptr;
    // Optional GPU conversion plan export for Vulkan VMAF v1 (`vv_v1_convert`).
    decltype(&::vmaf_picture_convert_gpu_plan) picture_convert_gpu_plan = nullptr;
    decltype(&::vmaf_picture_convert_gpu_plan_free) picture_convert_gpu_plan_free = nullptr;
    // Optional CUDA VMAF API (nullptr in non-CUDA builds).
    decltype(&::vmaf_cuda_state_init) cuda_state_init = nullptr;
    decltype(&::vmaf_cuda_import_state) cuda_import_state = nullptr;
    decltype(&::vmaf_cuda_preallocate_pictures) cuda_preallocate_pictures = nullptr;
    decltype(&::vmaf_cuda_fetch_preallocated_picture) cuda_fetch_preallocated_picture = nullptr;
};

// RAII owner for a VmafContext and optional VmafModel.
struct LibvmafHandles {
    const Libvmaf& library;
    VmafContext* context = nullptr;
    VmafModel* model = nullptr;

    explicit LibvmafHandles(const Libvmaf& from) : library(from) {}
    ~LibvmafHandles();
    LibvmafHandles(const LibvmafHandles&) = delete;
    LibvmafHandles& operator=(const LibvmafHandles&) = delete;

    // Initializes `context` with `threads` (0 = calling thread) and `n_subsample`.
    void start(int threads, int n_subsample);

    // Loads a model from `file` (destroying on failure).
    void load_model(const std::filesystem::path& file);
    // Loads a `model=` spec via load_vmaf_model().
    void load(std::string_view model);
};

// RAII guard for a reference/distorted VmafPicture pair fetched from a context's
// pool, ensuring unref on early exit so vmaf_close() never deadlocks.
class PooledPair {
public:
    using Fetch = decltype(Libvmaf::fetch_preallocated_picture);  // compatible with CUDA fetch
    // Fetches both pictures using `fetch` (default: CPU pool). Throws LibvmafError on failure.
    PooledPair(const Libvmaf& library, VmafContext* context)
        : PooledPair(library, context, library.fetch_preallocated_picture) {}
    PooledPair(const Libvmaf& library, VmafContext* context, Fetch fetch);
    ~PooledPair();
    PooledPair(const PooledPair&) = delete;
    PooledPair& operator=(const PooledPair&) = delete;
    PooledPair(PooledPair&&) = delete;
    PooledPair& operator=(PooledPair&&) = delete;

    // Transfers ownership of both pictures to vmaf_read_pictures() at `index`
    // (libvmaf unrefs them even on error; throws LibvmafError on failure).
    void score(unsigned index);
    // Submit a second view while retaining pool ownership until both readers finish.
    void share_with(VmafContext* other, unsigned index);

    VmafPicture reference{};
    VmafPicture distorted{};

private:
    const Libvmaf& library_;
    VmafContext* context_;
    bool held_ = true;  // true until score() transfers ownership
};

// Loads a `model=` spec ("version=..." or "path=...") under unique `name`.
// Caller destroys with Libvmaf::model_destroy. Throws LibvmafError.
VmafModel* load_vmaf_model(const Libvmaf& library, std::string_view model, const std::string& name);

// Directory containing the bundled libvmaf library and build metadata.
std::filesystem::path libvmaf_folder();

// Lazily loads and validates the bundled libvmaf-fast singleton (verifies ABI
// compatibility with the headers). Throws LibvmafError on failure.
const Libvmaf& libvmaf();

// Returns the bundled libvmaf-fast release tag (e.g. "v1.5"), or "unknown".
std::string libvmaf_fast_version();

// Non-owning {feature_name, per_frame_values} pair for score prediction.
using FeatureValues = std::pair<std::string, std::span<const double>>;

// Predicts per-frame VMAF scores (rounded to 6 decimals) from precomputed
// `features` using a built-in model `version` (e.g., "vmaf_v0.6.1"). Throws LibvmafError.
std::vector<double> predict_scores(const std::string& version, const std::vector<unsigned>& frames,
                                   const std::vector<FeatureValues>& features);

// Overload predicting from a model file (e.g., VMAF v1).
std::vector<double> predict_model_file_scores(const std::filesystem::path& model, const std::vector<unsigned>& frames,
                                              const std::vector<FeatureValues>& features);

// Encodes `file` for libvmaf's fopen()-based APIs (platform::fopen_path). Throws LibvmafError.
std::string libvmaf_path(const std::filesystem::path& file);

}  // namespace vml
