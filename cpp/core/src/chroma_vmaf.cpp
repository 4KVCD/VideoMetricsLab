#include "vml/chroma_vmaf.h"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <utility>

#include "vml/gpu_vmaf_backend.h"
#include "vml/libvmaf.h"
#include "vml/pair_scorer.h"

namespace vml {

namespace {

// The plane of a 4:2:0 picture (1 U, 2 V) that `key` scores.
int plane_of_key(const std::string& key) {
    if (key == vmaf_u_key) {
        return 1;
    }
    if (key == vmaf_v_key) {
        return 2;
    }
    throw std::invalid_argument(key + " is not a chroma plane's VMAF");
}

}  // namespace

// One plane's VMAF, in a libvmaf context of its own.
struct ChromaVmaf::Plane {
    Plane(const Libvmaf& from, std::string scored, int which) : library(from), key(std::move(scored)), index(which) {}

    const Libvmaf& library;
    std::string key;
    int index = 1;  // the picture's plane: 1 U, 2 V
    LibvmafHandles handles{library};
    unsigned count = 0;
    unsigned step = 1;
    std::size_t row_bytes = 0;  // a chroma row's samples, in bytes

    void add(const VmafPicture& reference, const VmafPicture& distorted) {
        PooledPair pair(library, handles.context);
        copy(reference, pair.reference);
        copy(distorted, pair.distorted);
        pair.score(count);
        ++count;
    }

    // This plane of `from` into the luma of `to`, a picture of its size.
    void copy(const VmafPicture& from, VmafPicture& to) const {
        const auto* source = static_cast<const std::uint8_t*>(from.data[index]);
        auto* target = static_cast<std::uint8_t*>(to.data[0]);
        for (unsigned row = 0; row < to.h[0]; ++row) {
            std::memcpy(target + static_cast<std::ptrdiff_t>(row) * to.stride[0],
                        source + static_cast<std::ptrdiff_t>(row) * from.stride[index], row_bytes);
        }
    }

    std::vector<double> finish() {
        if (count == 0) {
            return {};
        }
        check_libvmaf(library.read_pictures(handles.context, nullptr, nullptr, 0), "Finishing");
        std::vector<double> scores;
        for (unsigned frame = 0; frame < count; frame += step) {
            double score = 0;
            check_libvmaf(library.score_at_index(handles.context, handles.model, &score, frame),
                          "Reading " + key + " for frame " + std::to_string(frame));
            scores.push_back(to_6_decimals(score));
        }
        return scores;
    }
};

bool chroma_vmaf_fits_gpu(int bit_depth, const std::string& model) {
    return bit_depth <= 10 && !gpu_models(true, false, model).empty();  // none for a model file
}

ChromaVmaf::ChromaVmaf(int width, int height, int bit_depth, const std::string& model,
                       const std::vector<std::string>& keys, int n_subsample, int threads) {
    const Libvmaf& library = libvmaf();
    const int chroma_width = width / 2;  // as libvmaf's 4:2:0 pictures hold them
    const int chroma_height = height / 2;
    const int cpu_threads = keys.empty() ? 0 : (std::max(0, threads) + static_cast<int>(keys.size()) - 1) /
                                                   static_cast<int>(keys.size());
    // A pair for each thread and one being filled: a plane of a 4K picture is
    // 4 MB at most.
    const auto pictures = static_cast<unsigned>(2 * (std::max(1, cpu_threads) + 1));
    for (const std::string& key : keys) {
        auto plane = std::make_unique<Plane>(library, key, plane_of_key(key));
        plane->step = static_cast<unsigned>(std::max(1, n_subsample));
        plane->row_bytes = static_cast<std::size_t>(chroma_width) * bytes_per_sample(bit_depth);
        LibvmafHandles& handles = plane->handles;
        handles.start(cpu_threads, n_subsample);
        handles.load(model);
        check_libvmaf(library.use_features_from_model(handles.context, handles.model), "Starting the model's features");
        check_libvmaf(library.preallocate_pictures(
                          handles.context,
                          VmafPictureConfiguration{{static_cast<unsigned>(chroma_width),
                                                    static_cast<unsigned>(chroma_height),
                                                    static_cast<unsigned>(bit_depth), VMAF_PIX_FMT_YUV400P},
                                                   pictures}),
                      "Allocating pictures");
        planes_.push_back(std::move(plane));
    }
}

ChromaVmaf::~ChromaVmaf() = default;

void ChromaVmaf::add(const VmafPicture& reference, const VmafPicture& distorted) {
    for (const std::unique_ptr<Plane>& plane : planes_) {
        plane->add(reference, distorted);
    }
}

std::map<std::string, std::vector<double>> ChromaVmaf::finish() {
    std::map<std::string, std::vector<double>> scores;
    for (const std::unique_ptr<Plane>& plane : planes_) {
        scores.emplace(plane->key, plane->finish());
    }
    return scores;
}

}  // namespace vml
