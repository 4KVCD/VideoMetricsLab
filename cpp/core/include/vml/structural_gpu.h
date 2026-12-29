#pragma once
#include "vml/structural.h"
#include "vml/scoring_adapter.h"
#include <memory>
#include <optional>
#include <string>

namespace vml {
// The benchmark can override device tuning without changing application settings.
enum class StructuralKernel { automatic, reference };
enum class StructuralUpload { automatic, direct, staged, concurrent, pipeline, overlap, wide };
void warm_structural_gpu();
class GpuFrameStream;
// The streams must outlive the scorer and supply tightly packed planar 4:2:0.
struct StructuralInput {
    bool resident = false;
    unsigned depth = 0;
    bool full = false;
};
// One persistent compute workspace per comparison. One caller owns the queue.
class StructuralGpu {
public:
    StructuralGpu(int device, unsigned width, unsigned height, StructuralOptions options,
                  StructuralUpload upload = StructuralUpload::automatic, bool separate = false,
                  StructuralKernel kernel = StructuralKernel::automatic, StructuralInput a = {},
                  StructuralInput b = {});
    ~StructuralGpu();
    const std::string& name() const;
    const ScoringAdapter& adapter() const;
    // Push returns the preceding result in pipelined mode. Drain once at EOF.
    std::optional<StructuralScores> push(const void* source, const void* test);
    void bind(GpuFrameStream& a, GpuFrameStream& b, bool share_slots = false);
    std::optional<StructuralScores> push_planes(int source, int test);
    std::optional<StructuralScores> push_yuv(const StructuralYuv& source, const StructuralYuv& test);
    std::optional<StructuralScores> drain();
    StructuralScores score(const void* source, const void* test);

private:
    struct State;
    std::unique_ptr<State> state_;
};
}  // namespace vml
