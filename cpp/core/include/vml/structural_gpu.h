#pragma once
#include "vml/structural.h"
#include <memory>
#include <optional>
#include <string>

namespace vml {
// The benchmark can override device tuning without changing application settings.
enum class StructuralUpload { automatic, direct, staged, concurrent, pipeline, overlap, wide };
// One persistent compute workspace per comparison. One caller owns the queue.
class StructuralGpu {
public:
    StructuralGpu(int device, unsigned width, unsigned height, StructuralOptions options,
                  StructuralUpload upload = StructuralUpload::automatic, bool separate = false);
    ~StructuralGpu();
    const std::string& name() const;
    bool pipelined() const;
    // Push returns the preceding result in pipelined mode. Drain once at EOF.
    std::optional<StructuralScores> push(const void* source, const void* test);
    std::optional<StructuralScores> drain();
    StructuralScores score(const void* source, const void* test);

private:
    struct State;
    std::unique_ptr<State> state_;
};
}  // namespace vml
