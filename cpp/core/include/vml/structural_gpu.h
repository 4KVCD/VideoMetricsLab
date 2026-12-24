#pragma once
#include "vml/structural.h"
#include <memory>
#include <optional>
#include <string>

namespace vml {
// One persistent command buffer and workspace per comparison.
class StructuralGpu {
public:
    StructuralGpu(int device, unsigned width, unsigned height, StructuralOptions options, bool staged = false,
                  bool separate = false, std::optional<bool> parallel = {}, bool pipeline = false);
    ~StructuralGpu();
    const std::string& name() const;
    // Push returns the preceding result in pipelined mode. Drain once at EOF.
    std::optional<StructuralScores> push(const void* source, const void* test);
    std::optional<StructuralScores> drain();
    StructuralScores score(const void* source, const void* test);

private:
    struct State;
    std::unique_ptr<State> state_;
};
}  // namespace vml
