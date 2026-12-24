#pragma once
#include "vml/structural.h"
#include <memory>
#include <string>

namespace vml {
// One persistent command buffer and workspace per comparison.
class StructuralGpu {
public:
    StructuralGpu(int device, unsigned width, unsigned height, StructuralOptions options, bool staged = false,
                  bool separate = false, bool parallel = false);
    ~StructuralGpu();
    const std::string& name() const;
    StructuralScores score(const void* source, const void* test);

private:
    struct State;
    std::unique_ptr<State> state_;
};
}  // namespace vml
