// Uniform interface for secondary scorers (VshipBeside, StructuralBeside, and future
// side scorers) that consume frames from a shared decode pass without owning decoding.
#pragma once

#include <functional>

#include "vml/pair_scorer.h"

namespace vml {

class SideScorer {
public:
    virtual ~SideScorer() = default;

    // True if this scorer wants the next decoded frame pair.
    virtual bool takes_next() const = 0;

    // Optional pre-notification of decoder slot indices before add_planes() (used for
    // native 4:2:2/4:4:4 chroma downloads).
    virtual void next_slots(int source_slot, int test_slot) {
        (void)source_slot;
        (void)test_slot;
    }

    // Consumes host-memory planes from HostPairs.
    virtual void add_planes(const FramePlanes& source, const FramePlanes& test) = 0;

    // Consumes GPU decoder slots directly (override when not overlapping with `alongside`).
    virtual void add_decoded(int source_slot, int test_slot) {
        (void)source_slot;
        (void)test_slot;
    }

    // Executes `alongside` and feeds the current decoded pair. By default runs `alongside`
    // first and then add_decoded(); scorers with independent GPU transfer streams (VshipBeside)
    // override this to overlap copies with `alongside`.
    virtual void add_alongside(int source_slot, int test_slot, const std::function<void()>& alongside) {
        alongside();
        add_decoded(source_slot, test_slot);
    }

    // Drains queued work and writes results/failures into the caller's output struct.
    virtual void finish() = 0;
};

}  // namespace vml
