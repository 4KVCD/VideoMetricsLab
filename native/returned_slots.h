// AMF and oneVPL return slots on the consumer thread. Only the producer
// may release the surfaces and make those slots available again.
#pragma once

#include "frame_queue.h"

struct ReturnedSlots : FrameQueue {
    std::deque<int> free_slots;
    std::deque<int> returned;

    void start_slots(int pool) {
        for (int slot = 0; slot < pool; ++slot) free_slots.push_back(slot);
    }

    void return_slot(int slot) {
        std::lock_guard<std::mutex> guard(mutex);
        returned.push_back(slot);
        changed.notify_all();
    }
};

// recycle() owns the backend's surfaces and can take the queue lock itself.
// Wait for a release or stop only after it has finished recycling.
template <class Decoder>
int take_slot(Decoder *d) {
    while (true) {
        recycle(d);
        std::unique_lock<std::mutex> guard(d->mutex);
        if (d->aborted || d->failed) return -1;
        if (!d->free_slots.empty()) {
            int slot = d->free_slots.front();
            d->free_slots.pop_front();
            return slot;
        }
        d->changed.wait(guard, [d] { return !d->free_slots.empty() || !d->returned.empty() || d->aborted || d->failed; });
    }
}
