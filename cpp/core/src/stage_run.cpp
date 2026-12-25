#include "stage_run.h"

#include <bit>

namespace vml {
namespace {

// Looks at `change_` before sleeping: about 10 to 50 us, longer than most tasks take.
constexpr int kSpins = 2000;

// Task i of stage s prefers thread (s + i) % threads. Returns the tasks that prefer `thread`, of stages 0 to threads - 1;
// from there on it repeats.
std::vector<std::uint64_t> home_tasks(std::size_t thread, std::size_t threads) {
    std::vector<std::uint64_t> homes(threads);
    for (std::size_t s = 0; s < threads; ++s) {
        for (std::size_t i = (thread + threads - s) % threads; i < StageRun::kMostTasks; i += threads) {
            homes[s] |= std::uint64_t{1} << i;
        }
    }
    return homes;
}

}  // namespace

StageRun::StageRun(const std::vector<Stage>& stages)
    : stages_(stages), steps_(stages.empty() ? 0 : stages.front().tasks.size()), progress_(stages.size()) {}

void StageRun::run(RowPool& pool, const Task& task) {
    if (steps_ == 0) return;
    if (pool.threads() == 1) {
        run_on_one_thread(task);
        return;
    }
    for (Progress& stage : progress_) {
        stage.done = 0;
        stage.open = false;
        stage.unclaimed.store(0, std::memory_order_relaxed);  // tasks may be left of a run that failed
    }
    unfinished_stages_ = stages_.size();
    failure_ = nullptr;
    over_.store(false);
    {
        const std::lock_guard lock(lock_);
        open_steps();
    }
    // One call per thread. A thread that comes late finds the others at work, or nothing left to do.
    pool.run_each(pool.threads(), [&](std::size_t thread) { work(thread, pool.threads(), task); });
    if (failure_) std::rethrow_exception(failure_);
}

// Step by step: what a step waits for was done in the steps before it.
void StageRun::run_on_one_thread(const Task& task) const {
    for (std::size_t k = 0; k < steps_; ++k) {
        for (std::size_t s = stages_.size(); s-- > 0;) {
            for (std::size_t i = 0; i < stages_[s].tasks[k]; ++i) task(s, k, i);
        }
    }
}

void StageRun::work(std::size_t thread, std::size_t threads, const Task& task) {
    const std::vector<std::uint64_t> homes = home_tasks(thread, threads);
    std::optional<Claim> claim;
    for (;;) {
        // Read before the look for something to do: whatever happens after that look then counts as a change.
        const std::uint32_t change = change_.load();
        if (over_.load()) return;
        if (claim) claim = claim_again(*claim);
        if (!claim) claim = claim_task(homes);
        if (!claim) {
            wait_past(change);
            continue;
        }
        try {
            task(claim->stage, claim->step, claim->task);
        } catch (...) {
            {
                const std::lock_guard lock(lock_);
                if (!failure_) failure_ = std::current_exception();
            }
            over_.store(true);
            announce();
            return;
        }
        if (progress_[claim->stage].unfinished.fetch_sub(1) == 1) finish_step(claim->stage);
    }
}

std::optional<StageRun::Claim> StageRun::claim_again(const Claim& last) {
    Progress& stage = progress_[last.stage];
    const std::uint64_t bit = std::uint64_t{1} << last.task;
    if ((stage.unclaimed.load() & bit) == 0 || (stage.unclaimed.fetch_and(~bit) & bit) == 0) return std::nullopt;
    return Claim{last.stage, stage.step.load(std::memory_order_relaxed), last.task};
}

std::optional<StageRun::Claim> StageRun::claim_task(const std::vector<std::uint64_t>& homes) {
    for (;;) {
        // From the stage that is furthest behind, as others wait for it. Of several, from one with a task that prefers
        // this thread, and else from the last one, which frees most memory.
        std::size_t best = stages_.size();
        std::size_t best_step = steps_;
        std::uint64_t choice = 0;
        bool at_home = false;
        for (std::size_t s = stages_.size(); s-- > 0;) {
            const std::uint64_t tasks = progress_[s].unclaimed.load();
            if (tasks == 0) continue;
            const std::size_t step = progress_[s].step.load(std::memory_order_relaxed);
            const std::uint64_t home = tasks & homes[s % homes.size()];
            if (step > best_step || (step == best_step && (at_home || home == 0))) continue;
            best = s;
            best_step = step;
            at_home = home != 0;
            choice = at_home ? home : tasks;
        }
        if (best == stages_.size()) return std::nullopt;
        const int task = std::countr_zero(choice);
        const std::uint64_t bit = std::uint64_t{1} << task;
        if ((progress_[best].unclaimed.fetch_and(~bit) & bit) == 0) continue;  // another thread was faster
        // The step is read again: the stage may have gone on since, but it stays in the step of a claimed task.
        return Claim{best, progress_[best].step.load(std::memory_order_relaxed), static_cast<std::size_t>(task)};
    }
}

void StageRun::finish_step(std::size_t stage) {
    bool news = false;
    {
        const std::lock_guard lock(lock_);
        progress_[stage].open = false;
        if (++progress_[stage].done == steps_) --unfinished_stages_;
        news = open_steps();
    }
    if (news) announce();
}

bool StageRun::may_open(std::size_t stage) const {
    const Progress& progress = progress_[stage];
    if (progress.open || progress.done == steps_) return false;
    for (const std::size_t other : stages_[stage].waits) {
        if (progress_[other].done < progress.done) return false;
    }
    return true;
}

bool StageRun::open_steps() {
    bool news = false;
    for (bool skipped = true; skipped;) {
        skipped = false;
        for (std::size_t s = 0; s < stages_.size(); ++s) {
            while (may_open(s)) {
                Progress& stage = progress_[s];
                const std::size_t tasks = stages_[s].tasks[stage.done];
                if (tasks == 0) {  // nothing to do in this step, but other stages may wait for it
                    if (++stage.done == steps_) --unfinished_stages_;
                    skipped = true;
                    continue;
                }
                stage.open = news = true;
                stage.step.store(stage.done, std::memory_order_relaxed);
                stage.unfinished.store(static_cast<std::uint32_t>(tasks), std::memory_order_relaxed);
                stage.unclaimed.store(tasks == kMostTasks ? ~std::uint64_t{0} : (std::uint64_t{1} << tasks) - 1);
            }
        }
    }
    if (unfinished_stages_ == 0) {
        over_.store(true);
        news = true;
    }
    return news;
}

void StageRun::announce() {
    change_.fetch_add(1);
    if (sleepers_.load() != 0) change_.notify_all();
}

void StageRun::wait_past(std::uint32_t change) {
    for (int spin = 0; spin < kSpins; ++spin) {
        if (change_.load(std::memory_order_acquire) != change) return;
        RowPool::relax();
    }
    sleepers_.fetch_add(1);
    change_.wait(change);
    sleepers_.fetch_sub(1);
}

}  // namespace vml
