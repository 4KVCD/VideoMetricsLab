// The order of work in StageRun, which the scores of the SSIMULACRA2 engine rest on: a step starts when the stages it
// waits for have done the step before, and every task is done once.
#include <gtest/gtest.h>

#include <atomic>
#include <cstddef>
#include <stdexcept>
#include <vector>

#include "row_pool.h"
#include "stage_run.h"

namespace {

using vml::RowPool;
using vml::StageRun;

constexpr std::size_t kSteps = 40;

// Three stages that pass rows on, the middle one with the most tasks a step can have, and steps without any.
std::vector<StageRun::Stage> three_stages() {
    std::vector<StageRun::Stage> stages(3);
    for (std::size_t k = 0; k < kSteps; ++k) {
        stages[0].tasks.push_back(k < 3 ? 0 : k % 5);
        stages[1].tasks.push_back(k % 7 == 0 ? StageRun::kMostTasks : 3);
        stages[2].tasks.push_back(k + 1 == kSteps ? 0 : 1);
    }
    stages[0].waits = {1};
    stages[1].waits = {0, 2};
    stages[2].waits = {1};
    return stages;
}

std::size_t tasks_before(const StageRun::Stage& stage, std::size_t step) {
    std::size_t tasks = 0;
    for (std::size_t k = 0; k < step; ++k) tasks += stage.tasks[k];
    return tasks;
}

void expect_order(std::size_t threads) {
    const std::vector<StageRun::Stage> stages = three_stages();
    RowPool pool(threads);
    StageRun run(stages);
    for (int frame = 0; frame < 3; ++frame) {
        std::atomic<std::size_t> done[3] = {};  // tasks of each stage
        std::atomic<int> too_early{0};
        std::vector<std::atomic<int>> times(3 * kSteps * StageRun::kMostTasks);
        run.run(pool, [&](std::size_t stage, std::size_t step, std::size_t task) {
            if (done[stage] < tasks_before(stages[stage], step)) ++too_early;
            for (const std::size_t other : stages[stage].waits) {
                if (done[other] < tasks_before(stages[other], step)) ++too_early;
            }
            ++times[(stage * kSteps + step) * StageRun::kMostTasks + task];
            ++done[stage];
        });
        EXPECT_EQ(too_early, 0);
        for (std::size_t i = 0; i < times.size(); ++i) {
            const std::size_t step = i / StageRun::kMostTasks, task = i % StageRun::kMostTasks;
            const int expected = task < stages[step / kSteps].tasks[step % kSteps] ? 1 : 0;
            ASSERT_EQ(times[i], expected) << "stage " << step / kSteps << ", step " << step % kSteps << ", task " << task;
        }
    }
}

TEST(StageRun, StartsAStepOnlyAfterWhatItWaitsFor) {
    for (const std::size_t threads : {1, 4}) {
        SCOPED_TRACE(threads);
        expect_order(threads);
    }
}

TEST(StageRun, GivesATasksExceptionToItsCallerAndRunsAgain) {
    RowPool pool(4);
    StageRun run(three_stages());
    EXPECT_THROW(run.run(pool,
                         [](std::size_t stage, std::size_t step, std::size_t) {
                             if (stage == 1 && step == 9) throw std::runtime_error("task");
                         }),
                 std::runtime_error);
    std::atomic<int> last_step{0};
    run.run(pool, [&](std::size_t stage, std::size_t step, std::size_t) {
        if (stage == 1 && step == kSteps - 1) ++last_step;
    });
    EXPECT_EQ(last_step, 3);
}

TEST(StageRun, EndsWithoutAnyTask) {
    RowPool pool(4);
    StageRun run(std::vector<StageRun::Stage>(2, {std::vector<std::size_t>(5, 0), {}}));
    run.run(pool, [](std::size_t, std::size_t, std::size_t) { ADD_FAILURE() << "there is no task"; });
}

}  // namespace
