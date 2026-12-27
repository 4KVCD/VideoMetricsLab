// The window's saves of its settings (vml/settings_writer.h).

#include <gtest/gtest.h>

#include <chrono>
#include <functional>
#include <stdexcept>
#include <string>
#include <thread>
#include <tuple>
#include <utility>
#include <vector>

#include "vml/settings_writer.h"

namespace vml {
namespace {

Settings themed(const std::string& theme) {
    Settings settings;
    settings.theme = theme;
    return settings;
}

using Keys = SettingsWriter::Keys;
using Failure = SettingsWriter::Failure;

// Run the queue on demand, after save() releases its lock.
thread_local std::function<void()> pending;
std::thread defer(std::function<void()> work) {
    pending = std::move(work);
    return {};
}

void drain() {
    auto work = std::exchange(pending, {});
    ASSERT_TRUE(work);
    work();
}

TEST(SettingsWriter, SavesDuringAWriteBecomeOneAndAllAreTold) {
    using Writes = std::vector<std::tuple<std::string, std::string, Keys>>;
    Writes writes;
    std::string told;
    SettingsWriter writer(themed("A"), [&](const Settings& from, const Settings& to, const Keys& keys) -> Failure {
        writes.emplace_back(from.theme, to.theme, keys);
        if (writes.size() == 1) {
            const auto watch = [&](char who) {
                writer.when_saved([&, who](const Failure& error) {
                    EXPECT_FALSE(error);
                    EXPECT_EQ(writes.size(), 2u);
                    told += who;
                });
            };
            watch('B');
            writer.save(themed("C"), {"language"});
            watch('C');
            writer.save(themed("A"));  // Undo B while it is being written.
            watch('A');
        }
        return {};
    }, defer);
    writer.save(themed("B"));
    EXPECT_FALSE(writer.wait_until_saved(std::chrono::milliseconds::zero()));
    drain();
    EXPECT_TRUE(writer.wait_until_saved(std::chrono::milliseconds::zero()));
    EXPECT_EQ(told, "BCA");
    writer.when_saved([&](const Failure&) { told += '!'; });
    EXPECT_EQ(told, "BCA!");
    writer.save(themed("D"));
    drain();
    EXPECT_EQ(writes, (Writes{{"A", "B", {}}, {"B", "A", Keys{"language"}}, {"A", "D", {}}}));
}

TEST(SettingsWriter, FailedWritesNotifyWaitersAndRetryFromTheLastSuccess) {
    for (const std::string message : {"disk full", "Could not save settings: no memory",
                                      "Could not save settings: an unknown error"}) {
        SCOPED_TRACE(message);
        std::vector<Failure> notices;
        std::string attempts;
        SettingsWriter writer(themed("A"), [&](const Settings& from, const Settings& to, const Keys&) -> Failure {
            EXPECT_EQ(from.theme, "A");
            attempts += to.theme;
            if (to.theme != "B") return {};
            if (message == "disk full") return message;
            if (message.ends_with("no memory")) throw std::runtime_error("no memory");
            throw 1;
        }, defer);
        writer.save(themed("B"));
        writer.when_saved([&](const Failure& error) { notices.push_back(error); });
        drain();
        EXPECT_EQ(notices, std::vector<Failure>{message});
        EXPECT_EQ(writer.failure(), message);
        EXPECT_EQ(writer.unsaved(), Keys{"theme"});
        writer.save(themed("C"));
        drain();
        EXPECT_EQ(attempts, "BC");
        EXPECT_FALSE(writer.failure());
        EXPECT_TRUE(writer.unsaved().empty());
    }
}

TEST(SettingsWriter, RejectedSnapshotAndImportsNeverReachTheNextSave) {
    Keys seen;
    static thread_local bool reject;
    reject = true;
    SettingsWriter writer(themed("A"), [&](const Settings& from, const Settings& to, const Keys& keys) -> Failure {
        EXPECT_EQ(from.theme, "A");
        EXPECT_EQ(to.theme, "C");
        seen = keys;
        return {};
    }, [](std::function<void()> run) {
        if (std::exchange(reject, false)) throw std::runtime_error("no worker");
        return defer(std::move(run));
    });
    writer.save(themed("B"), {"old"});
    Failure notice;
    writer.when_saved([&](const Failure& error) { notice = error; });
    EXPECT_EQ(notice, "Could not save settings: no worker");
    EXPECT_EQ(writer.failure(), notice);
    EXPECT_EQ(writer.unsaved(), Keys{"theme"});
    writer.save(themed("C"), {"new"});
    drain();
    EXPECT_FALSE(writer.failure());
    EXPECT_TRUE(writer.unsaved().empty());
    EXPECT_EQ(seen, Keys{"new"});
}

}  // namespace
}  // namespace vml
