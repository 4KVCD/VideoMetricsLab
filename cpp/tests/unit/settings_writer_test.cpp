// The window's saves of its settings (vml/settings_writer.h).

#include <gtest/gtest.h>

#include <chrono>
#include <future>
#include <optional>
#include <stdexcept>
#include <string>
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

// A writer whose writes are held until let go, and what each of them wrote:
// the theme before and after, and what was imported.
struct Held {
    std::promise<void> begun;
    std::promise<void> go;
    std::vector<std::pair<std::string, std::string>> writes;  // the writer's thread's, read once all is saved
    SettingsWriter::Failure failure;                          // the next write's
    std::vector<SettingsWriter::Keys> imported;
    SettingsWriter writer{themed("A"), [this](const Settings& before, const Settings& now,
                                              const SettingsWriter::Keys& keys) {
                              if (writes.empty()) {
                                  begun.set_value();
                                  go.get_future().wait();
                              }
                              writes.emplace_back(before.theme, now.theme);
                              imported.push_back(keys);
                              return std::exchange(failure, std::nullopt);
                          }};

    void finish() {
        go.set_value();
        ASSERT_TRUE(writer.wait_until_saved(std::chrono::seconds(30)));
    }
};

using Writes = std::vector<std::pair<std::string, std::string>>;

// A setting changed and changed back while the change is being written is
// written back too: what changed is told from the last write, not from the
// settings at the time of the save.
TEST(SettingsWriter, UnexpectedFailureReleasesWaitersAndAllowsRecovery) {
    bool told = false;
    SettingsWriter writer(themed("A"), [](const Settings& from, const Settings& to,
                                           const SettingsWriter::Keys&) -> SettingsWriter::Failure {
        EXPECT_EQ(from.theme, "A");
        if (to.theme == "B") throw 1;
        return {};
    });
    writer.save(themed("B"));
    writer.when_saved([&](const auto& error) { told = error.has_value(); });
    ASSERT_TRUE(writer.wait_until_saved(std::chrono::milliseconds(80)));
    EXPECT_TRUE(told);
    EXPECT_TRUE(writer.failure());
    writer.save(themed("C"));
    ASSERT_TRUE(writer.wait_until_saved(std::chrono::milliseconds(80)));
    EXPECT_FALSE(writer.failure());
}

TEST(SettingsWriter, RejectedSnapshotAndImportsNeverReachTheNextSave) {
    SettingsWriter::Keys seen;
    auto launch = [](std::function<void()> run) -> std::thread {
        static thread_local bool reject = true;
        if (std::exchange(reject, !reject)) throw std::runtime_error("no worker");
        return std::thread(std::move(run));
    };
    {
        SettingsWriter writer(themed("A"), [&](const Settings& from, const Settings& to,
                                               const SettingsWriter::Keys& keys) -> SettingsWriter::Failure {
            EXPECT_EQ(from.theme, "A");
            EXPECT_EQ(to.theme, "C");
            seen = keys;
            return {};
        }, launch);
        EXPECT_THROW(writer.save(themed("B"), {"old"}), std::runtime_error);
        bool idle = false;
        writer.when_saved([&](const auto&) { idle = true; });
        EXPECT_TRUE(idle);
        writer.save(themed("C"), {"new"});
    }
    EXPECT_EQ(seen, SettingsWriter::Keys{"new"});
}

TEST(SettingsWriter, AChangeTakenBackDuringItsWriteIsWrittenBack) {
    Held held;
    held.writer.save(themed("B"));
    held.begun.get_future().wait();
    held.writer.save(themed("A"));
    held.finish();
    EXPECT_EQ(held.writes, (Writes{{"A", "B"}, {"B", "A"}}));
}

// Saves asked for during a write become one, the last, and whoever waits for
// any of them is told once it is written.
TEST(SettingsWriter, SavesDuringAWriteBecomeOneAndAllAreTold) {
    Held held;
    std::vector<std::string> told;
    const auto tell = [&](const std::string& who) {
        held.writer.when_saved([&, who](const SettingsWriter::Failure& failure) {
            told.push_back(who + " after " + std::to_string(held.writes.size()) + " " + failure.value_or("saved"));
        });
    };
    held.writer.save(themed("B"));
    held.begun.get_future().wait();
    tell("B");
    held.writer.save(themed("C"));
    tell("C");
    held.writer.save(themed("D"));
    tell("D");
    held.finish();
    EXPECT_EQ(held.writes, (Writes{{"A", "B"}, {"B", "D"}}));
    EXPECT_EQ(told, (std::vector<std::string>{"B after 2 saved", "C after 2 saved", "D after 2 saved"}));
    tell("later");  // nothing being written: at once
    EXPECT_EQ(told.back(), "later after 2 saved");
}

// What an import took is written with it, also where an edit's save takes its
// place before it is begun, and not again after.
TEST(SettingsWriter, AnImportsKeysGoWithTheSaveThatWritesIt) {
    Held held;
    held.writer.save(themed("B"));
    held.begun.get_future().wait();
    held.writer.save(themed("C"), {"language"});
    held.writer.save(themed("D"));
    held.finish();
    held.writer.save(themed("E"));
    ASSERT_TRUE(held.writer.wait_until_saved(std::chrono::seconds(30)));
    EXPECT_EQ(held.imported, (std::vector<SettingsWriter::Keys>{{}, {"language"}, {}}));
}

// A write that throws is a save that failed: who waits is told, and the next
// one is written.
TEST(SettingsWriter, AWriteThatThrowsIsAFailedSave) {
    bool full = true;
    SettingsWriter writer(themed("A"), [&full](const Settings&, const Settings&, const SettingsWriter::Keys&) {
        if (std::exchange(full, false)) {
            throw std::runtime_error("no memory");
        }
        return SettingsWriter::Failure();
    });
    std::string told;
    writer.save(themed("B"));
    writer.when_saved([&told](const SettingsWriter::Failure& failure) { told = failure.value_or("saved"); });
    ASSERT_TRUE(writer.wait_until_saved(std::chrono::seconds(30)));
    EXPECT_EQ(told, "Could not save settings: no memory");
    writer.save(themed("B"));
    ASSERT_TRUE(writer.wait_until_saved(std::chrono::seconds(30)));
    EXPECT_EQ(writer.failure(), std::nullopt);
}

// A save that fails is said, and the next one writes its changes too.
TEST(SettingsWriter, AFailedSaveIsMadeUpForByTheNext) {
    Held held;
    held.failure = "disk full";
    held.writer.save(themed("B"));
    held.finish();
    EXPECT_EQ(held.writer.failure(), "disk full");
    EXPECT_EQ(held.writer.unsaved(), SettingsWriter::Keys{"theme"});
    held.writer.save(themed("C"));
    ASSERT_TRUE(held.writer.wait_until_saved(std::chrono::seconds(30)));
    EXPECT_EQ(held.writes, (Writes{{"A", "B"}, {"A", "C"}}));
    EXPECT_EQ(held.writer.failure(), std::nullopt);
    EXPECT_EQ(held.writer.unsaved(), SettingsWriter::Keys());
}

}  // namespace
}  // namespace vml
