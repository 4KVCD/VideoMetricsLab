// Runtime self-test (`VideoMetricsLab --self-test [--quiet]`): verifies bundled tools,
// Qt plugins, frame decoders, isolated subprocesses, and GPU metric backends.
// Used both by release packaging checks and for diagnosing packaged builds with no console.
#pragma once

#include <QApplication>

#include <string>
#include <vector>

#include "vml/settings.h"

namespace vml::app {

// Accumulates formatted self-test output lines and tracks failure explicitly via a boolean
// (avoiding fragile string searches for "FAIL" in paths or error messages).
class SelfTestReport {
public:
    explicit SelfTestReport(std::string title) { lines_.push_back(std::move(title)); }
    void ok(const std::string& text) { lines_.push_back("  OK    " + text); }
    void warn(const std::string& text) { lines_.push_back("  WARN  " + text); }
    void fail(const std::string& text) {
        lines_.push_back("  FAIL  " + text);
        failed_ = true;
    }
    void note(const std::string& text) { lines_.push_back("  " + text); }
    bool failed() const { return failed_; }
    std::string text() const;

private:
    std::vector<std::string> lines_;
    bool failed_ = false;
};

SelfTestReport self_test(const QApplication& app, const Settings& settings);

// Runs the self-test for main(): prints to stdout, writes `.videometricslab/self-test.txt`,
// displays a dialog unless `quiet`, and returns 1 if any check failed (0 otherwise).
int run_self_test(const QApplication& app, const Settings& settings, bool quiet);

}  // namespace vml::app
