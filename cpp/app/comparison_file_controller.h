// Owns save/open comparison list files (.comparison.json) and deferred variant
// imports for MainWindow, interoperable with `vml-cli compare --save-list` / `--list`.
#pragma once

#include <QStringList>

#include <filesystem>
#include <functional>
#include <optional>
#include <vector>

#include "vml/comparison_list.h"

namespace vml::app {

class MainWindow;
class WindowAskingTest;

// Returns row indices ordered to match `list`, followed by any unlisted rows in existing order.
std::vector<int> listed_order(const ComparisonList& list,
                              const std::function<std::optional<int>(const std::filesystem::path&)>& row_of,
                              int row_count);

class ComparisonFileController {
public:
    // Deferred comparison-list state waiting for probes to finish before adding variants.
    struct OpeningList {
        ComparisonList list;
        std::vector<std::filesystem::path> not_added;
    };

    explicit ComparisonFileController(MainWindow& window) : window_(window) {}

    void save();
    ComparisonList list_of_rows() const;
    void open();
    void open(const std::filesystem::path& file);
    std::vector<std::filesystem::path> videos_of_drop(const QStringList& paths);
    void add_listed_variants();
    void clear_pending() { opening_list_.reset(); }
    void drop_pending_unless(const std::filesystem::path& reference);
    std::optional<bool> pending_reference_film_grain(const std::filesystem::path& reference) const;

private:
    friend class WindowAskingTest;

    void show_metrics_of(const ComparisonList& list);

    MainWindow& window_;
    std::optional<OpeningList> opening_list_;
};

}  // namespace vml::app
