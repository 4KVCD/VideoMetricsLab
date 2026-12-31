// Owns Options panel synchronization, CVVDP display/preset edits, companion rows,
// and film-grain choices for MainWindow.
#pragma once

#include <QString>

#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace vml {
struct ComparisonEntry;
struct CvvdpPreset;
struct CvvdpSettings;
struct VmafOptions;
}  // namespace vml

namespace vml::app {

class CvvdpDisplayDialog;
class MainWindow;
enum class PanelField;
struct RowAddition;
struct RowData;

class OptionsController {
public:
    explicit OptionsController(MainWindow& window);

    bool syncing() const { return syncing_panel_; }
    const std::vector<int>& target_rows() const { return panel_target_rows_; }
    std::function<int(CvvdpDisplayDialog&)>& cvvdp_dialog() { return run_cvvdp_dialog_; }

    void on_table_selection_changed();
    void write_panel_options(const VmafOptions& options);
    void refresh_selected_if_any();
    void refresh_if_selected(int row);
    void show_panel_film_grain();
    void on_panel_field_edited(PanelField field, const std::optional<std::vector<int>>& rows = std::nullopt);
    void on_model_changed(int index);
    void on_scale_direction_combo_changed(int index);

    static ComparisonEntry entry_of(const RowData& row_data);
    static std::shared_ptr<RowData> row_from_entry(const ComparisonEntry& entry);
    int add_companion_row(int row, const ComparisonEntry& entry);
    void finish_companions(const std::vector<std::filesystem::path>& added);
    RowAddition companion_for(int row, const CvvdpPreset* display) const;
    QString companion_refusal(const CvvdpPreset* display = nullptr) const;
    void add_companions(std::vector<int> rows, const CvvdpPreset* display = nullptr);

    void apply_cvvdp(const std::function<CvvdpSettings(const CvvdpSettings&)>& change,
                     const std::optional<std::vector<int>>& rows = std::nullopt,
                     const std::optional<std::string>& preset_name = std::nullopt,
                     std::optional<bool> automatic = std::nullopt);
    void on_cvvdp_preset_chosen(int index);
    void on_cvvdp_resize_toggled(bool checked);
    void on_cvvdp_add_preset();
    void on_cvvdp_edit_display();
    void on_cvvdp_delete_preset();
    void on_cvvdp_other_display_requested();

    std::vector<std::filesystem::path> choose_film_grain(const std::vector<int>& rows, bool reference, bool with);
    std::vector<std::filesystem::path> apply_film_grain_default();
    void offer_film_grain_twins(const std::vector<std::filesystem::path>& paths);
    void add_film_grain_twin(int row);
    bool film_grain_twinned(const RowData& row_data) const;
    bool fill_manual_crops(RowData& row_data);
    void on_film_grain_chosen(bool with);

private:
    void remember_panel_choice(PanelField field, const VmafOptions& panel);
    std::vector<int> apply_field_to_rows(PanelField field, const VmafOptions& panel, double reference_fps,
                                         const std::vector<int>& rows);
    std::vector<int> switch_range_unit_of_rows(bool to_frames, double reference_fps, const std::vector<int>& rows);
    void show_model_in_list(std::string_view choice);
    void save_cvvdp_preset(const CvvdpDisplayDialog& dialog, const CvvdpSettings& settings,
                           const std::optional<std::string>& replacing, const std::vector<int>& rows);

    MainWindow& window_;
    bool syncing_panel_ = false;
    std::vector<int> panel_target_rows_;
    std::function<int(CvvdpDisplayDialog&)> run_cvvdp_dialog_;  // Overridden in tests.
};

}  // namespace vml::app
