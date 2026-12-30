// Settings tab: edits and persists app-wide Settings immediately on change.
// Applies global appearance changes directly and emits signals for MainWindow-owned
// state (new-row defaults, Video Compare decoder count, FFmpeg folder, shortcuts, etc.).
#pragma once

#include <QComboBox>
#include <QPointer>
#include <QString>
#include <QVariant>
#include <QWidget>

#include <filesystem>
#include <functional>
#include <initializer_list>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "dialogs.h"
#include "export_indicator.h"
#include "saved_period.h"
#include "vml/cancel.h"
#include "vml/ffmpeg_tools.h"
#include "vml/settings.h"
#include "vml/settings_transfer.h"

class QButtonGroup;
class QCheckBox;
class QRadioButton;
class QDateEdit;
class QGroupBox;
class QHBoxLayout;
class QLabel;
class QLineEdit;
class QListWidget;
class QPlainTextEdit;
class QPushButton;
class QSpinBox;
class QStackedWidget;
class QTableWidget;
class QTabWidget;
class QTimer;
class QVariantAnimation;
template <typename T>
class QFutureWatcher;

namespace vml {
struct CacheSummary;
struct ClearedResults;
struct SavedComparison;
}

namespace vml::app {

class ClickTwice;
class InPlaceName;

class MetricList;

class FileWrites;
class Notifier;
class SegmentRulesEditor;

class SettingsPanel : public QWidget {
    Q_OBJECT

public:
    // MainWindow interface used by SettingsPanel.
    class Host {
    public:
        virtual ~Host() = default;
        // Returns the window's latest FFmpeg/ffprobe check result (avoids spawning duplicate probes).
        virtual ToolsStatus tools() const = 0;
        // True while an FFmpeg presence check is currently running.
        virtual bool checking_tools() const = 0;
        // Displays a transient status note on the tab-bar indicator.
        virtual void notify(const QString& text, ExportIndicator::Note kind, const QString& from) = 0;
        // Reports the outcome of a log export on the tab-bar indicator.
        virtual void report_export(const ExportOutcome& outcome) = 0;
        // Schedules an asynchronous save of Settings (reports errors via the indicator).
        virtual void save() = 0;
        // Runs `then` once pending settings saves succeed (skipped on save failure).
        virtual void when_saved(std::function<void()> then) = 0;
        // Synchronously persists Settings (forcing `imported` keys to be written); returns true on success.
        virtual bool save_now(const std::set<std::string>& imported) = 0;
    };

    // `settings`, `file_writes`, `dialogs`, and `host` are owned by MainWindow and outlive this panel.
    SettingsPanel(Settings& settings, FileWrites& file_writes, const Dialogs& dialogs, Host& host,
                  QWidget* parent = nullptr);
    ~SettingsPanel() override;

    // Refreshes FFmpeg status and recounts saved results asynchronously (can take ~0.3 s for 1000+ entries).
    void refresh_status();
    // Locks/unlocks controls used by an active run (FFmpeg folder, cache folder, Delete, Import)
    // and shows the lock banner. Uncommitted folder edits are applied once the run ends.
    void set_run_active(bool active);
    // Flushes any typed but unfocused folder edits before planning a run (e.g. triggered via F5).
    void commit_typed_folders();
    // Flushes any debounced notification template edit before closing the window.
    void save_pending_edit();
    // Selects `value` ("", "light", or "dark") via the Appearance theme buttons (title-bar menu hook).
    void choose_theme(const QString& value);
    // Refreshes controls for settings modified outside this panel without triggering edits.
    void show_settings(const std::set<std::string>& changed);
    // Selects `value` via the Appearance light/dark look buttons (title-bar menu hook).
    void choose_look(bool dark, const QString& value);
    // Updates system-accent labels and hex display on OS theme/palette changes without setting styles.
    void refresh_theme();
    // Displays an FFmpeg folder already persisted by MainWindow (e.g. after Locate) without editing.
    void show_ffmpeg_folder(const QString& directory);
    // Updates the FFmpeg status label from Host::checking_tools() / Host::tools().
    void show_tools_status();
    // Switches to the Saved Results sub-tab.
    void show_saved_results_section();
    // Switches to the Shortcuts sub-tab.
    void show_shortcuts_section();
    // Lists saved results matching `delete_scope` off-thread, then prompts and queues deletion.
    void delete_saved_results();
    void wait_for_deletion_count();
    // Blocks until the background saved-results count finishes and updates the UI (for tests).
    void wait_for_count();
    // Weak-segment profile management actions (also called directly by tests).
    std::string selected_weak_profile() const;
    void new_weak_profile();
    // Applies preset `key` (segment_presets.h) to the active weak-segment profile.
    void load_weak_preset(std::string_view key);
    void rename_weak_profile();
    // Settings & profile import/export helpers (settings_panel_transfer.cpp).
    QGroupBox* build_transfer_box();
    QPushButton* build_profile_transfer_button();
    void export_settings_file(SettingsExport kind);
    void export_profiles_file(bool all);
    // Imports a settings/profiles JSON file (`profiles_only` ignores non-profile settings).
    void import_file(bool profiles_only);
    bool write_transfer_file(const QString& file, const nlohmann::ordered_json& document);
    void on_weak_profile_delete_clicked();

    // Public control pointers (inspected by window/panel tests).
    QLineEdit* search_edit = nullptr;
    QListWidget* search_results = nullptr;
    QLabel* search_status = nullptr;
    QTabWidget* sections = nullptr;
    QLineEdit* ffmpeg_edit = nullptr;
    // Controls disabled while a run is active, plus the banner explaining why.
    std::vector<QWidget*> run_locked_;
    bool run_active_ = false;  // True while locked; suppresses reading typed folder edits
    QLabel* run_lock_note = nullptr;
    QLabel* ffmpeg_status = nullptr;
    QLineEdit* cache_edit = nullptr;
    QLabel* cache_summary = nullptr;
    // "Rebuild index" button and status label (saved_index.h).
    QPushButton* rebuild_index_button = nullptr;
    QLabel* rebuild_index_note = nullptr;
    // Saved Results > Saved scores controls.
    QComboBox* saved_pick = nullptr;    // Settings::saved_score_pick
    QComboBox* saved_device = nullptr;  // Settings::saved_score_device
    QComboBox* saved_engine = nullptr;  // Settings::saved_score_engine
    QRadioButton* saved_versions_used = nullptr;
    std::map<std::string, QCheckBox*> saved_details_boxes;
    // Saved Results > Delete row controls.
    enum class DeleteScope { all, older, between };
    QComboBox* delete_scope = nullptr;
    QSpinBox* delete_days = nullptr;
    QDateEdit* delete_from = nullptr;
    QDateEdit* delete_to = nullptr;
    QLabel* delete_preview = nullptr;
    QPushButton* delete_button = nullptr;
    QLineEdit* export_edit = nullptr;
    // Exported graph PNG color theme and custom background/text overrides.
    QComboBox* export_graph_theme = nullptr;
    // Storage > Exports include, Quick saves, and After each run controls.
    std::map<std::string, QCheckBox*> export_item_boxes;
    std::map<std::string, QCheckBox*> export_format_boxes;  // Keyed by export_format_keys()
    QComboBox* export_form = nullptr;
    std::map<std::string, QCheckBox*> quick_format_boxes;   // Keyed by export_format_keys()
    QCheckBox* after_run_box = nullptr;
    QComboBox* after_run_place = nullptr;
    QPushButton* export_background_button = nullptr;
    QPushButton* export_text_button = nullptr;
    QCheckBox* use_cache = nullptr;
    QCheckBox* recognise_remuxes = nullptr;
    QCheckBox* check_frame_counts = nullptr;
    QCheckBox* align_by_content = nullptr;
    QCheckBox* align_whole_video = nullptr;
    QLabel* log_label = nullptr;
    QCheckBox* default_gpu = nullptr;
    MetricList* default_metrics = nullptr;  // Default metrics checked on newly added videos
    QComboBox* cvvdp_default = nullptr;
    QComboBox* film_grain_default = nullptr;
    QCheckBox* more_gpu_at_once = nullptr;
    QComboBox* gpu_choice = nullptr;    // Null on single-GPU systems with no saved choice
    QComboBox* vvc_decoder = nullptr;   // Null when vvdec-vulkan is not bundled (e.g. macOS)
    // Weak segments profile selector, inline rename/create control, and rules editor.
    QComboBox* weak_profile = nullptr;
    InPlaceName* weak_profile_name = nullptr;  // Wraps weak_profile for inline New/Rename editing
    QPushButton* weak_profile_rename = nullptr;
    QPushButton* weak_profile_delete = nullptr;
    QLabel* weak_profile_delete_line = nullptr;  // Armed-delete confirmation hint
    SegmentRulesEditor* weak_segments = nullptr;
    QComboBox* decoded_videos = nullptr;
    QComboBox* language = nullptr;
    // Appearance > Theme and accent controls (settings_appearance.cpp).
    QButtonGroup* accent_buttons = nullptr;
    QRadioButton* system_accent = nullptr;  // System default or active look's default accent
    QWidget* accent_controls = nullptr;
    QLineEdit* accent_hex = nullptr;
    QString accent_value;
    QButtonGroup* theme_buttons = nullptr;
    QButtonGroup* light_look_buttons = nullptr;  // Settings::light_look
    QButtonGroup* dark_look_buttons = nullptr;   // Settings::dark_look
    // Appearance > Readout controls.
    QButtonGroup* readout_mode_buttons = nullptr;    // Settings::graph_readout
    QButtonGroup* readout_corner_buttons = nullptr;  // Settings::graph_readout_corner
    QCheckBox* readout_flip = nullptr;               // Settings::graph_readout_flip
    QButtonGroup* readout_text_buttons = nullptr;    // Settings::readout_text
    QPushButton* readout_custom_button = nullptr;    // Settings::readout_text_custom
    // Appearance > Graphs controls.
    QButtonGroup* palette_buttons = nullptr;     // Settings::graph_palette
    QButtonGroup* line_width_buttons = nullptr;  // Settings::graph_line_width
    void show_readout_settings();
    void show_readout_text();
    void show_readout_custom();
    void choose_readout_colour(bool from_choice);
    QWidget* look_controls = nullptr;
    // Video name truncation controls (video_names.h).
    QComboBox* video_names = nullptr;
    QWidget* video_name_ends = nullptr;
    QSpinBox* video_name_start = nullptr;
    QSpinBox* video_name_end = nullptr;
    QCheckBox* remember_position = nullptr;  // Settings::remember_window_position
    QCheckBox* remember_size = nullptr;
    QCheckBox* remember_videos = nullptr;
    QCheckBox* check_updates = nullptr;
    QCheckBox* confirm_close = nullptr;
    QCheckBox* keyboard_shortcuts = nullptr;
    QCheckBox* sync_metric = nullptr;  // Settings::sync_metric_across_tabs
    QPushButton* shortcuts_list_button = nullptr;
    // Notifications controls (settings_notifications.cpp).
    QCheckBox* notify_finished = nullptr;
    QCheckBox* notify_with_failures = nullptr;
    QCheckBox* notify_cancelled = nullptr;
    QSpinBox* notify_min_minutes = nullptr;
    QListWidget* notify_services = nullptr;
    QStackedWidget* service_pages = nullptr;
    QCheckBox* pushover_enabled = nullptr;
    QLineEdit* pushover_user = nullptr;
    QLineEdit* pushover_token = nullptr;
    QComboBox* pushover_priority = nullptr;
    QCheckBox* discord_enabled = nullptr;
    QLineEdit* discord_webhook = nullptr;
    QComboBox* discord_mention_when = nullptr;  // Item data: "problems", "always"
    QCheckBox* discord_silent = nullptr;
    QCheckBox* gotify_enabled = nullptr;
    QLineEdit* gotify_url = nullptr;
    QLineEdit* gotify_token = nullptr;
    QSpinBox* gotify_priority = nullptr;
    QCheckBox* ntfy_enabled = nullptr;
    QLineEdit* ntfy_topic = nullptr;
    QLineEdit* ntfy_token = nullptr;
    QComboBox* ntfy_priority = nullptr;
    QCheckBox* pushbullet_enabled = nullptr;
    QLineEdit* pushbullet_token = nullptr;
    QCheckBox* slack_enabled = nullptr;
    QLineEdit* slack_webhook = nullptr;
    QCheckBox* telegram_enabled = nullptr;
    QLineEdit* telegram_token = nullptr;
    QCheckBox* telegram_silent = nullptr;
    QCheckBox* webhook_enabled = nullptr;
    QLineEdit* webhook_url = nullptr;
    QLineEdit* webhook_header = nullptr;
    QCheckBox* show_keys = nullptr;
    QComboBox* secret_storage = nullptr;  // Item data: true = encrypted, false = plain text
    QLabel* secret_note = nullptr;
    QWidget* secret_glyph = nullptr;  // Warning glyph shown when secrets are stored in plain text
    QLineEdit* notify_title = nullptr;
    QPlainTextEdit* notify_message = nullptr;
    QPlainTextEdit* notify_video_line = nullptr;
    QPushButton* notify_presets = nullptr;
    QLabel* notify_preview = nullptr;

signals:
    // Emitted after importing a full settings file so MainWindow restarts without overwriting it.
    void import_restart_requested();
    // Emitted when defaults for newly added videos may have changed.
    void defaults_changed();
    // Emitted when Video Compare's decoded-video limit changes.
    void decoded_videos_changed(int count);
    // Emitted when the FFmpeg folder changes so MainWindow re-checks tools.
    void ffmpeg_folder_changed();
    // Emitted after Delete removes saved results so MainWindow invalidates cached row states.
    void saved_results_cleared();
    // Emitted when a restart-required setting (e.g. language) changes; empty clears the banner.
    void restart_needed(const QString& what);
    // Emitted when the user clicks "Keyboard shortcuts" to open ShortcutsDialog.
    void shortcuts_requested();
    // Emitted when Enable keyboard shortcuts is toggled.
    void keyboard_shortcuts_changed();
    // Emitted when Synchronize metric focus across tabs is turned on.
    void metric_sync_turned_on();

private:
    friend class SettingsPanelTest;  // Tests deletion failure handling (tests/app)

    QGroupBox* build_ffmpeg_box();
    QGroupBox* build_storage_box();
    QGroupBox* build_reading_videos_box();
    QGroupBox* build_saved_results_box();
    QGroupBox* build_saved_scores_box();
    QGroupBox* build_defaults_box();
    QGroupBox* build_weak_segments_box();
    // Storage > Exports include, Quick saves, and After each run rows.
    QWidget* build_export_choices();
    QWidget* build_quick_save_choices();
    QWidget* build_after_run_export();
    QGroupBox* build_gpu_box();
    QHBoxLayout* build_vvc_decoder_row();
    QGroupBox* build_compare_box();
    QGroupBox* build_window_box();
    QWidget* build_appearance_page();
    QGroupBox* build_look_box();
    QWidget* build_accent_row();
    QGroupBox* build_readout_box();
    QGroupBox* build_graphs_box();
    // Syncs accent buttons and hex input to `hex` (choose_accent also persists the edit).
    void set_accent(const QString& hex);
    void choose_accent(const QString& hex);
    // Updates the default accent radio label ("Theme default" vs "Same as Windows/macOS").
    void name_system_accent();
    QWidget* build_notifications_page();
    QGroupBox* build_notify_when_box();
    QGroupBox* build_services_box();
    QGroupBox* build_keys_box();
    QGroupBox* build_message_box();
    void read_notification_texts();
    void show_notification_preview();
    void show_secret_note();
    // Inserts `field` at the cursor in the most recently focused notification template editor.
    void insert_notification_field(const QString& field);
    void send_notification_test(const QString& service);

    std::filesystem::path cache_folder() const;
    void show_cache_summary();
    void on_file_writes_idle();
    // Two-way bindings that populate a control from `settings_` and persist only that field on edit.
    QCheckBox* checkbox(bool Settings::*setting, const QString& label, const QString& tip = {});
    template <typename Value>
    QComboBox* combo(Value Settings::*setting, std::initializer_list<std::pair<QString, QVariant>> choices) {
        auto* box = new QComboBox;
        for (const auto& [text, value] : choices) {
            box->addItem(text, value);
        }
        bind(box, setting);
        return box;
    }
    void bind(QCheckBox* box, bool Settings::*setting);
    void bind(QSpinBox* box, int Settings::*setting);
    void bind(QButtonGroup* group, std::string Settings::*setting);
    template <typename Value>  // bool, int, or std::string
    void bind(QComboBox* box, Value Settings::*setting);
    void bind(const std::map<std::string, QCheckBox*>& boxes, const std::vector<std::string>& order,
              std::vector<std::string> Settings::*setting);
    // Applies `change`, reads typed text fields, saves settings, applies global changes, and emits signals.
    void on_edited(const std::function<void()>& change = {});
    void on_saved();
    void read_typed_text();
    void apply_global_changes(const Settings& before);
    // Opens a folder picker for `edit` (`programs` preserves symlink paths for FFmpeg).
    void pick_directory(const QString& title, QLineEdit* edit, bool programs = false);
    // A folder's text field `edit` with its Browse button, which asks `question`.
    struct FolderRow {
        QHBoxLayout* row;
        QPushButton* browse;
    };
    FolderRow folder_row(QLineEdit* edit, const QString& if_blank, const QString& question, bool programs = false);
    void show_export_colors();
    void choose_export_color(QPushButton* button, const QString& title);
    void choose_custom_accent();
    // Populates the weak-segment profile dropdown and editor without firing edit signals.
    void fill_weak_profiles();
    void on_copy_log();
    void on_export_log();

    struct SearchEntry {
        int tab_index = 0;
        QString tab_name;
        QString group_title;
        QString label;
        QString search_text;
        QPointer<QWidget> target;
        QPointer<QTableWidget> table;
        int table_row = -1;
        int service_row = -1;
    };

    void build_search_index();
    void update_search_results(const QString& query);
    void activate_search_result(int index);
    void clear_search();
    bool eventFilter(QObject* watched, QEvent* event) override;

    std::vector<SearchEntry> search_index_;
    QLabel* search_empty_ = nullptr;

    Settings& settings_;
    FileWrites& file_writes_;
    const Dialogs& dialogs_;
    Host& host_;
    // Background cache summary counter (cancelled on refresh or destruction).
    QFutureWatcher<CacheSummary>* counting_ = nullptr;
    CancelToken counting_cancel_;
    std::unique_ptr<const CacheSummary> counted_;
    std::filesystem::path counted_folder_;
    // Background index rebuild task (Rebuild index button).
    QFutureWatcher<std::optional<int>>* rebuilding_ = nullptr;
    CancelToken rebuilding_cancel_;
    void rebuild_index();
    void show_index_rebuilt();
    // Result of an in-flight FileWrites deletion, read once FileWrites becomes idle.
    std::shared_ptr<std::optional<ClearedResults>> cleared_;
    // Background listing for the Delete... confirmation prompt.
    QFutureWatcher<std::vector<SavedComparison>>* deletion_listing_ = nullptr;
    CancelToken deletion_cancel_;
    std::filesystem::path deletion_folder_;
    bool dates_chosen_ = false;  // True once the user manually edits delete_from / delete_to
    QString deleted_note_;       // Summary of the last deletion shown once under Delete...
    QVariantAnimation* delete_pulse_ = nullptr;  // Highlight fade animation for deleted_note_
    void pulse_delete_preview();
    void say(const QString& text, ExportIndicator::Note kind = ExportIndicator::Note::done,
             const QString& from = {}) const;
    void show_export_choices();
    void fill_cvvdp_default_combo();
    std::string started_language_;  // Language at startup (changing away requires restart)
    QString restart_said_;          // Last restart-needed message emitted, or empty
    // The saved results the Delete row's choice covers.
    SavedPeriod deletion_period() const;
    DeleteScope deletion_scope() const;
    QLabel* delete_days_label_ = nullptr;
    QLabel* delete_to_label_ = nullptr;
    void show_delete_preview();
    void show_delete_scope();
    void ask_and_delete(std::vector<SavedComparison> chosen);
    ClickTwice* weak_profile_guard_ = nullptr;  // Two-click confirmation guard for profile Delete
    bool filling_profiles_ = false;             // Suppresses edits during fill_weak_profiles()
    Notifier* test_notifier_ = nullptr;
    // Trim service addresses and mentions on every save, even before focus leaves the field.
    std::vector<std::pair<std::string*, QLineEdit*>> service_edits_;
    // Pairs of (Settings secret member, QLineEdit) toggled by Show keys.
    std::vector<std::pair<std::string*, QLineEdit*>> secret_edits_;
    QTimer* template_typing_ = nullptr;
    QWidget* last_template_ = nullptr;
};

}  // namespace vml::app
