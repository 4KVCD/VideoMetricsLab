#include "settings_panel.h"
#include "vml/settings_keys.h"

#include <QAbstractButton>
#include <QAction>
#include <QApplication>
#include <QCheckBox>
#include <QClipboard>
#include <QButtonGroup>
#include <QEasingCurve>
#include <QList>
#include <QPalette>
#include <QTimer>
#include <QVariantAnimation>
#include <QLocale>
#include <QDateEdit>
#include <QComboBox>
#include <QDateTime>
#include <QDesktopServices>
#include <QFontMetrics>
#include <QRadioButton>
#include <QRawFont>
#include <QFormLayout>
#include <QFutureWatcher>
#include <QGroupBox>
#include <QHBoxLayout>
#include <QIcon>
#include <QKeyEvent>
#include <QLabel>
#include <QLineEdit>
#include <QListView>
#include <QListWidget>
#include <QMenu>
#include <QPainter>
#include <QPixmap>
#include <QPlainTextEdit>
#include <QPushButton>
#include <QScopedValueRollback>
#include <QScrollArea>
#include <QSet>
#include <QSignalBlocker>
#include <QSizePolicy>
#include <QSpinBox>
#include <QStackedWidget>
#include <QStyle>
#include <QStyleOptionComboBox>
#include <QStyleOptionTabWidgetFrame>
#include <QTableWidget>
#include <QTabWidget>
#include <QTextDocument>
#include <QUrl>
#include <QVBoxLayout>
#include <QtConcurrent/QtConcurrentRun>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <exception>
#include <initializer_list>
#include <optional>
#include <set>
#include <stdexcept>
#include <type_traits>
#include <utility>

#include "app_dialog.h"
#include "click_twice.h"
#include "file_writes.h"
#include "formatting.h"
#include "i18n.h"
#include "key_bindings.h"
#include "in_place_name.h"
#include "label_widgets.h"
#include "metric_list.h"
#include "metric_order.h"
#include "results_export.h"
#include "saved_deletion.h"
#include "saved_score_details.h"
#include "segment_rules_editor.h"
#include "setting_controls.h"
#include "settings_panel_parts.h"
#include "settings_search.h"
#include "shortcuts.h"
#include "shortcuts_page.h"
#include "tab_widgets.h"
#include "theme.h"
#include "vml/app_log.h"
#include "vml/cvvdp.h"
#include "vml/gpu_choice.h"
#include "vml/gpu_frames.h"
#include "vml/metric_cache.h"
#include "vml/metric_presentation.h"
#include "vml/option_values.h"
#include "vml/platform/system.h"
#include "vml/saved_results.h"
#include "vml/segment_presets.h"
#include "vml/segment_profiles.h"
#include "vml/vship.h"
#include "widgets.h"
#include "window_helpers.h"

// Use app::tr (from i18n.h) rather than QObject::tr(), which falls back to English.
namespace vml::app {

using settings_parts::control_row;
using settings_parts::text_of;

namespace {

// Builds the tooltip for "Enable keyboard shortcuts" using live native key names (key_bindings.h).
QString keyboard_shortcuts_tip() {
    const auto first = [](const char* id) {
        const std::vector<QKeySequence> keys = keys_for(id);
        return keys.empty() ? QString() : keys.front().toString(QKeySequence::NativeText);
    };
    QStringList some;
    for (const char* id : {"calculate", "add_videos"}) {
        if (const QString keys = first(id); !keys.isEmpty()) {
            some.append(keys);
        }
    }
    // Discover the last tab-jump shortcut dynamically from key_actions() (e.g. Ctrl+1 ... Ctrl+8).
    const char* last_tab = nullptr;
    for (const KeyAction& action : key_actions()) {
        if (action.group == KeyGroup::tabs) {
            last_tab = action.id;
        }
    }
    if (last_tab != nullptr && !first("tab_1").isEmpty() && !first(last_tab).isEmpty()) {
        some.append(first("tab_1") + QString::fromUtf8(" \xE2\x80\xA6 ") + first(last_tab));
    }
    const auto native = [](const QKeySequence& keys) { return keys.toString(QKeySequence::NativeText); };
    return app::tr("When off, the shortcuts in this list ({keys}, etc.) are disabled. Tab, {next_tab}, "
                   "{next_section}, graph shortcuts, and Video Compare shortcuts still work.",
                   {{"keys", some.join(QStringLiteral(", "))},
                    {"next_tab", native(next_tab_keys(false))},
                    // Sub-tab navigation (Settings sections, Metric Graphs metrics) stays enabled.
                    {"next_section", native(QKeySequence(Qt::CTRL | Qt::Key_PageDown)) + QStringLiteral(", ") +
                                         native(QKeySequence(Qt::CTRL | Qt::Key_PageUp))}});
}

// QTabWidget subclass whose heightForWidth() queries only the active page instead of
// the tallest page, preventing short tabs (General, Storage) from scrolling needlessly.
class OpenPageTabs : public QTabWidget {
public:
    int heightForWidth(int width) const override {
        const QWidget* open = currentWidget();
        if (open == nullptr) {
            return QTabWidget::heightForWidth(width);
        }
        // Compute available content width inside the tab widget frame.
        QStyleOptionTabWidgetFrame option;
        initStyleOption(&option);
        const QSize frame = style()->sizeFromContents(QStyle::CT_TabWidget, &option, QSize(0, 0), this);
        const int pages_width = width - frame.width();
        const int own = open->heightForWidth(pages_width);
        return std::max(0, own >= 0 ? own : open->minimumSizeHint().height()) + tabBar()->sizeHint().height() +
               frame.height();
    }
};

// Updates `edit` with the normalized `kept` path (from typed_folder) and returns it as UTF-8.
std::string shown_as_kept(QLineEdit* edit, const QString& kept) {
    if (kept != edit->text()) {
        const QSignalBlocker held(edit);
        edit->setText(kept);
    }
    return kept.toStdString();
}

// True if two folder strings normalize to the same path via typed_folder()
// (ignoring slash style, trailing separators, or surrounding quotes).
bool same_folder(const std::string& one, const std::string& other) {
    return one == other || typed_folder(QString::fromStdString(one)) == typed_folder(QString::fromStdString(other));
}

}  // namespace

SettingsPanel::SettingsPanel(Settings& settings, FileWrites& file_writes, const Dialogs& dialogs, Host& host,
                             QWidget* parent)
    : QWidget(parent),
      settings_(settings),
      file_writes_(file_writes),
      dialogs_(dialogs),
      host_(host),
      counting_(new QFutureWatcher<CacheSummary>(this)),
      rebuilding_(new QFutureWatcher<std::optional<int>>(this)),
      deletion_listing_(new QFutureWatcher<std::vector<SavedComparison>>(this)),
      started_language_(settings.language) {
    connect(counting_, &QFutureWatcher<CacheSummary>::finished, this, [this] { show_cache_summary(); });
    connect(rebuilding_, &QFutureWatcher<std::optional<int>>::finished, this, [this] { show_index_rebuilt(); });
    connect(deletion_listing_, &QFutureWatcher<std::vector<SavedComparison>>::finished, this,
            [this] { ask_and_delete(deletion_listing_->future().takeResult()); });
    connect(&file_writes_, &FileWrites::became_idle, this, [this] { on_file_writes_idle(); });
    auto* layout = new QVBoxLayout(this);
    // Banner shown at the top while a scoring run locks folder/deletion controls.
    run_lock_note = new QLabel;
    run_lock_note->setObjectName("runLockNote");
    theme::set_role(run_lock_note, "notice");
    run_lock_note->setWordWrap(true);
    theme::style(run_lock_note, "color: {muted};");
    run_lock_note->hide();
    layout->addWidget(run_lock_note);

    // Cross-tab live search bar (keeps all 8 sub-tabs intact; shows matching results when non-empty).
    search_ = new SettingsSearch(this);
    search_edit = search_->search_edit;
    search_results = search_->search_results;
    search_status = search_->search_status;
    layout->addWidget(search_);

    // Group settings into pill sub-tabs; single-box pages omit their redundant group title.
    sections = new OpenPageTabs;
    sections->setObjectName("settingsSections");
    sections->setDocumentMode(true);
    keep_focus_on_tab_click(sections);       // Clicking a section tab does not steal focus into a box
    pass_ctrl_tab_up(sections);              // Ctrl+Tab switches main window tabs; Ctrl+PgDn/PgUp switches sections
    theme::set_role(sections, "segmented");  // Pill-style tabs in VML Modern theme
    theme::set_role(sections->tabBar(), "segmented");
    const auto add_section = [this](const QString& name, std::initializer_list<QGroupBox*> boxes) {
        auto* page = new QWidget;
        auto* page_layout = new QVBoxLayout(page);
        for (QGroupBox* box : boxes) {
            if (boxes.size() == 1) {
                box->setTitle(QString());
            }
            page_layout->addWidget(box);
        }
        page_layout->addStretch(1);
        sections->addTab(page, name);
    };
    add_section(app::tr("General"),
                {build_ffmpeg_box(), build_window_box(), build_compare_box(), build_transfer_box()});
    // Keyboard shortcuts and mouse gesture bindings (key_bindings.h).
    sections->addTab(new ShortcutsPage(settings_, {keyboard_shortcuts, shortcuts_list_button}, [this] { on_edited(); }),
                     app::tr("Shortcuts"));
    sections->addTab(build_appearance_page(), app::tr("Appearance"));
    add_section(app::tr("Metrics"), {build_defaults_box(), build_gpu_box()});
    add_section(app::tr("Weak segments"), {build_weak_segments_box()});
    add_section(app::tr("Saved Results"), {build_saved_scores_box(), build_saved_results_box()});
    add_section(app::tr("Storage"), {build_storage_box(), build_reading_videos_box()});
    sections->addTab(build_notifications_page(), app::tr("Notifications"));
    // Ignore inactive pages' vertical size hints so OpenPageTabs sizes to the active page only.
    const auto fit_open_page = [this](int open) {
        for (int index = 0; index < sections->count(); ++index) {
            sections->widget(index)->setSizePolicy(
                QSizePolicy::Preferred, index == open ? QSizePolicy::Preferred : QSizePolicy::Ignored);
        }
        sections->updateGeometry();
    };
    fit_open_page(sections->currentIndex());
    connect(sections, &QTabWidget::currentChanged, this, fit_open_page);
    layout->addWidget(sections, 1);
    search_->build_index(sections, keyboard_shortcuts, notify_services, service_pages);
    // Tool status and saved-result counts are populated lazily in refresh_status().
}

SettingsPanel::~SettingsPanel() {
    counting_cancel_.cancel();
    rebuilding_cancel_.cancel();
    deletion_cancel_.cancel();
}

QGroupBox* SettingsPanel::build_ffmpeg_box() {
    auto* tools_box = new QGroupBox("FFmpeg");
    auto* tools_form = new QFormLayout(tools_box);
    ffmpeg_edit = new QLineEdit(text_of(settings_.ffmpeg_dir));
    ffmpeg_edit->setObjectName("ffmpegFolder");
    const FolderRow ffmpeg =
        folder_row(ffmpeg_edit, app::tr("blank = search PATH"),
                   app::with_program_names(app::tr("Select the folder containing ffmpeg.exe")), true);
    tools_form->addRow(app::tr("FFmpeg folder:"), ffmpeg.row);
    run_locked_.insert(run_locked_.end(), {ffmpeg_edit, ffmpeg.browse});
    ffmpeg_status = new QLabel;
    tools_form->addRow("", ffmpeg_status);
    return tools_box;
}

void SettingsPanel::show_saved_results_section() {
    search_->clear();
    for (int index = 0; index < sections->count(); ++index) {
        if (sections->tabText(index) == app::tr("Saved Results")) {
            sections->setCurrentIndex(index);
        }
    }
}

void SettingsPanel::show_shortcuts_section() {
    search_->clear();
    for (int index = 0; index < sections->count(); ++index) {
        if (qobject_cast<ShortcutsPage*>(sections->widget(index)) != nullptr) {
            sections->setCurrentIndex(index);
        }
    }
}

void SettingsPanel::show_settings(const std::set<std::string>& changed) {
    if (changed_any(changed, export_choice_keys)) {
        show_export_choices();
    }
    if (changed_any(changed, weak_segment_keys)) {
        fill_weak_profiles();
    }
    if (changed_any(changed, cvvdp_preset_keys)) {
        fill_cvvdp_default_combo();
    }
    if (changed.contains("film_grain_default")) {
        show_value(film_grain_default, settings_.film_grain_default);
    }
    if (changed.contains("confirm_close_during_run")) {
        show_value(confirm_close, settings_.confirm_close_during_run);
    }
    if (changed_any(changed, graph_readout_keys) || changed_any(changed, graph_line_keys) ||
        changed_any(changed, readout_text_keys)) {
        show_readout_settings();
    }
    // Keep pending edits to defaults outside this change and refresh the list once.
    std::optional<std::set<std::string>> ticks;
    for (const std::string& key : changed) {
        if (!key.starts_with(default_compute_prefix)) continue;
        const std::string metric = key.substr(default_compute_prefix.size());
        const bool* ticked = settings_.default_compute(metric);
        if (!ticked) continue;
        if (!ticks) ticks = default_metrics->ticked();
        if (*ticked) {
            ticks->insert(metric);
        } else {
            ticks->erase(metric);
        }
    }
    if (ticks) default_metrics->set_ticked(*ticks);
}

QGroupBox* SettingsPanel::build_compare_box() {
    auto* compare_box = new QGroupBox(app::tr("Video Compare"));
    auto* compare_layout = new QVBoxLayout(compare_box);
    // Dropdown (1-9) instead of spin box so any value is one click away.
    decoded_videos = new QComboBox;
    for (int count = 1; count <= 9; ++count) {
        decoded_videos->addItem(QString::number(count), count);
    }
    // Keep narrow (fit single digit instead of stretching across the box).
    decoded_videos->setSizeAdjustPolicy(QComboBox::AdjustToContents);
    decoded_videos->setSizePolicy(QSizePolicy::Fixed, QSizePolicy::Fixed);
    decoded_videos->setToolTip(app::tr("Number of test videos kept actively decoding in the background (starting "
                                       "with the selected video, then alternating right and left) so arrow keys "
                                       "switch instantly. Each uses a hardware decoder (~250 MB RAM at 4K), plus "
                                       "the reference. Takes effect immediately, even during playback."));
    bind(decoded_videos, &Settings::compare_decoded_videos);
    // Place dropdown on the left before its label so it aligns with checkboxes above.
    auto* decoded_row = new QHBoxLayout;
    decoded_row->addWidget(decoded_videos);
    auto* decoded_label = new QLabel(app::tr("Number of test videos decoded simultaneously for fast switching "
                                             "between them"));
    decoded_label->setWordWrap(true);
    decoded_row->addWidget(decoded_label, 1);
    compare_layout->addLayout(decoded_row);
    return compare_box;
}

QGroupBox* SettingsPanel::build_window_box() {
    auto* window_box = new QGroupBox(app::tr("Window"));
    auto* window_layout = new QVBoxLayout(window_box);
    // Display each language in its native name so users can find theirs from any locale.
    language = new QComboBox;
    // Use uniform item sizes so Qt doesn't measure every CJK/Thai entry on construction
    // (which loads fallback system fonts, costing ~250 ms and ~20 MB RAM before the popup ever opens).
    if (auto* names = qobject_cast<QListView*>(language->view())) {
        names->setUniformItemSizes(true);
    }
    const QString windows = windows_language();
    QString windows_name = "English";
    for (const Language& item : languages()) {
        if (item.code == windows) {
            windows_name = item.name;
        }
    }
    language->addItem(theme::same_as_os_language(windows_name), "");
    for (const Language& item : languages()) {
        language->addItem(item.name, item.code);
    }
    bind(language, &Settings::language);
    // Compute combo width from entries covered by the current QRawFont (plus item 0 and
    // the active item) to avoid AdjustToContents triggering system-wide CJK/Thai font enumeration.
    language->setSizeAdjustPolicy(QComboBox::AdjustToMinimumContentsLengthWithIcon);
    language->setMinimumContentsLength(1);
    const QFontMetrics metrics = language->fontMetrics();
    const QRawFont own = QRawFont::fromFont(language->font());
    int widest = 0;
    for (int index = 0; index < language->count(); ++index) {
        const QString name = language->itemText(index);
        const QList<uint> letters = name.toUcs4();
        if (index == 0 || index == language->currentIndex() ||
            std::all_of(letters.begin(), letters.end(), [&own](uint letter) { return own.supportsCharacter(letter); })) {
            widest = std::max(widest, metrics.horizontalAdvance(name));
        }
    }
    QStyleOptionComboBox option;
    option.initFrom(language);
    language->setMinimumWidth(
        language->style()->sizeFromContents(QStyle::CT_ComboBox, &option, QSize(widest, metrics.height()), language)
            .width());
    language->setSizePolicy(QSizePolicy::Fixed, QSizePolicy::Fixed);
    language->setToolTip(app::tr("Display language for the interface. Takes effect on next launch. Logs, saved "
                                 "results, and exported files always stay in English."));
    window_layout->addLayout(control_row(app::tr("Language:"), {language}));
    // Video name shortening mode for Metric Graphs, Video Compare, and Worst Frames.
    video_names = combo(&Settings::video_names,
                        {{app::tr("Unique part only"), "differs"}, {app::tr("First and last characters"), "ends"},
                         {app::tr("Whole names"), "full"}});
    video_names->setSizeAdjustPolicy(QComboBox::AdjustToContents);
    video_names->setSizePolicy(QSizePolicy::Fixed, QSizePolicy::Fixed);
    video_names->setToolTip(
        app::tr("Controls how test video names are shortened in Metric Graphs, Video Compare, and Worst Frames. "
                "\"Unique part only\" trims the common prefix and suffix (e.g., \"…CRF 20\", \"…CRF 22\"). "
                "Tooltips, exports, and filenames always keep the full name."));
    video_name_start = new QSpinBox;
    video_name_start->setRange(0, 200);
    video_name_start->setToolTip(app::tr("Number of characters to keep from the beginning of each video filename."));
    bind(video_name_start, &Settings::video_name_start);
    video_name_end = new QSpinBox;
    video_name_end->setRange(0, 200);
    video_name_end->setToolTip(app::tr("Number of characters to keep from the end of each video filename."));
    bind(video_name_end, &Settings::video_name_end);
    video_name_ends = new QWidget;
    auto* ends_row = new QHBoxLayout(video_name_ends);
    ends_row->setContentsMargins(0, 0, 0, 0);
    ends_row->addWidget(new QLabel(app::tr("Characters from the start:")));
    ends_row->addWidget(video_name_start);
    ends_row->addWidget(new QLabel(app::tr("from the end:")));
    ends_row->addWidget(video_name_end);
    const auto follow_names = [this] {
        video_name_ends->setVisible(video_names->currentData().toString() == "ends");
    };
    connect(video_names, &QComboBox::currentIndexChanged, this, follow_names);
    follow_names();
    window_layout->addLayout(control_row(app::tr("Video names:"), {video_names, video_name_ends}));
    remember_position = checkbox(&Settings::remember_window_position, app::tr("Remember last window position"),
        app::tr("The window opens on the screen and in the place where it was last closed."));
    window_layout->addWidget(remember_position);
    remember_size = checkbox(&Settings::remember_window_size, app::tr("Remember last window size"),
        app::tr("The window opens at the size it was when last closed, including maximized."));
    window_layout->addWidget(remember_size);
    remember_videos = new QCheckBox(app::tr("Remember last open reference and test videos"));
    remember_videos->setToolTip(
        app::tr("Reopens the last reference and test videos that still exist on disk. Resolution tests are not "
                "reopened."));
    connect(remember_videos, &QCheckBox::toggled, this, [this](bool on) {
        if (!on) {
            // Clear saved video paths immediately when the user turns remembering off.
            settings_.remembered_reference.clear();
            settings_.remembered_tests.clear();
        }
    });
    bind(remember_videos, &Settings::remember_videos);
    window_layout->addWidget(remember_videos);
    check_updates = checkbox(
        &Settings::check_for_updates, app::tr("Check GitHub for a newer version at startup"),
        app::tr("Checks GitHub's public releases once at startup and notifies you only if a "
                "newer version is available. No personal data is sent."));
    window_layout->addWidget(check_updates);
    confirm_close = checkbox(
        &Settings::confirm_close_during_run, app::tr("Ask before closing the window during a run"),
        app::tr("Asks for confirmation before closing the window while a scoring run is in progress."));
    window_layout->addWidget(confirm_close);
    sync_metric = checkbox(&Settings::sync_metric_across_tabs, app::tr("Synchronize metric focus across tabs"),
        app::tr("When checked, selecting a metric in Metric Graphs, Worst Frames, or Video "
                "Compare switches the other two tabs to the same metric (when available). When "
                "unchecked, each tab keeps its own metric selection."));
    sync_metric->setObjectName("syncMetricAcrossTabs");
    window_layout->addWidget(sync_metric);
    // Keyboard shortcut enable toggle and reference-dialog button (placed atop ShortcutsPage).
    keyboard_shortcuts = checkbox(&Settings::keyboard_shortcuts, app::tr("Enable keyboard shortcuts"),
        keyboard_shortcuts_tip());
    keyboard_shortcuts->setObjectName("useKeyboardShortcuts");
    connect(key_bindings_signal(), &KeyBindingsSignal::changed, keyboard_shortcuts,
            [box = keyboard_shortcuts] { box->setToolTip(keyboard_shortcuts_tip()); });  // Refresh tooltip on rebind
    shortcuts_list_button = new QPushButton(app::tr("Keyboard shortcuts"));
    shortcuts_list_button->setObjectName("keyboardShortcuts");
    connect(shortcuts_list_button, &QPushButton::clicked, this, &SettingsPanel::shortcuts_requested);
    return window_box;
}

// ------------------------------------------------------------- for the window

void SettingsPanel::show_tools_status() {
    if (host_.checking_tools()) {
        ffmpeg_status->setText(app::tr("Checking FFmpeg\xE2\x80\xA6"));
        theme::style(ffmpeg_status, "color: {muted};");
        return;
    }
    const ToolsStatus tools = host_.tools();
    const std::vector<std::string> problems = tools.problems();
    QStringList said;
    for (const std::string& problem : problems) {
        said.append(tr_message(text_of(problem)));
    }
    ffmpeg_status->setText(problems.empty() ? app::tr("FFmpeg {version} and ffprobe found.",
                                                      {{"version", text_of(format_version(tools.ffmpeg.version))}})
                                            : said.join(' '));
    theme::style(ffmpeg_status, problems.empty() ? "color: {good};" : "color: {failed};");
}

void SettingsPanel::refresh_status() {
    show_tools_status();

    // Count saved results off the UI thread, cancelling any earlier in-flight count.
    counted_.reset();
    counted_folder_ = cache_folder();
    counting_cancel_.cancel();
    counting_cancel_ = CancelToken();
    counting_->setFuture(QtConcurrent::run([folder = counted_folder_, cancel = counting_cancel_] {
        return vml::cache_summary(folder, [&cancel] { return cancel.cancelled(); });
    }));
}

void SettingsPanel::show_ffmpeg_folder(const QString& directory) { ffmpeg_edit->setText(directory); }

QCheckBox* SettingsPanel::checkbox(bool Settings::*setting, const QString& label, const QString& tip) {
    auto* box = new QCheckBox(label);
    box->setToolTip(tip);
    bind(box, setting);
    return box;
}

void SettingsPanel::bind(QCheckBox* box, bool Settings::*setting) {
    show_value(box, settings_.*setting);
    connect(box, &QCheckBox::toggled, this,
            [this, setting](bool on) { on_edited([this, setting, on] { settings_.*setting = on; }); });
}

void SettingsPanel::bind(QSpinBox* box, int Settings::*setting) {
    show_value(box, settings_.*setting);
    connect(box, &QSpinBox::valueChanged, this,
            [this, setting](int value) { on_edited([this, setting, value] { settings_.*setting = value; }); });
}

void SettingsPanel::bind(QButtonGroup* group, std::string Settings::*setting) {
    show_value(group, settings_.*setting);
    on_chosen(group, this, [this, setting](QAbstractButton* button) {
        on_edited([this, setting, button] { settings_.*setting = button->property("value").toString().toStdString(); });
    });
}

template <typename Value>
void SettingsPanel::bind(QComboBox* box, Value Settings::*setting) {
    show_value(box, settings_.*setting);
    connect(box, &QComboBox::currentIndexChanged, this, [this, box, setting] {
        on_edited([this, box, setting] {
            if constexpr (std::is_same_v<Value, std::string>) {
                settings_.*setting = box->currentData().toString().toStdString();
            } else {
                settings_.*setting = box->currentData().template value<Value>();
            }
        });
    });
}
template void SettingsPanel::bind(QComboBox*, bool Settings::*);
template void SettingsPanel::bind(QComboBox*, int Settings::*);
template void SettingsPanel::bind(QComboBox*, std::string Settings::*);

void SettingsPanel::bind(const std::map<std::string, QCheckBox*>& boxes, const std::vector<std::string>& order,
                         std::vector<std::string> Settings::*setting) {
    show_value(boxes, settings_.*setting);
    const auto take = [this, &boxes, &order, setting] {
        std::vector<std::string> ticked;
        for (const std::string& key : order) {
            if (boxes.at(key)->isChecked()) {
                ticked.push_back(key);
            }
        }
        for (const std::string& key : settings_.*setting) {
            if (!boxes.contains(key)) {
                ticked.push_back(key);  // Preserve unrecognized keys from newer versions
            }
        }
        settings_.*setting = std::move(ticked);
    };
    for (const auto& [key, box] : boxes) {
        connect(box, &QCheckBox::toggled, this, [this, take] { on_edited(take); });
    }
}

void SettingsPanel::on_edited(const std::function<void()>& change) {
    const Settings before = settings_;  // Snapshot to diff what changed
    if (change) {
        change();
    }
    read_typed_text();
    show_export_colors();
    emit decoded_videos_changed(settings_.compare_decoded_videos);
    apply_global_changes(before);
    // Applies to newly added rows only; existing rows keep their per-row options.
    emit defaults_changed();
    host_.save();
    // Skip re-probing FFmpeg or recounting cache if only path formatting changed.
    const bool ffmpeg_moved = !same_folder(settings_.ffmpeg_dir, before.ffmpeg_dir);
    if (ffmpeg_moved) {
        emit ffmpeg_folder_changed();
    }
    host_.when_saved([this] { on_saved(); });
    if (ffmpeg_moved || !same_folder(settings_.cache_dir, before.cache_dir)) {
        refresh_status();
    }
}

void SettingsPanel::on_saved() {
    // Notify MainWindow if a restart-required setting (language) changed, or clear the notice if reverted.
    const bool language_later = settings_.language != started_language_;
    const QString what =
        language_later ? app::tr("The new language shows when VideoMetricsLab is next started.") : QString();
    if (what != restart_said_) {
        restart_said_ = what;
        emit restart_needed(what);
    }
    // Report save on the tab-bar indicator (after clearing any reverted restart notice).
    say(app::tr("Settings saved."), ExportIndicator::Note::done, note_from::settings_save);
}

void SettingsPanel::read_typed_text() {
    // Normalize typed folder paths (stripping quotes from "Copy as path" and resolving
    // relative export paths against default_export_folder()).
    if (!run_active_) {  // Keep FFmpeg and cache folders frozen while a run is active
        settings_.ffmpeg_dir = shown_as_kept(ffmpeg_edit, typed_folder(ffmpeg_edit->text()));
        settings_.cache_dir = shown_as_kept(cache_edit, typed_folder(cache_edit->text()));
    }
    settings_.export_dir = shown_as_kept(export_edit, typed_folder(export_edit->text(), default_export_folder()));
    read_notification_texts();
}

void SettingsPanel::set_run_active(bool active) {
    // Lock settings read live during a run (FFmpeg folder, saved-results folder, Delete, Import).
    // Set run_active_ before disabling widgets so focus-out editingFinished skips folder commits.
    run_active_ = active;
    const QString why = active ? app::tr("Locked while metrics are calculated: the run uses it.") : QString();
    for (QWidget* widget : run_locked_) {
        widget->setEnabled(!active);
        // Save/restore each widget's original tooltip around the locked state.
        if (active) {
            widget->setProperty("unlockedToolTip", widget->toolTip());
            widget->setToolTip(why);
        } else if (widget->property("unlockedToolTip").isValid()) {
            widget->setToolTip(widget->property("unlockedToolTip").toString());
        }
    }
    if (active) {
        const QString text = app::tr("Metrics are being calculated: the FFmpeg folder, the saved results' folder and "
                                     "deleting saved results are locked until the run ends, because the run uses "
                                     "them. Everything else can be changed now.");
        run_lock_note->setText(text);
    }
    run_lock_note->setVisible(active);
    if (!active) {
        commit_typed_folders();  // Apply any folder edits typed right as the run started
    }
}

void SettingsPanel::commit_typed_folders() {
    if (!run_active_ && (!same_folder(ffmpeg_edit->text().toStdString(), settings_.ffmpeg_dir) ||
                         !same_folder(cache_edit->text().toStdString(), settings_.cache_dir))) {
        on_edited();
    }
}

void SettingsPanel::apply_global_changes(const Settings& before) {
    if (settings_.keyboard_shortcuts != before.keyboard_shortcuts) {
        emit keyboard_shortcuts_changed();
    }
    if (settings_.sync_metric_across_tabs && !before.sync_metric_across_tabs) {
        emit metric_sync_turned_on();
    }
    if (settings_.theme != before.theme || settings_.light_look != before.light_look ||
        settings_.dark_look != before.dark_look) {
        // MainWindow's changeEvent handles repainting after theme::apply_theme.
        theme::apply_theme(text_of(settings_.theme), text_of(settings_.light_look), text_of(settings_.dark_look));
        if (accent_value.isEmpty()) {
            set_accent(QString());  // Refresh displayed hex for the active look/system accent
        }
    }
    // Apply accent immediately only when global appearance is active (skip in isolated unit tests).
    if (settings_.accent_colour != before.accent_colour && theme::appearance_applied()) {
        theme::apply_appearance(theme::accent_of(settings_.accent_colour));
        if (accent_value.isEmpty()) {
            set_accent(QString());  // Refresh displayed hex after clearing a custom accent
        }
    }
}

SettingsPanel::FolderRow SettingsPanel::folder_row(QLineEdit* edit, const QString& if_blank, const QString& question,
                                                   bool programs) {
    edit->setPlaceholderText(if_blank);
    connect(edit, &QLineEdit::editingFinished, this, [this] { on_edited(); });
    auto* browse = new QPushButton(app::tr("Browse"));
    connect(browse, &QPushButton::clicked, this,
            [this, question, edit, programs] { pick_directory(question, edit, programs); });
    auto* row = new QHBoxLayout;
    row->addWidget(edit, 1);
    row->addWidget(browse);
    return {row, browse};
}

void SettingsPanel::pick_directory(const QString& title, QLineEdit* edit, bool programs) {
    const QString directory = (programs ? dialogs_.choose_program_folder : dialogs_.choose_folder)(title, edit->text());
    if (!directory.isEmpty()) {
        edit->setText(directory);
        on_edited();
    }
}

void SettingsPanel::say(const QString& text, ExportIndicator::Note kind, const QString& from) const {
    host_.notify(text, kind, from);
}

}  // namespace vml::app
