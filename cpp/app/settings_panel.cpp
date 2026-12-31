#include "settings_panel.h"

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
#include "shortcuts.h"
#include "shortcuts_page.h"
#include "tab_widgets.h"
#include "theme.h"
#include "vml/app_log.h"
#include "vml/crop_detect.h"
#include "vml/cvvdp.h"
#include "vml/gpu_choice.h"
#include "vml/gpu_frames.h"
#include "vml/metric_cache.h"
#include "vml/metric_presentation.h"
#include "vml/option_values.h"
#include "vml/platform/system.h"
#include "vml/saved_index.h"
#include "vml/saved_results.h"
#include "vml/segment_presets.h"
#include "vml/segment_profiles.h"
#include "vml/vship.h"
#include "widgets.h"
#include "window_helpers.h"

// Use app::tr (from i18n.h) rather than QObject::tr(), which falls back to English.
namespace vml::app {

namespace {

const app_log::Logger logger("vml.settings_panel");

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

QString text_of(const std::string& text) { return QString::fromStdString(text); }

QHBoxLayout* control_row(const QString& label, std::initializer_list<QWidget*> controls) {
    auto* row = new QHBoxLayout;
    row->addWidget(new QLabel(label));
    for (QWidget* control : controls) row->addWidget(control);
    row->addStretch(1);
    return row;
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

// Shows `folder` in the system's file manager, made first if it is not there yet.
void open_folder(const std::filesystem::path& folder) {
    std::error_code ignored;
    std::filesystem::create_directories(folder, ignored);
    QDesktopServices::openUrl(QUrl::fromLocalFile(app::text_of(folder)));
}

// Strips Qt mnemonic ampersands, HTML tags, and trailing colons from a control label.
QString clean_setting_label(QString text) {
    if (text.contains(QLatin1Char('<'))) {
        QTextDocument doc;
        doc.setHtml(text);
        text = doc.toPlainText();
    }
    text.replace(QStringLiteral("&&"), QStringLiteral("\x01"));
    text.remove(QLatin1Char('&'));
    text.replace(QStringLiteral("\x01"), QStringLiteral("&"));
    text = text.simplified();
    if (text.endsWith(QLatin1Char(':'))) {
        text.chop(1);
    }
    return text.trimmed();
}

// Returns the nearest enclosing QGroupBox title within `page`, or empty if untitled.
QString enclosing_group_title(const QWidget* widget, const QWidget* page) {
    for (const QWidget* cur = widget; cur != nullptr && cur != page; cur = cur->parentWidget()) {
        if (const auto* box = qobject_cast<const QGroupBox*>(cur); box != nullptr) {
            return clean_setting_label(box->title());
        }
    }
    return {};
}

// Returns the first focusable input widget inside `widget` (or `widget` itself).
QWidget* first_focusable_widget(QWidget* widget) {
    if (widget == nullptr) {
        return nullptr;
    }
    if (qobject_cast<QLineEdit*>(widget) != nullptr || qobject_cast<QComboBox*>(widget) != nullptr ||
        qobject_cast<QAbstractSpinBox*>(widget) != nullptr || qobject_cast<QAbstractButton*>(widget) != nullptr ||
        qobject_cast<QPlainTextEdit*>(widget) != nullptr || qobject_cast<QListWidget*>(widget) != nullptr) {
        return widget;
    }
    for (QWidget* child : widget->findChildren<QWidget*>()) {
        if (qobject_cast<QLineEdit*>(child) != nullptr || qobject_cast<QComboBox*>(child) != nullptr ||
            qobject_cast<QAbstractSpinBox*>(child) != nullptr || qobject_cast<QAbstractButton*>(child) != nullptr ||
            qobject_cast<QPlainTextEdit*>(child) != nullptr || qobject_cast<QListWidget*>(child) != nullptr) {
            return child;
        }
    }
    return widget;
}

// Returns the first focusable widget inside a layout item (widget or nested layout).
QWidget* first_focusable_in_item(QLayoutItem* item) {
    if (item == nullptr) {
        return nullptr;
    }
    if (QWidget* widget = item->widget(); widget != nullptr) {
        return first_focusable_widget(widget);
    }
    if (QLayout* layout = item->layout(); layout != nullptr) {
        for (int i = 0; i < layout->count(); ++i) {
            if (QWidget* found = first_focusable_in_item(layout->itemAt(i)); found != nullptr) {
                return found;
            }
        }
    }
    return nullptr;
}

// True if `widget` is inside a MetricList (whose brief QLabels should not duplicate checkboxes).
bool inside_metric_list(const QWidget* widget, const QWidget* page) {
    for (const QWidget* cur = widget; cur != nullptr && cur != page; cur = cur->parentWidget()) {
        if (qobject_cast<const MetricList*>(cur) != nullptr) {
            return true;
        }
    }
    return false;
}

// Scrolls every ancestor QScrollArea so `target` is visible.
void scroll_ancestors_to(QWidget* target) {
    for (QWidget* cur = target != nullptr ? target->parentWidget() : nullptr; cur != nullptr;
         cur = cur->parentWidget()) {
        if (auto* area = qobject_cast<QScrollArea*>(cur); area != nullptr) {
            area->ensureWidgetVisible(target, 24, 48);
        }
    }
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
    auto* search_row = new QHBoxLayout;
    search_row->setContentsMargins(0, 0, 0, 0);
    search_edit = new QLineEdit;
    search_edit->setObjectName(QStringLiteral("settingsSearch"));
    search_edit->setPlaceholderText(app::tr("Search settings..."));
    search_edit->setAccessibleName(search_edit->placeholderText());
    search_edit->setClearButtonEnabled(true);
    search_edit->setMaximumWidth(search_edit->fontMetrics().averageCharWidth() * 44);
    search_edit->installEventFilter(this);
    connect(search_edit, &QLineEdit::textChanged, this, &SettingsPanel::update_search_results);
    search_row->addWidget(search_edit, 1);
    search_status = new QLabel;
    search_status->setObjectName(QStringLiteral("settingsSearchStatus"));
    theme::style(search_status, "color: {muted};");
    search_status->hide();
    search_row->addWidget(search_status);
    search_row->addStretch(1);
    layout->addLayout(search_row);

    search_results = new QListWidget;
    search_results->setObjectName(QStringLiteral("settingsSearchResults"));
    search_results->setAccessibleName(search_edit->placeholderText());
    search_results->setVerticalScrollBarPolicy(Qt::ScrollBarAlwaysOff);
    search_results->setHorizontalScrollBarPolicy(Qt::ScrollBarAlwaysOff);
    search_results->setUniformItemSizes(true);
    search_results->installEventFilter(this);
    search_results->hide();
    connect(search_results, &QListWidget::itemActivated, this, [this](QListWidgetItem* item) {
        if (item != nullptr) {
            activate_search_result(item->data(Qt::UserRole).toInt());
        }
    });
    connect(search_results, &QListWidget::itemClicked, this, [this](QListWidgetItem* item) {
        if (item != nullptr) {
            activate_search_result(item->data(Qt::UserRole).toInt());
        }
    });
    layout->addWidget(search_results);

    search_empty_ = new QLabel(app::tr("No matching settings."));
    theme::style(search_empty_, "color: {muted};");
    search_empty_->setWordWrap(true);
    search_empty_->hide();
    layout->addWidget(search_empty_);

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
    build_search_index();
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

QGroupBox* SettingsPanel::build_storage_box() {
    auto* storage_box = new QGroupBox(app::tr("Storage"));
    auto* storage_form = new QFormLayout(storage_box);
    export_edit = new QLineEdit(export_folder_in_use(settings_.export_dir));  // Resolved active export folder
    const FolderRow exports =
        folder_row(export_edit, app::tr("blank = Documents"), app::tr("Where should exports be written?"));
    storage_form->addRow(app::tr("Export folder:"), exports.row);

    // Color theme and optional background/text overrides for exported PNG graphs.
    const QString colors_tip =
        app::tr("Colors used for exported PNG graphs (Metric Graphs, Bitrate Viewer, Worst Frames, and BD-rate). "
                "Custom Background or Text colors override the selected theme; use Reset color in the picker to "
                "revert. Line styles follow Settings > Appearance > Graphs.");
    export_graph_theme = combo(&Settings::export_graph_theme,
                               {{app::tr("Same as the window"), "window"}, {app::tr("Light"), "light"},
                                {app::tr("Dark"), "dark"}});
    export_graph_theme->setSizeAdjustPolicy(QComboBox::AdjustToContents);
    export_graph_theme->setSizePolicy(QSizePolicy::Fixed, QSizePolicy::Fixed);
    export_graph_theme->setToolTip(colors_tip);
    export_background_button = new QPushButton;
    export_background_button->setToolTip(colors_tip);
    connect(export_background_button, &QPushButton::clicked, this, [this] {
        choose_export_color(export_background_button, app::tr("Exported graphs' background"));
    });
    export_text_button = new QPushButton;
    export_text_button->setToolTip(colors_tip);
    connect(export_text_button, &QPushButton::clicked, this,
            [this] { choose_export_color(export_text_button, app::tr("Exported graphs' text")); });
    auto* export_colors_row = new QHBoxLayout;
    export_colors_row->addWidget(export_graph_theme);
    export_colors_row->addWidget(export_background_button);
    export_colors_row->addWidget(export_text_button);
    export_colors_row->addStretch(1);
    storage_form->addRow(app::tr("Exported graphs:"), export_colors_row);
    show_export_colors();

    storage_form->addRow(app::tr("Exports include:"), build_export_choices());
    storage_form->addRow(app::tr("Quick saves:"), build_quick_save_choices());
    storage_form->addRow(app::tr("After each run:"), build_after_run_export());



    // Session log folder, Open, Copy log, and Export log controls.
    log_label = new QLabel(text_of(app_log::log_dir()));
    log_label->setTextInteractionFlags(Qt::TextSelectableByMouse);
    log_label->setToolTip(
        app::tr("Records setup details, run steps, and full error messages for each session. "
                "Include these files when reporting a bug."));
    auto* open_logs = new QPushButton(app::tr("Open"));
    connect(open_logs, &QPushButton::clicked, this, [] { open_folder(app_log::log_dir()); });
    auto* export_log_button = new QPushButton(app::tr("Export log"));
    export_log_button->setToolTip(
        app::tr("Saves all log files into a single ZIP archive for bug reports."));
    connect(export_log_button, &QPushButton::clicked, this, [this] { on_export_log(); });
    auto* copy_log_button = new QPushButton(app::tr("Copy log"));
    copy_log_button->setToolTip(app::tr(
        "Copies the most recent scoring session log to the clipboard."));
    connect(copy_log_button, &QPushButton::clicked, this, [this] { on_copy_log(); });
    auto* log_row = new QHBoxLayout;
    log_row->addWidget(log_label, 1);
    log_row->addWidget(open_logs);
    log_row->addWidget(copy_log_button);
    log_row->addWidget(export_log_button);
    storage_form->addRow(app::tr("Log files:"), log_row);
    return storage_box;
}

QGroupBox* SettingsPanel::build_reading_videos_box() {
    // Options that perform extra video reads beyond normal scoring, each paired with a
    // muted explanation of its benefit and time/storage cost.
    auto* box = new QGroupBox(app::tr("Extra video scans"));
    auto* layout = new QVBoxLayout(box);
    layout->addWidget(muted_note(app::tr("These options read additional data from video files beyond normal scoring. "
                                         "For long films or network drives, this can take several minutes.")));
    // Helper to pair a checkbox with an indented muted description (optionally nested under a parent option).
    const int text_indent = style()->pixelMetric(QStyle::PM_IndicatorWidth, nullptr, this) +
                            style()->pixelMetric(QStyle::PM_CheckBoxLabelSpacing, nullptr, this);
    const auto add_choice = [this, layout, text_indent](QCheckBox* check, bool Settings::*setting, const QString& tip,
                                                         const QString& line, bool indent) {
        // Convert to rich text so Qt wraps long tooltips.
        check->setToolTip(Qt::convertFromPlainText(tip, Qt::WhiteSpaceNormal));
        bind(check, setting);
        auto* muted = new QLabel(line);
        muted->setWordWrap(true);
        // Top-align wrapped text rather than centering vertically.
        muted->setAlignment(Qt::AlignLeft | Qt::AlignTop);
        // Dim the description along with its checkbox when disabled.
        theme::style(muted, "QLabel {{ color: {muted}; }} QLabel:disabled {{ color: {dimmed}; }}");
        muted->setContentsMargins(text_indent, 0, 0, 0);
        auto* column = new QVBoxLayout;
        column->setContentsMargins(indent ? text_indent : 0, 0, 0, 0);
        column->setSpacing(2);
        column->addWidget(check);
        column->addWidget(muted);
        layout->addSpacing(6);
        layout->addLayout(column);
        return muted;
    };

    check_frame_counts = new QCheckBox(app::tr("Confirm \"may be out of sync\" warnings by counting frames"));
    add_choice(check_frame_counts, &Settings::check_frame_counts,
               app::tr("If an encoder drops or duplicates frames, every frame after that point is compared against "
                       "the wrong reference frame, invalidating later scores.\n\n"
                       "VideoMetricsLab checks frame counts stored in MP4 and mkvmerge MKV headers, but files created "
                       "by FFmpeg or HandBrake usually omit them.\n\n"
                       "When enabled, files without stored frame counts are scanned from start to finish after scoring "
                       "to confirm whether they are out of sync or a false alarm. This can add several minutes per "
                       "film over a network drive. Takes effect on the next run."),
               app::tr("Verifies \"may be out of sync\" warnings by scanning the video from start to finish after "
                       "scoring when the container does not store a frame count (such as FFmpeg or HandBrake files). "
                       "Takes seconds for short clips, or a few minutes for a full film (longer over a network). "
                       "Uses no extra disk space."),
               false);

    align_by_content = new QCheckBox(app::tr("Align test videos to the reference by content"));
    add_choice(align_by_content, &Settings::align_by_content,
               app::tr("When a test video has a different duration from the reference, VideoMetricsLab searches the "
                       "reference for matching frames. If the videos match from the start or at a constant offset, "
                       "the overlapping portion is scored automatically. Otherwise, the video is skipped and the "
                       "reason (such as dropped frames or no match) is shown.\n\n"
                       "Alignment runs once per pair and is cached with saved results. Raw streams (.264, .265) "
                       "cannot be aligned yet. When disabled, mismatched videos require a manual range."),
               app::tr("Automatically finds the matching portion when a test video is shorter or longer than the "
                       "reference (e.g., a trimmed encode or different release). Samples a few short segments per "
                       "pair (a few seconds, ~3 KB cached). Videos that cannot be seeked directly require the option "
                       "below."),
               false);

    align_whole_video = new QCheckBox(app::tr("Allow full-file decode for alignment"));
    QLabel* whole_line = add_choice(
        align_whole_video, &Settings::align_whole_video,
        app::tr("H.264, HEVC, and VVC videos also decode from the start when film grain synthesis is active or "
                "timestamps are missing.\n\n"
                "On a network drive, transfer speed limits reading before decoding (at 1 Gb/s, ~110 MB/s, or ~8 min "
                "for a 50 GB UHD remux).\n\n"
                "Previously aligned pairs are loaded from saved results without re-reading the videos."),
        app::tr("Allows content alignment on videos that cannot be seeked directly (such as MPEG-2, VC-1, or VP9; "
                "only H.264, HEVC, VVC, and AV1 in MKV/MP4 support direct seeking) by decoding from the start. "
                "For a 2-hour film, this takes ~2–10 min at 1080p or ~10–40 min at 2160p (longer over a network). "
                "When disabled, these pairs require a manual range or start offset."),
        true);
    // Whole-video alignment only applies when content alignment is enabled.
    const auto follow_align = [this, whole_line] {
        align_whole_video->setEnabled(align_by_content->isChecked());
        whole_line->setEnabled(align_by_content->isChecked());
    };
    connect(align_by_content, &QCheckBox::toggled, this, follow_align);
    follow_align();

    recognise_remuxes = new QCheckBox(app::tr("Recognize scored test videos even after they're remuxed"));
    add_choice(recognise_remuxes, &Settings::recognise_test_remuxes,
               app::tr("Keeps saved scores when a video is remuxed (e.g., raw stream to MKV, or MKV to MP4) by "
                       "matching its video stream rather than its file.\n\n"
                       "After scoring, each video is read once in the background to fingerprint its stream (a few "
                       "minutes for a film over a network drive). Remuxed references are recognized the same way.\n\n"
                       "When disabled, videos are matched by file only, and remuxed files are scored again."),
               app::tr("Reuses saved scores after a video is remuxed (e.g., raw stream to MKV, or MKV to MP4) by "
                       "fingerprinting its video stream in the background after scoring (< 1 KB per video; takes a "
                       "few minutes per film over a network). Only applies to videos scored while this option is on."),
               false);
    return box;
}

QGroupBox* SettingsPanel::build_saved_scores_box() {
    // Saved Results display rules: version-selection rule, card layout, and details columns.
    auto* box = new QGroupBox(app::tr("Saved scores"));
    auto* layout = new QVBoxLayout(box);
    auto* versions = new QLabel(app::tr("When a metric has several saved scores:"));
    versions->setWordWrap(true);
    layout->addWidget(versions);
    saved_pick = combo(&Settings::saved_score_pick,
                       {{app::tr("Match Videos tab settings"), QStringLiteral("videos")},
                        {app::tr("Newest score"), QStringLiteral("newest")},
                        {app::tr("Newest app version"), QStringLiteral("newest_app")}});
    saved_pick->setObjectName(QStringLiteral("savedScorePick"));
    saved_pick->setToolTip(app::tr(
        "Chooses which saved score is shown on each card and used by Metric Graphs and exports (unless you select "
        "another in the details panel). \"Match Videos tab settings\" matches your current settings and falls "
        "back to the newest score."));
    saved_device = combo(&Settings::saved_score_device, {{app::tr("Any device"), QStringLiteral("any")},
                                                          {app::tr("Prefer GPU"), QStringLiteral("gpu")},
                                                          {app::tr("Prefer CPU"), QStringLiteral("cpu")}});
    saved_engine = combo(&Settings::saved_score_engine,
                         {{app::tr("Any engine"), QStringLiteral("any")},
                          {app::tr("Prefer VideoMetricsLab"), QStringLiteral("app")},
                          {app::tr("Prefer FFmpeg"), QStringLiteral("ffmpeg")}});
    for (QComboBox* first : {saved_device, saved_engine}) {
        first->setToolTip(app::tr("When multiple scores tie for newest, prefers scores from this device or engine. "
                                  "Ignored when \"Match Videos tab settings\" is selected."));
    }
    const auto follow_pick = [this] {
        const bool own = saved_pick->currentData().toString() != QStringLiteral("videos");
        saved_device->setEnabled(own);
        saved_engine->setEnabled(own);
    };
    connect(saved_pick, &QComboBox::currentIndexChanged, this, follow_pick);
    follow_pick();
    layout->addLayout(control_row(app::tr("Use:"), {saved_pick, saved_device, saved_engine}));
    // Card display mode: one active card per metric vs one card per saved version.
    saved_versions_used = new QRadioButton(app::tr("One card per metric (with version count)"));
    saved_versions_used->setToolTip(
        app::tr("Shows the active score on each card. Open the details panel to view and switch between all saved "
                "versions."));
    auto* saved_versions_each = new QRadioButton(app::tr("Separate card for each saved version"));
    saved_versions_each->setToolTip(
        app::tr("Shows a separate card with its save date for each version; click the radio button on a card to "
                "select it."));
    saved_versions_used->setProperty("value", "used");
    saved_versions_each->setProperty("value", "each");
    auto* group = new QButtonGroup(box);
    group->addButton(saved_versions_used);
    group->addButton(saved_versions_each);
    auto* versions_shown = new QWidget;
    auto* show_row = new QHBoxLayout(versions_shown);
    show_row->setContentsMargins(0, 0, 0, 0);
    show_row->addWidget(new QLabel(app::tr("Show:")));
    show_row->addWidget(saved_versions_used);
    show_row->addWidget(saved_versions_each);
    show_row->addStretch(1);
    layout->addWidget(versions_shown);
    bind(group, &Settings::saved_score_versions);

    auto* columns = new QLabel(app::tr("Columns shown in the score details panel (in addition to metric and score):"));
    columns->setWordWrap(true);
    layout->addWidget(columns);
    // Arrange details-column checkboxes in 4-row vertical groups (basic stats, worst tails, metadata).
    auto* grid = new QGridLayout;
    const std::vector<std::string>& keys = saved_details_column_keys();
    for (int index = 0; index < static_cast<int>(keys.size()); ++index) {
        const std::string& key = keys[static_cast<std::size_t>(index)];
        const auto [label, tip] = saved_details_column(key);
        auto* tick = new QCheckBox(label);
        tick->setObjectName(QStringLiteral("savedDetails_") + QString::fromStdString(key));
        tick->setToolTip(tip);
        saved_details_boxes[key] = tick;
        grid->addWidget(tick, index % 4, index / 4);
    }
    bind(saved_details_boxes, keys, &Settings::saved_details_columns);
    grid->setColumnStretch(4, 1);
    layout->addLayout(grid);
    return box;
}

void SettingsPanel::show_saved_results_section() {
    clear_search();
    for (int index = 0; index < sections->count(); ++index) {
        if (sections->tabText(index) == app::tr("Saved Results")) {
            sections->setCurrentIndex(index);
        }
    }
}

void SettingsPanel::show_shortcuts_section() {
    clear_search();
    for (int index = 0; index < sections->count(); ++index) {
        if (qobject_cast<ShortcutsPage*>(sections->widget(index)) != nullptr) {
            sections->setCurrentIndex(index);
        }
    }
}

void SettingsPanel::build_search_index() {
    search_index_.clear();
    const auto service_row_for = [this](const QWidget* widget) -> int {
        if (service_pages == nullptr || widget == nullptr) {
            return -1;
        }
        for (int r = 0; r < service_pages->count(); ++r) {
            const QWidget* svc = service_pages->widget(r);
            if (svc != nullptr && (svc == widget || svc->isAncestorOf(widget))) {
                return r;
            }
        }
        return -1;
    };
    const auto service_group = [this, &service_row_for](const QWidget* widget, const QWidget* page) -> QString {
        const int row = service_row_for(widget);
        if (row >= 0 && notify_services != nullptr && row < notify_services->count()) {
            if (const QListWidgetItem* item = notify_services->item(row); item != nullptr) {
                const QString name = clean_setting_label(item->text());
                if (!name.isEmpty()) {
                    return name;
                }
            }
        }
        return enclosing_group_title(widget, page);
    };
    const auto add_entry = [this](int tab_index, const QString& tab_name, const QString& group_title,
                                  const QString& label, const QString& extra, QWidget* target,
                                  QTableWidget* table = nullptr, int table_row = -1, int service_row = -1) {
        if (label.isEmpty()) {
            return;
        }
        QString searchable = label + QLatin1Char(' ') + tab_name;
        if (!group_title.isEmpty()) {
            searchable += QLatin1Char(' ') + group_title;
        }
        if (!extra.isEmpty()) {
            searchable += QLatin1Char(' ') + extra;
        }
        search_index_.push_back(SearchEntry{tab_index, tab_name, group_title, label, searchable, target, table,
                                            table_row, service_row});
    };

    const QSet<QString> generic_buttons = {
        clean_setting_label(app::tr("Browse...")), clean_setting_label(app::tr("Browse")),
        clean_setting_label(app::tr("Open")),      clean_setting_label(app::tr("Test")),
        clean_setting_label(app::tr("New")),       clean_setting_label(app::tr("Rename")),
        clean_setting_label(app::tr("Delete")),    clean_setting_label(app::tr("Delete...")),
        clean_setting_label(app::tr("Cancel")),    clean_setting_label(app::tr("Add")),
        clean_setting_label(app::tr("Remove")),
    };

    for (int tab = 0; tab < sections->count(); ++tab) {
        QWidget* page = sections->widget(tab);
        const QString tab_name = sections->tabText(tab);
        if (page == nullptr) {
            continue;
        }

        // ShortcutsPage has its own tables and internal search box: index its top toggle + table action rows.
        if (qobject_cast<ShortcutsPage*>(page) != nullptr) {
            if (keyboard_shortcuts != nullptr) {
                add_entry(tab, tab_name, {}, clean_setting_label(keyboard_shortcuts->text()),
                          keyboard_shortcuts->toolTip(), keyboard_shortcuts);
            }
            for (QTableWidget* table : page->findChildren<QTableWidget*>()) {
                const QString group = enclosing_group_title(table, page);
                for (int r = 0; r < table->rowCount(); ++r) {
                    if (const QTableWidgetItem* item = table->item(r, 0); item != nullptr) {
                        add_entry(tab, tab_name, group, clean_setting_label(item->text()), item->toolTip(), table,
                                  table, r, -1);
                    }
                }
            }
            continue;
        }

        std::set<QWidget*> indexed;

        // 1. QFormLayout rows: pair LabelRole text with FieldRole's primary focusable control.
        for (QFormLayout* form : page->findChildren<QFormLayout*>()) {
            for (int r = 0; r < form->rowCount(); ++r) {
                QLayoutItem* label_item = form->itemAt(r, QFormLayout::LabelRole);
                QLayoutItem* field_item = form->itemAt(r, QFormLayout::FieldRole);
                if (label_item == nullptr || field_item == nullptr) {
                    continue;
                }
                const auto* label_widget = qobject_cast<QLabel*>(label_item->widget());
                if (label_widget == nullptr) {
                    continue;
                }
                const QString label = clean_setting_label(label_widget->text());
                if (label.isEmpty()) {
                    continue;
                }
                QWidget* target = first_focusable_in_item(field_item);
                if (target == nullptr || indexed.contains(target)) {
                    continue;
                }
                indexed.insert(target);
                const QString extra = label_widget->toolTip() + QLatin1Char(' ') + target->toolTip();
                add_entry(tab, tab_name, service_group(target, page), label, extra, target, nullptr, -1,
                          service_row_for(target));
            }
        }

        // 2. Named two-column QGridLayout rows (e.g. Appearance > Look / Readout / Graphs).
        for (QGridLayout* grid : page->findChildren<QGridLayout*>()) {
            if (inside_metric_list(grid->parentWidget(), page)) {
                continue;
            }
            if (grid->columnCount() < 2) {
                continue;
            }
            for (int r = 0; r < grid->rowCount(); ++r) {
                QLayoutItem* left = grid->itemAtPosition(r, 0);
                QLayoutItem* right = grid->itemAtPosition(r, 1);
                if (left == nullptr || right == nullptr || left == right) {
                    continue;
                }
                const auto* label_widget = qobject_cast<QLabel*>(left->widget());
                if (label_widget == nullptr) {
                    continue;
                }
                const QString label = clean_setting_label(label_widget->text());
                if (label.isEmpty()) {
                    continue;
                }
                QWidget* target = first_focusable_in_item(right);
                if (target == nullptr || indexed.contains(target)) {
                    continue;
                }
                indexed.insert(target);
                const QString extra = label_widget->toolTip() + QLatin1Char(' ') + target->toolTip();
                add_entry(tab, tab_name, service_group(target, page), label, extra, target, nullptr, -1,
                          service_row_for(target));
            }
        }

        // 3. Checkboxes and radio buttons (including MetricList checkboxes, whose tooltip holds metric_tip()).
        for (QAbstractButton* btn : page->findChildren<QAbstractButton*>()) {
            const bool is_toggle =
                qobject_cast<QCheckBox*>(btn) != nullptr || qobject_cast<QRadioButton*>(btn) != nullptr;
            if (!is_toggle || indexed.contains(btn)) {
                continue;
            }
            const QString label = clean_setting_label(btn->text());
            if (label.isEmpty()) {
                continue;
            }
            indexed.insert(btn);
            add_entry(tab, tab_name, service_group(btn, page), label, btn->toolTip(), btn, nullptr, -1,
                      service_row_for(btn));
        }

        // 4. Notification service list rows (Pushover, Discord, Gotify, ntfy, Pushbullet, Slack, Telegram, Webhook).
        if (notify_services != nullptr && page->isAncestorOf(notify_services)) {
            const QString group = enclosing_group_title(notify_services, page);
            for (int r = 0; r < notify_services->count(); ++r) {
                if (const QListWidgetItem* item = notify_services->item(r); item != nullptr) {
                    add_entry(tab, tab_name, group, clean_setting_label(item->text()), item->toolTip(),
                              notify_services, nullptr, -1, r);
                }
            }
        }

        // 5. Meaningful standalone action buttons (skip generic Browse/Open/Reset/Test/Delete buttons).
        for (QPushButton* btn : page->findChildren<QPushButton*>()) {
            if (indexed.contains(btn)) {
                continue;
            }
            const QString label = clean_setting_label(btn->text());
            if (label.isEmpty() || generic_buttons.contains(label)) {
                continue;
            }
            indexed.insert(btn);
            add_entry(tab, tab_name, service_group(btn, page), label, btn->toolTip(), btn, nullptr, -1,
                      service_row_for(btn));
        }
    }
}

void SettingsPanel::update_search_results(const QString& query) {
    const QStringList tokens = query.trimmed().split(QLatin1Char(' '), Qt::SkipEmptyParts);
    if (tokens.isEmpty()) {
        search_results->clear();
        search_results->hide();
        search_empty_->hide();
        search_status->hide();
        sections->show();
        return;
    }

    sections->hide();
    search_results->clear();
    for (int i = 0; i < static_cast<int>(search_index_.size()); ++i) {
        const SearchEntry& entry = search_index_[static_cast<std::size_t>(i)];
        bool match = true;
        for (const QString& token : tokens) {
            if (!entry.search_text.contains(token, Qt::CaseInsensitive)) {
                match = false;
                break;
            }
        }
        if (!match) {
            continue;
        }
        const QString where = entry.group_title.isEmpty()
                                  ? entry.tab_name
                                  : entry.tab_name + QString::fromUtf8(" \xE2\x80\xBA ") + entry.group_title;
        auto* item = new QListWidgetItem(entry.label + QString::fromUtf8("  \xE2\x80\x94  ") + where);
        item->setData(Qt::UserRole, i);
        search_results->addItem(item);
    }

    const int matches = search_results->count();
    if (matches == 0) {
        search_results->hide();
        search_empty_->show();
        search_status->setText(app::tr("No matches"));
    } else {
        search_empty_->hide();
        search_results->show();
        // Polish item geometry before sizing so the last row is never clipped with scrollbars off.
        search_results->doItemsLayout();
        const int row_h = std::max(search_results->sizeHintForRow(0), search_results->fontMetrics().height() + 8);
        const QMargins margins = search_results->contentsMargins();
        search_results->setFixedHeight(matches * row_h + 2 * search_results->frameWidth() + margins.top() +
                                       margins.bottom() + 6);
        search_results->setCurrentRow(0);
        search_status->setText(app::ntr("{count} match", "{count} matches", matches));
    }
    search_status->show();
}

void SettingsPanel::activate_search_result(int index) {
    if (index < 0 || index >= static_cast<int>(search_index_.size())) {
        return;
    }
    const SearchEntry entry = search_index_[static_cast<std::size_t>(index)];
    clear_search();
    sections->setCurrentIndex(entry.tab_index);
    if (entry.service_row >= 0 && notify_services != nullptr && entry.service_row < notify_services->count()) {
        notify_services->setCurrentRow(entry.service_row);
    }
    QTimer::singleShot(0, this, [entry] {
        if (entry.table != nullptr && entry.table_row >= 0 && entry.table_row < entry.table->rowCount()) {
            entry.table->selectRow(entry.table_row);
            if (QTableWidgetItem* cell = entry.table->item(entry.table_row, 0); cell != nullptr) {
                entry.table->scrollToItem(cell, QAbstractItemView::PositionAtCenter);
            }
            scroll_ancestors_to(entry.table);
            entry.table->setFocus(Qt::OtherFocusReason);
            return;
        }
        if (entry.target != nullptr) {
            scroll_ancestors_to(entry.target);
            if (entry.target->isEnabled() && entry.target->focusPolicy() != Qt::NoFocus) {
                entry.target->setFocus(Qt::OtherFocusReason);
            }
        }
    });
}

void SettingsPanel::clear_search() {
    if (search_edit != nullptr && !search_edit->text().isEmpty()) {
        search_edit->clear();
    }
}

bool SettingsPanel::eventFilter(QObject* watched, QEvent* event) {
    if (event->type() == QEvent::KeyPress) {
        const auto* key = static_cast<QKeyEvent*>(event);
        if (watched == search_edit) {
            if (key->key() == Qt::Key_Escape && !search_edit->text().isEmpty()) {
                clear_search();
                return true;
            }
            if ((key->key() == Qt::Key_Return || key->key() == Qt::Key_Enter) && search_results->isVisible() &&
                search_results->count() > 0) {
                const int row = std::max(0, search_results->currentRow());
                activate_search_result(search_results->item(row)->data(Qt::UserRole).toInt());
                return true;
            }
            if (key->key() == Qt::Key_Down && search_results->isVisible() && search_results->count() > 0) {
                search_results->setFocus(Qt::OtherFocusReason);
                return true;
            }
        } else if (watched == search_results && key->key() == Qt::Key_Escape) {
            clear_search();
            search_edit->setFocus(Qt::OtherFocusReason);
            return true;
        }
    }
    return QWidget::eventFilter(watched, event);
}

QGroupBox* SettingsPanel::build_saved_results_box() {
    // Cache folder location, summary count, index rebuild, scoped deletion, and reuse toggle.
    auto* saved_box = new QGroupBox(app::tr("Saved results"));
    auto* saved_form = new QFormLayout(saved_box);
    cache_edit = new QLineEdit(text_of(settings_.cache_dir));
    cache_edit->setObjectName("savedResultsFolder");
    const FolderRow cache = folder_row(cache_edit, app::tr("blank = shared user-profile folder"),
                                       app::tr("Where should saved results be kept?"));
    auto* open_cache = new QPushButton(app::tr("Open"));
    connect(open_cache, &QPushButton::clicked, this, [this] { open_folder(cache_folder()); });
    cache.row->addWidget(open_cache);
    saved_form->addRow(app::tr("Folder:"), cache.row);
    run_locked_.insert(run_locked_.end(), {cache_edit, cache.browse});

    cache_summary = new QLabel;
    cache_summary->setObjectName("savedResultsSummary");
    cache_summary->setWordWrap(true);
    saved_form->addRow("", cache_summary);

    // Rebuild the saved-results index from disk (needed only after external edits inside folders).
    rebuild_index_button = new QPushButton(app::tr("Rebuild index"));
    rebuild_index_button->setObjectName("rebuildSavedIndex");
    connect(rebuild_index_button, &QPushButton::clicked, this, [this] { rebuild_index(); });
    rebuild_index_note = new QLabel;
    rebuild_index_note->setObjectName("rebuildSavedIndexNote");
    auto* rebuild_row = new QHBoxLayout;
    rebuild_row->addWidget(rebuild_index_button);
    rebuild_row->addWidget(rebuild_index_note, 1);
    saved_form->addRow("", rebuild_row);
    // Use WrappingLabel so wrapped height matches actual width without QLabel's 80-col vertical padding.
    auto* rebuild_hint = new WrappingLabel;
    rebuild_hint->setObjectName("rebuildSavedIndexHint");
    rebuild_hint->set_text(
        app::tr("Only needed if saved result folders were modified outside VideoMetricsLab. Re-scans all folders "
                "to rebuild the index without deleting or recalculating any scores."));
    theme::style(rebuild_hint, "color: {muted};");
    rebuild_index_button->setAccessibleDescription(rebuild_hint->full_text());
    saved_form->addRow("", rebuild_hint);

    // Scoped deletion controls (all, older than N days, or date range) with live count preview.
    delete_scope = new QComboBox;
    delete_scope->setObjectName("deleteSavedScope");
    delete_scope->addItem(app::tr("Every saved result"), QVariant::fromValue(DeleteScope::all));
    delete_scope->addItem(app::tr("Those saved more than"), QVariant::fromValue(DeleteScope::older));
    delete_scope->addItem(app::tr("Those saved from"), QVariant::fromValue(DeleteScope::between));
    delete_scope->setCurrentIndex(1);
    delete_days = new QSpinBox;
    delete_days->setObjectName("deleteSavedDays");
    delete_days->setRange(1, 3650);
    delete_days->setValue(90);
    delete_days_label_ = new QLabel;
    delete_days_label_->setObjectName("deleteSavedDaysLabel");
    const auto format_days = [this] { delete_days_label_->setText(ntr("day ago", "days ago", delete_days->value())); };
    format_days();
    delete_from = new QDateEdit(QDate::currentDate().addDays(-90));
    delete_to = new QDateEdit(QDate::currentDate());
    delete_to_label_ = new QLabel(app::tr("to"));
    delete_to_label_->setObjectName("deleteSavedToLabel");
    for (QDateEdit* date : {delete_from, delete_to}) {
        date->setCalendarPopup(true);
        date->setDisplayFormat(QLocale().dateFormat(QLocale::ShortFormat));
        connect(date, &QDateEdit::dateChanged, this, [this] {
            dates_chosen_ = true;
            show_delete_preview();
        });
    }
    delete_from->setObjectName("deleteSavedFrom");
    delete_to->setObjectName("deleteSavedTo");
    delete_button = new QPushButton(app::tr("Delete..."));
    delete_button->setObjectName("deleteSavedResults");
    theme::set_role(delete_button, "danger");  // Destructive action
    connect(delete_button, &QPushButton::clicked, this, [this] { delete_saved_results(); });
    connect(delete_scope, &QComboBox::currentIndexChanged, this, [this] {
        show_delete_scope();
        show_delete_preview();
    });
    connect(delete_days, &QSpinBox::valueChanged, this, [this, format_days] {
        format_days();
        show_delete_preview();
    });
    auto* delete_row = new QHBoxLayout;
    delete_row->addWidget(delete_scope);
    delete_row->addWidget(delete_days);
    delete_row->addWidget(delete_days_label_);
    delete_row->addWidget(delete_from);
    delete_row->addWidget(delete_to_label_);
    delete_row->addWidget(delete_to);
    delete_row->addStretch(1);
    delete_row->addWidget(delete_button);
    saved_form->addRow(app::tr("Delete:"), delete_row);
    delete_preview = new QLabel;
    delete_preview->setObjectName("deleteSavedPreview");
    delete_preview->setWordWrap(true);  // Allow wrapping for longer translated status lines
    theme::style(delete_preview, "color: {muted};");
    saved_form->addRow("", delete_preview);
    show_delete_scope();
    run_locked_.insert(run_locked_.end(), {delete_scope, delete_days, delete_from, delete_to, delete_button});

    use_cache = checkbox(
        &Settings::use_cache, app::tr("Reuse a saved result when a video is added again"),
        app::tr("Automatically loads previously saved scores when you add the same reference and test video again, "
                "skipping recalculation."));
    saved_form->addRow("", use_cache);
    // Pointer to the remux-recognition checkbox now grouped under Storage > Extra video scans.
    saved_form->addRow(
        "", muted_note(app::tr("Recognizing remuxed test videos: Settings > Storage > Extra video scans.")));
    return saved_box;
}

QWidget* SettingsPanel::build_export_choices() {
    // Item checkboxes, JSON/CSV format checkboxes, and ZIP vs loose-files selector
    // shared by context-menu exports and after-run auto-exports.
    auto* exports = new QWidget;
    auto* row = new QHBoxLayout(exports);
    row->setContentsMargins(0, 0, 0, 0);
    const std::map<std::string, QString> described{
        {"results",
         app::tr("Summary scores and statistics in the checked formats: <video> - results.json for one video, or a "
                 "combined file for multiple videos.")},
        {"frames",
         app::tr("Per-frame scores for every metric in the checked formats (<video> - frames.json). Can be large for "
                 "long videos.")},
        {"score_summary",
         app::tr("Per-metric summary statistics and run metadata (one row per metric, using the columns chosen in "
                 "Settings > Saved Results) in the checked formats (<video> - score details.json).")},
        {"graphs",
         app::tr("PNG images of every metric graph and bitrate graph (<video> - <metric>.png), plus combined graphs "
                 "when exporting multiple videos. Saved once bitrate analysis finishes.")},
        {"worst_frames",
         app::tr("Worst frames for each metric (using the dip count selected in Worst Frames: 10, 25, or 50) with "
                 "all metric scores at those frames (<video> - worst frames.json).")},
        {"weak_segments",
         app::tr("Weak segments using the profile selected in the Export panel (or the active profile from Settings "
                 "> Weak segments for automatic exports) in the checked formats. If the profile has no rules for the "
                 "scored metrics, the Worst Frames default condition is used.")},
    };
    for (const std::string& key : export_item_keys()) {
        const QString name = export_item_title(key);
        const QString& tip = described.at(key);
        auto* box = new QCheckBox(name);
        box->setToolTip(Qt::convertFromPlainText(tip, Qt::WhiteSpaceNormal));
        export_item_boxes[key] = box;
        row->addWidget(box);
    }
    bind(export_item_boxes, export_item_keys(), &Settings::export_items);
    row->addSpacing(12);
    row->addWidget(new QLabel(app::tr("In:")));
    const std::map<std::string, std::pair<QString, QString>> formats{
        {"json",
         {QStringLiteral("JSON"),
          app::tr("Exports results, per-frame scores, worst frames, and weak segments as JSON files. If neither JSON "
                  "nor CSV is checked, only PNG graphs are exported.")}},
        {"csv",
         {QStringLiteral("CSV"),
          app::tr("Exports results, per-frame scores, worst frames, and weak segments as CSV files for spreadsheets. "
                  "If neither JSON nor CSV is checked, only PNG graphs are exported.")}},
    };
    for (const std::string& key : export_format_keys()) {
        const auto& [name, tip] = formats.at(key);
        auto* box = new QCheckBox(name);
        box->setToolTip(Qt::convertFromPlainText(tip, Qt::WhiteSpaceNormal));
        export_format_boxes[key] = box;
        row->addWidget(box);
    }
    bind(export_format_boxes, export_format_keys(), &Settings::export_formats);
    row->addSpacing(12);
    export_form = combo(&Settings::export_zip, {{app::tr("ZIP archive"), true}, {app::tr("Individual files"), false}});
    export_form->setToolTip(Qt::convertFromPlainText(
        app::tr("ZIP archive: packages each video into <video> - VideoMetricsLab.zip, or all videos into one archive "
                "named after the reference. Individual files: writes each file directly to the export folder (with "
                "one subfolder per video when exporting multiple videos)."),
        Qt::WhiteSpaceNormal));
    export_form->setSizeAdjustPolicy(QComboBox::AdjustToContents);
    export_form->setSizePolicy(QSizePolicy::Fixed, QSizePolicy::Fixed);
    row->addWidget(new QLabel(app::tr("As:")));
    row->addWidget(export_form);
    row->addStretch(1);
    return exports;
}

void SettingsPanel::show_export_choices() {
    // Populate controls without firing edit signals.
    const QSignalBlocker edit_held(export_edit);
    export_edit->setText(export_folder_in_use(settings_.export_dir));  // Resolved active export folder
    show_value(export_item_boxes, settings_.export_items);
    show_value(export_format_boxes, settings_.export_formats);
    show_value(export_form, settings_.export_zip);
}

QWidget* SettingsPanel::build_quick_save_choices() {
    // Format checkboxes (JSON / CSV) for one-click Quick Save buttons (graphs always save as PNG).
    auto* quick = new QWidget;
    auto* row = new QHBoxLayout(quick);
    row->setContentsMargins(0, 0, 0, 0);
    for (const std::string& key : export_format_keys()) {
        auto* box = new QCheckBox(QString::fromStdString(key).toUpper());
        box->setToolTip(Qt::convertFromPlainText(
            app::tr("Formats written by one-click Save buttons on tables and lists. If neither is checked, only "
                    "PNG graphs can be quick-saved."),
            Qt::WhiteSpaceNormal));
        quick_format_boxes[key] = box;
        row->addWidget(box);
    }
    bind(quick_format_boxes, export_format_keys(), &Settings::quick_save_formats);
    row->addSpacing(12);
    row->addWidget(muted_note(app::tr("Graphs always save as PNG. Save buttons on tables, lists, and graphs write "
                                      "directly to the export folder with one click.")),
                   1);
    return quick;
}

QWidget* SettingsPanel::build_after_run_export() {
    // Toggle and destination selector for automatic post-run per-video exports.
    auto* after_run = new QWidget;
    auto* row = new QHBoxLayout(after_run);
    row->setContentsMargins(0, 0, 0, 0);
    after_run_box = checkbox(
        &Settings::after_run_export, app::tr("Export for each video"),
        Qt::convertFromPlainText(
            app::tr("Automatically exports the items checked under Exports include when each video finishes."),
            Qt::WhiteSpaceNormal));
    after_run_place = combo(&Settings::after_run_place,
                            {{app::tr("Next to each test video"), QStringLiteral("beside")},
                             {app::tr("In the export folder"), QStringLiteral("folder")}});
    after_run_place->setEnabled(settings_.after_run_export);
    after_run_place->setToolTip(Qt::convertFromPlainText(
        app::tr("Uses the export folder (or saves next to the video if no export folder is set). Existing files are "
                "never overwritten; duplicate names get numbered."),
        Qt::WhiteSpaceNormal));
    after_run_place->setSizeAdjustPolicy(QComboBox::AdjustToContents);
    after_run_place->setSizePolicy(QSizePolicy::Fixed, QSizePolicy::Fixed);
    connect(after_run_box, &QCheckBox::toggled, after_run_place, &QWidget::setEnabled);
    row->addWidget(after_run_box);
    row->addSpacing(12);
    row->addWidget(new QLabel(app::tr("Save to:")));
    row->addWidget(after_run_place);
    row->addStretch(1);
    return after_run;
}

QGroupBox* SettingsPanel::build_weak_segments_box() {
    auto* box = new QGroupBox(app::tr("Weak segments"));
    auto* layout = new QVBoxLayout(box);
    layout->addWidget(
        muted_note(app::tr("Define score thresholds that flag weak segments, saved as named profiles for different "
                           "types of video. The selected profile is used by Worst Frames > Weak segments, weak "
                           "segment reports, automatic exports, and the CLI's --segments saved option.")));
    auto* profile_row = new QHBoxLayout;
    profile_row->addWidget(new QLabel(app::tr("Profile:")));
    weak_profile = new QComboBox;
    weak_profile->setSizeAdjustPolicy(QComboBox::AdjustToContents);
    // Inline name editor for New and Rename operations (in_place_name.h).
    weak_profile_name = new InPlaceName(weak_profile);
    profile_row->addWidget(weak_profile_name);
    auto* new_profile = new QPushButton(app::tr("New"));
    new_profile->setToolTip(app::tr("Creates a new profile starting from the current rules."));
    connect(new_profile, &QPushButton::clicked, this, [this] { new_weak_profile(); });
    profile_row->addWidget(new_profile);
    auto* from_preset = new QPushButton(app::tr("From preset"));
    from_preset->setToolTip(app::tr("Replaces the current profile's rules with a built-in preset for a specific "
                                    "video type. Click New first if you want to keep your current rules."));
    auto* presets_menu = new QMenu(from_preset);
    presets_menu->setToolTipsVisible(true);
    for (const SegmentPreset& preset : segment_presets()) {
        QAction* action = presets_menu->addAction(app::tr(preset.name));
        action->setToolTip(app::tr(preset.about));
        connect(action, &QAction::triggered, this,
                [this, key = preset.key] { load_weak_preset(key); });
    }
    from_preset->setMenu(presets_menu);
    profile_row->addWidget(from_preset);
    weak_profile_rename = new QPushButton(app::tr("Rename"));
    connect(weak_profile_rename, &QPushButton::clicked, this, [this] { rename_weak_profile(); });
    profile_row->addWidget(weak_profile_rename);
    weak_profile_delete = new QPushButton(app::tr("Delete"));
    weak_profile_delete->setToolTip(app::tr("Click twice to delete this profile. The Default profile will be used instead."));
    connect(weak_profile_delete, &QPushButton::clicked, this, [this] { on_weak_profile_delete_clicked(); });
    profile_row->addWidget(weak_profile_delete);
    profile_row->addWidget(build_profile_transfer_button());
    // Two-click Delete guard sharing the inline validation line under the profile row.
    weak_profile_guard_ = new ClickTwice(this);
    weak_profile_delete_line = weak_profile_name->problem_line();
    weak_profile_guard_->show_line_in(weak_profile_delete_line);
    for (QPushButton* other : {new_profile, from_preset, weak_profile_rename}) {
        connect(other, &QPushButton::pressed, weak_profile_guard_, &ClickTwice::disarm);
    }
    profile_row->addStretch(1);
    layout->addLayout(profile_row);
    // Validation errors and armed-Delete prompt appear below the row so long text never clips.
    layout->addWidget(weak_profile_name->problem_line());
    const auto shown_keys = [] {
        std::vector<std::string> keys;
        for (const MetricDefinition* definition : shown_metrics()) {
            keys.emplace_back(definition->key);
        }
        return keys;
    };
    weak_segments = new SegmentRulesEditor(shown_keys(), false);
    connect(&metric_order_signal(), &MetricOrderSignal::changed, weak_segments,
            [this, shown_keys] { weak_segments->set_keys(shown_keys()); });
    fill_weak_profiles();
    connect(weak_profile, &QComboBox::currentIndexChanged, this, [this] {
        if (filling_profiles_) {
            return;
        }
        // Switch active profile and refresh the rules editor.
        settings_.weak_segment_profile = selected_weak_profile();
        fill_weak_profiles();
        on_edited();
    });
    connect(weak_segments, &SegmentRulesEditor::changed, this, [this] {
        on_edited([this] {
            store_segment_profile(settings_, selected_weak_profile(), weak_segments->rules());
        });
    });
    layout->addWidget(weak_segments);

    // Cross-reference to Storage > Exports include for weak-segment export control.
    auto* after_run_note = new QLabel(app::tr("Exported when checked in Settings > Storage > Exports include."));
    theme::style(after_run_note, "color: {muted};");
    weak_segments->add_option_row(app::tr("Exports:"), after_run_note);
    return box;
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

void SettingsPanel::fill_weak_profiles() {
    const QScopedValueRollback filling(filling_profiles_, true);
    const auto [profiles, active] = selected_segment_profiles(settings_);
    const auto& in_use = profiles[active];
    weak_profile->clear();
    for (const auto& profile : profiles) {
        weak_profile->addItem(profile.name.empty() ? app::tr("Default") : text_of(profile.name),
                              text_of(profile.name));
    }
    weak_profile->setCurrentIndex(static_cast<int>(active));
    weak_profile_rename->setEnabled(!in_use.name.empty());  // Default profile cannot be renamed
    weak_profile_delete->setEnabled(!in_use.name.empty());  // Default profile cannot be deleted
    weak_profile_guard_->disarm();  // Disarm Delete after switching profiles
    weak_segments->set_remembered(in_use.rules.conditions);
    weak_segments->set_rules(in_use.rules);
}

std::string SettingsPanel::selected_weak_profile() const {
    return weak_profile->currentData().toString().toStdString();
}

void SettingsPanel::new_weak_profile() {
    // Prompt inline for a new profile name and clone the current rules into it.
    weak_profile_name->ask(
        QString(),
        [this](const QString& name) { return profile_name_problem(segment_profiles(settings_), name); },
        [this](const QString& name) {
            const std::string text = name.toStdString();
            store_segment_profile(settings_, text, weak_segments->rules());
            settings_.weak_segment_profile = text;
            fill_weak_profiles();
            on_edited();
        });
}

void SettingsPanel::load_weak_preset(std::string_view key) {
    const SegmentPreset* preset = segment_preset(key);
    if (preset == nullptr) {
        return;
    }
    // Overwrite the active profile's rules in place (including Default) without creating a new profile.
    store_segment_profile(settings_, selected_weak_profile(), preset->rules);
    fill_weak_profiles();
    on_edited();
}

void SettingsPanel::rename_weak_profile() {
    const std::string current = selected_weak_profile();
    if (current.empty()) {
        return;
    }
    const auto others = [this, current] {
        std::vector<SegmentProfile> profiles = segment_profiles(settings_);
        std::erase_if(profiles, [&current](const SegmentProfile& profile) { return profile.name == current; });
        return profiles;
    };
    weak_profile_name->ask(
        text_of(current), [others](const QString& name) { return profile_name_problem(others(), name); },
        [this, current](const QString& name) {
            rename_segment_profile(settings_, current, name.toStdString());
            fill_weak_profiles();
            on_edited();
        });
}

void SettingsPanel::on_weak_profile_delete_clicked() {
    const std::string current = selected_weak_profile();
    if (current.empty() ||
        !weak_profile_guard_->click(weak_profile_delete,
                                    app::tr("Click Delete again to delete the profile {name}. Default is used in "
                                            "its place.",
                                            {{"name", text_of(current)}}))) {
        return;
    }
    delete_segment_profile(settings_, current);
    fill_weak_profiles();
    on_edited();
}

QGroupBox* SettingsPanel::build_defaults_box() {
    auto* defaults_box = new QGroupBox(app::tr("Defaults for newly added videos"));
    auto* defaults_layout = new QVBoxLayout(defaults_box);
    auto* hint = new QLabel(app::tr("These are starting defaults — individual video settings are edited in the "
                                    "Videos tab."));
    theme::style(hint, "color: {muted};");
    defaults_layout->addWidget(hint);
    default_gpu = checkbox(
        &Settings::default_gpu_decode, app::tr("Use GPU decoding"),
        app::tr("Enables hardware video decoding by default for newly added videos. Unsupported formats fall back to "
                "CPU decoding automatically."));
    defaults_layout->addWidget(default_gpu);

    // Two-column MetricList (General-purpose and Specialized) for default checked metrics.
    auto* metrics_row = new QHBoxLayout;
    auto* metrics_label = new QLabel(app::tr("Default metrics:"));
    metrics_row->addWidget(metrics_label, 0, Qt::AlignTop);
    default_metrics = new MetricList(MetricList::Place::settings);
    std::set<std::string> ticked;
    for (const MetricSection section : {MetricSection::general_purpose, MetricSection::specialized}) {
        for (const std::string_view key : metrics_in(section)) {
            if (*settings_.default_compute(key)) {
                ticked.emplace(key);
            }
        }
    }
    default_metrics->set_ticked(ticked);
    connect(default_metrics, &MetricList::ticks_changed, this, [this] {
        on_edited([this, ticked = default_metrics->ticked()] {
            for (const MetricSection section : {MetricSection::general_purpose, MetricSection::specialized}) {
                for (const std::string_view key : metrics_in(section)) {
                    *settings_.default_compute(key) = ticked.contains(std::string(key));
                }
            }
        });
    });
    metrics_row->addWidget(default_metrics, 1);
    defaults_layout->addLayout(metrics_row);

    cvvdp_default = new QComboBox;
    cvvdp_default->setSizeAdjustPolicy(QComboBox::AdjustToContents);
    cvvdp_default->setToolTip(app::tr("Default display model used by CVVDP for newly added videos. Automatic picks "
                                      "an SDR or HDR display to match the reference video. Saving a custom preset in "
                                      "the Options panel also makes it the default."));
    fill_cvvdp_default_combo();
    bind(cvvdp_default, &Settings::cvvdp_default_preset);
    defaults_layout->addLayout(control_row(app::tr("CVVDP display:"), {cvvdp_default}));

    // Item data stores Settings::film_grain_default values.
    film_grain_default = new QComboBox;
    film_grain_default->setSizeAdjustPolicy(QComboBox::AdjustToContents);
    film_grain_default->addItem(app::tr("Ask at Calculate metrics"), QString());
    for (const Choice<bool>& grain : film_grain_choices) {
        film_grain_default->addItem(app::tr(grain.label), qt_text(grain.word));
    }
    film_grain_default->setToolTip(app::tr(
        "Controls whether videos with film grain synthesis are scored with grain applied, without grain, or by "
        "prompting before calculation. Each video keeps its assigned choice, which you can override in the Options "
        "panel."));
    bind(film_grain_default, &Settings::film_grain_default);
    defaults_layout->addLayout(control_row(app::tr("Film grain:"), {film_grain_default}));
    return defaults_box;
}

QGroupBox* SettingsPanel::build_gpu_box() {
    auto* gpu_box = new QGroupBox(app::tr("GPU metrics"));
    auto* gpu_layout = new QVBoxLayout(gpu_box);
    // Multi-GPU selector (shown only when >1 adapter is present or a saved choice exists).
    const std::vector<platform::GpuAdapter> adapters = platform::gpu_adapters();
    if (adapters.size() > 1 || !settings_.gpu.empty()) {
        gpu_choice = new QComboBox;
        gpu_choice->setSizeAdjustPolicy(QComboBox::AdjustToContents);
        gpu_choice->addItem(app::tr("Automatic (a discrete GPU first)"), QString());
        const auto names = adapter_names(adapters);
        for (const std::string& text : gpu_choice_texts(names)) {
            gpu_choice->addItem(QString::fromStdString(text), QString::fromStdString(text));
        }
        // Match saved GPU string (which may be a substring or legacy name) to an adapter entry.
        if (const auto found = settings_.gpu.empty() ? std::nullopt : chosen_among(names, settings_.gpu)) {
            gpu_choice->setCurrentIndex(static_cast<int>(*found) + 1);
        } else {
            show_value(gpu_choice, settings_.gpu);
        }
        gpu_choice->setToolTip(app::tr(
            "Selects which GPU runs GPU metrics on multi-GPU systems and which hardware decoder is tried first when "
            "GPU decoding is automatic. Metrics unsupported by this GPU fall back to the CPU instead of another GPU. "
            "Automatic prefers a discrete GPU.\n\n"
            "Takes effect on next launch; use --gpu on the command line for a single run."));
        connect(gpu_choice, &QComboBox::currentIndexChanged, this, [this] {
            on_edited([this] { settings_.gpu = gpu_choice->currentData().toString().toStdString(); });
        });
        gpu_layout->addLayout(control_row(app::tr("GPU:"), {gpu_choice}));
    }
    more_gpu_at_once = checkbox(
        &Settings::more_gpu_metrics_at_once, app::tr("Calculate more GPU metrics at the same time"),
        app::tr(
            "Allows twice as many GPU metrics to run simultaneously. Only faster on high-end GPUs with plenty of VRAM; "
            "on most GPUs, concurrent metrics compete and slow each other down. Any metric that runs out of VRAM "
            "automatically retries alone. Integrated GPUs always run one metric at a time.\n\n"
            "Scores are identical either way. Takes effect on the next run."));
    gpu_layout->addWidget(more_gpu_at_once);
    gpu_layout->addWidget(
        muted_note(app::tr("When unchecked, GPU concurrency stays within typical GPU memory and compute limits.")));
    if (vvdec_vulkan_bundled()) {
        gpu_layout->addLayout(build_vvc_decoder_row());
    }
    return gpu_box;
}

QHBoxLayout* SettingsPanel::build_vvc_decoder_row() {
    // Item data stores Settings::vvc_decode_on_gpu ("CPU" stays untranslated).
    vvc_decoder = combo(&Settings::vvc_decode_on_gpu,
                        {{app::tr("GPU (experimental)"), true}, {QStringLiteral("CPU"), false}});
    vvc_decoder->setSizeAdjustPolicy(QComboBox::AdjustToContents);
    vvc_decoder->setToolTip(app::tr(
        "Choose how VVC videos are decoded during scoring. GPU (experimental) offloads decoding to the GPU, saving "
        "CPU usage (though it can be slower than a fast CPU). CPU uses VVdeC.\n\n"
        "CPU decoding is still used when scaling, applying AFGS1 film grain, using CUDA VMAF, detecting black bars, "
        "playing in Video Compare, or if the GPU decoder cannot start. Scores are identical. Takes effect on the "
        "next run."));
    return control_row(app::tr("VVC decoder:"), {vvc_decoder});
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

void SettingsPanel::fill_cvvdp_default_combo() {
    const QSignalBlocker blocker(cvvdp_default);
    cvvdp_default->clear();
    cvvdp_default->addItem(automatic_cvvdp_label(), QString(""));  // Empty string denotes Automatic
    for (const CvvdpPreset& preset : cvvdp_presets(settings_.cvvdp_presets_json)) {
        cvvdp_default->addItem(preset_label(preset), text_of(preset.name));
    }
    show_value(cvvdp_default, settings_.cvvdp_default_preset);
}

void SettingsPanel::show_ffmpeg_folder(const QString& directory) { ffmpeg_edit->setText(directory); }

SettingsPanel::DeleteScope SettingsPanel::deletion_scope() const {
    return delete_scope->currentData().value<DeleteScope>();
}

SavedPeriod SettingsPanel::deletion_period() const {
    switch (deletion_scope()) {
        case DeleteScope::older:
            return SavedPeriod::older_than(delete_days->value(), std::chrono::system_clock::now());
        case DeleteScope::between:
            return SavedPeriod::between(delete_from->date(), delete_to->date());
        case DeleteScope::all:
            break;
    }
    return {};
}

void SettingsPanel::show_delete_scope() {
    const DeleteScope scope = deletion_scope();
    for (QWidget* widget : {static_cast<QWidget*>(delete_days), static_cast<QWidget*>(delete_days_label_)}) {
        widget->setVisible(scope == DeleteScope::older);
    }
    for (QWidget* widget : {static_cast<QWidget*>(delete_from), static_cast<QWidget*>(delete_to_label_),
                            static_cast<QWidget*>(delete_to)}) {
        widget->setVisible(scope == DeleteScope::between);
    }
}

void SettingsPanel::pulse_delete_preview() {
    // Briefly highlight deletion feedback in bold WindowText, then smoothly fade color
    // and font weight back to muted regular over 2 seconds (after a 2-second hold).
    // Read WindowText from the panel palette since delete_preview's stylesheet overrides its own.
    const QColor from = palette().color(QPalette::WindowText);
    const QColor to = theme::color("muted");
    const auto at = [this, from, to](double t) {
        const auto mix = [t](int a, int b) { return static_cast<int>(std::lround(a + (b - a) * t)); };
        const QColor colour(mix(from.red(), to.red()), mix(from.green(), to.green()), mix(from.blue(), to.blue()));
        delete_preview->setStyleSheet(
            QStringLiteral("color: %1; font-weight: %2;").arg(colour.name()).arg(mix(700, 400)));
    };
    if (delete_pulse_ == nullptr) {
        delete_pulse_ = new QVariantAnimation(this);
        delete_pulse_->setDuration(2000);
        delete_pulse_->setStartValue(0.0);
        delete_pulse_->setEndValue(1.0);
        delete_pulse_->setEasingCurve(QEasingCurve::InOutQuad);
        connect(delete_pulse_, &QVariantAnimation::finished, this,
                [this] { theme::style(delete_preview, "color: {muted};"); });
    }
    delete_pulse_->stop();
    disconnect(delete_pulse_, &QVariantAnimation::valueChanged, this, nullptr);
    connect(delete_pulse_, &QVariantAnimation::valueChanged, this,
            [at](const QVariant& value) { at(value.toDouble()); });
    at(0.0);
    QTimer::singleShot(2000, delete_pulse_, [this] { delete_pulse_->start(); });
}

void SettingsPanel::show_delete_preview() {
    if (!deleted_note_.isEmpty()) {  // Show post-deletion result once before resuming normal preview
        delete_preview->setText(deleted_note_);
        deleted_note_.clear();
        return;
    }
    if (!counted_ || counted_folder_ != cache_folder()) {
        delete_preview->setText(app::tr("Counting the saved results..."));
        return;
    }
    int count = static_cast<int>(counted_->saved.size());
    std::uintmax_t bytes = counted_->bytes;  // Includes bitrate readings only when deleting everything
    if (deletion_scope() != DeleteScope::all) {
        const SavedPeriod period = deletion_period();
        count = 0;
        bytes = 0;
        for (const auto& saved : counted_->saved) {
            if (period.holds(saved.saved)) {
                ++count;
                bytes += saved.bytes;
            }
        }
    }
    delete_preview->setText(count == 0 ? app::tr("No saved results in that range.")
                                       : ntr("Would delete {count} saved result, {size}.",
                                             "Would delete {count} saved results, {size}.", count,
                                             {{"size", saved_size_text(bytes)}}));
}

void SettingsPanel::delete_saved_results() {
    if (cleared_) {
        delete_preview->setText(app::tr("Saved results are already being deleted."));
        pulse_delete_preview();
        return;
    }
    // List comparisons off-thread (including unreadable saves and reference checks) so
    // the confirmation dialog can report how many cannot be rescored.
    deletion_folder_ = cache_folder();
    delete_button->setEnabled(false);
    delete_preview->setText(app::tr("Counting the saved results..."));
    deletion_listing_->setFuture(QtConcurrent::run([folder = deletion_folder_, cancel = deletion_cancel_] {
        return list_saved_comparisons(
            folder, [&cancel] { return cancel.cancelled(); }, ReferenceCheck::now, UnreadableSaves::listed);
    }));
}

void SettingsPanel::wait_for_deletion_count() {
    deletion_listing_->waitForFinished();
    QCoreApplication::sendPostedEvents(deletion_listing_);
}

void SettingsPanel::wait_for_count() {
    counting_->waitForFinished();
    QCoreApplication::sendPostedEvents(counting_);
}

void SettingsPanel::ask_and_delete(std::vector<SavedComparison> chosen) {
    delete_button->setEnabled(!run_active_);
    show_delete_preview();
    const std::filesystem::path directory = deletion_folder_;
    const bool everything = deletion_scope() == DeleteScope::all;
    if (!everything) {
        std::erase_if(chosen, [period = deletion_period()](const SavedComparison& saved) {
            return !period.holds(saved.saved);
        });
    }
    const bool include_bitrates = everything && counted_ && counted_folder_ == directory;
    if (chosen.empty() && !(include_bitrates && counted_->bytes > 0)) {
        delete_preview->setText(app::tr("No saved results in that range: nothing deleted."));
        pulse_delete_preview();
        return;
    }
    SavedDeletion deletion = saved_deletion(chosen, directory);
    deletion.everything = everything;
    if (include_bitrates) {
        deletion.bytes = counted_->bytes;
    }
    // Abort if cancelled or if a run/deletion started while the confirmation dialog was open.
    if (dialogs_.message(saved_deletion_message(deletion)).button != 0 || run_active_ || cleared_) {
        return;
    }
    // Queue deletion on FileWrites so any pending score writes finish first, and capture
    // `directory` by value so a later folder change never deletes the wrong directory.
    cleared_ = std::make_shared<std::optional<ClearedResults>>();
    if (everything) {
        file_writes_.submit(app::tr("delete saved results"), [directory, cleared = cleared_] {
            // Also remove cached black-bar crop detections when clearing the whole cache.
            forget_crop_answers();
            std::error_code error;
            const std::filesystem::path black_bars = directory / black_bars_file;
            std::filesystem::remove(black_bars, error);
            if (error) {
                app_log::write(app_log::Level::warning, "vml.crop_detect",
                               "Could not delete " + platform::path_text(black_bars) + ": " + error.message());
            }
            *cleared = vml::clear_saved_results(directory);
        });
    } else {
        // Delete only the exact comparisons shown in the confirmation prompt.
        file_writes_.submit(app::tr("delete saved results"),
                            [directory, chosen = std::move(chosen), cleared = cleared_] {
                                *cleared = vml::delete_and_count(directory, chosen);
                            });
    }
    delete_preview->setText(app::tr("Deleting saved results..."));
}

// --------------------------------------------------------------- inside the tab

std::filesystem::path SettingsPanel::cache_folder() const { return cache_folder_of(settings_); }

void SettingsPanel::rebuild_index() {
    // Ignore re-clicks while running rather than disabling the button (avoids shifting keyboard focus).
    if (rebuilding_->isRunning()) {
        return;
    }
    rebuild_index_note->setText(app::tr("Reading the saved results' folders..."));
    rebuilding_->setFuture(QtConcurrent::run([folder = cache_folder(), cancel = rebuilding_cancel_] {
        return vml::saved_index::rebuild(folder, [&cancel] { return cancel.cancelled(); });
    }));
}

void SettingsPanel::show_index_rebuilt() {
    const std::optional<int> read = rebuilding_->result();
    rebuild_index_note->setText(
        read ? ntr("Read {count} saved result into the index.", "Read {count} saved results into the index.",
                   *read)
             : app::tr("The index could not be made in this folder; the saved results are read from their "
                       "folders."));
    refresh_status();  // Recount from the newly rebuilt index
}

void SettingsPanel::show_cache_summary() {
    // Display comparison count, total size, and date span (initializing date pickers until edited).
    counted_ = std::make_unique<const CacheSummary>(counting_->future().takeResult());
    const auto& summary = *counted_;
    if (summary.saved.empty()) {
        cache_summary->setText(
            app::tr("No saved results in {directory}", {{"directory", text_of(counted_folder_)}}));
    } else {
        const QString first = saved_date_text(summary.saved.back().saved);
        const QString last = saved_date_text(summary.saved.front().saved);
        const std::vector<NamedValue> values{{"size", saved_size_text(summary.bytes)},
                                                  {"first", first},
                                                  {"last", last},
                                                  {"directory", text_of(counted_folder_)}};
        cache_summary->setText(first == last
                                   ? ntr("{count} saved result, {size}, saved {first}, in {directory}",
                                         "{count} saved results, {size}, saved {first}, in {directory}",
                                         static_cast<int>(summary.saved.size()), values)
                                   : ntr("{count} saved result, {size}, saved {first} to {last}, in {directory}",
                                         "{count} saved results, {size}, saved {first} to {last}, in {directory}",
                                         static_cast<int>(summary.saved.size()), values));
        if (!dates_chosen_) {  // Default date-range pickers to the full saved span until edited
            const QSignalBlocker from_blocker(delete_from);
            const QSignalBlocker to_blocker(delete_to);
            const auto day = [](std::chrono::system_clock::time_point when) {
                return QDateTime::fromMSecsSinceEpoch(
                           std::chrono::duration_cast<std::chrono::milliseconds>(when.time_since_epoch()).count())
                    .date();
            };
            delete_from->setDate(day(summary.saved.back().saved));
            delete_to->setDate(day(summary.saved.front().saved));
        }
    }
    show_delete_preview();
}

void SettingsPanel::on_file_writes_idle() {
    // Wait until the entire write queue (including our deletion) has drained.
    if (!cleared_ || !file_writes_.idle()) {
        return;
    }
    const std::optional<ClearedResults> cleared = *cleared_;
    cleared_.reset();
    if (cleared) {
        // Show deletion outcome inline under Delete... until the next refresh replaces it.
        QStringList said;
        if (cleared->removed > 0 || cleared->failed.empty()) {
            said << ntr("Deleted {count} saved result.", "Deleted {count} saved results.", cleared->removed);
        }
        if (!cleared->failed.empty()) {
            said << not_deleted_text(static_cast<int>(cleared->failed.size()));
        }
        deleted_note_ = said.join(QStringLiteral(" "));
        delete_preview->setText(deleted_note_);
        pulse_delete_preview();
    }  // On write failure, MainWindow reports it via FileWrites::write_failed
    refresh_status();
    emit saved_results_cleared();
}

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

void SettingsPanel::show_export_colors() {
    // Update swatch icons and hex labels for the effective exported-graph colors.
    const theme::ChartColours colours = theme::export_chart_colours(
        settings_.export_graph_theme, settings_.export_graph_background, settings_.export_graph_text);
    const auto show = [](QPushButton* button, const QString& label, const QString& chosen, const QColor& colour) {
        const int side = theme::scaled(14);
        QPixmap swatch(side, side);
        swatch.fill(colour);
        QPainter painter(&swatch);
        painter.setPen(QColor(128, 128, 128));
        painter.drawRect(0, 0, side - 1, side - 1);
        painter.end();
        button->setIconSize(QSize(side, side));
        button->setIcon(QIcon(swatch));
        button->setText(chosen.isEmpty() ? label : label + QStringLiteral("  ") + chosen.toUpper());
    };
    show(export_background_button, app::tr("Background"), text_of(settings_.export_graph_background),
         colours.background);
    show(export_text_button, app::tr("Text"), text_of(settings_.export_graph_text), colours.text);
}

void SettingsPanel::choose_export_color(QPushButton* button, const QString& title) {
    // Seed color dialog with the effective export color; "Reset color" clears the override.
    const bool background = button == export_background_button;
    const theme::ChartColours colours = theme::export_chart_colours(
        settings_.export_graph_theme, settings_.export_graph_background, settings_.export_graph_text);
    const ColorChoice choice =
        choose_color(this, title, background ? colours.background : colours.text, app::tr("Reset color"));
    if (choice.outcome == ColorChoice::Outcome::cancelled) {
        return;
    }
    on_edited([this, background, &choice] {
        (background ? settings_.export_graph_background : settings_.export_graph_text) =
            choice.outcome == ColorChoice::Outcome::reset ? std::string() : choice.color.name().toStdString();
    });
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

void SettingsPanel::on_copy_log() {
    std::optional<std::pair<std::string, bool>> shared;
    try {
        shared = app_log::log_text_to_share();
    } catch (const std::runtime_error& error) {
        say(app::tr("Could not read the log: {error}", {{"error", QString::fromUtf8(error.what())}}),
            ExportIndicator::Note::failed);
        return;
    }
    if (!shared) {
        say(app::tr("There is no log to copy yet."), ExportIndicator::Note::info);
        return;
    }
    const QString text = QString::fromStdString(shared->first);
    QApplication::clipboard()->setText(text);
    const long long lines = text.count('\n') + 1;
    say(shared->second ? ntr("Copied the log to the clipboard ({count} line, middle trimmed — "
                                         "use Export log for the full file).",
                                         "Copied the log to the clipboard ({count} lines, middle trimmed — "
                                         "use Export log for the full file).",
                                         lines)
                                   : ntr("Copied the log to the clipboard ({count} line).",
                                         "Copied the log to the clipboard ({count} lines).", lines));
}

void SettingsPanel::on_export_log() {
    // Pass a bare filename so Dialogs::save_file defaults to the configured Export folder.
    const QString name =
        "VideoMetricsLab log " + QDateTime::currentDateTime().toString("yyyy-MM-dd HHmm") + ".zip";
    const QString path = dialogs_.save_file(app::tr("Export log"), name, app::tr("Zip archive (*.zip)"));
    if (path.isEmpty()) {
        return;
    }
    std::vector<std::string> names;
    try {
        names = app_log::export_logs(platform::path_from_text(path.toStdString()));
    } catch (const std::exception& error) {
        host_.report_export({{}, could_not_write(path), QString::fromUtf8(error.what())});
        return;
    }
    if (names.empty()) {
        say(app::tr("There is no log to export yet."), ExportIndicator::Note::info);
        return;
    }
    logger.info("Log exported to " + path.toStdString());
    host_.report_export({{path}, {}, {}});  // Report via standard export indicator ("Saved ..." + Open folder)
}

}  // namespace vml::app
