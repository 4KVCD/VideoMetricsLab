#include "frame_compare_panel.h"
#include "frame_compare_parts.h"

#include "app_hide.h"
#include "display_hdr.h"
#include "label_widgets.h"
#include "quick_save.h"
#include "tab_widgets.h"
#include "widgets.h"

#include <QAbstractButton>
#include <QAbstractItemView>
#include <QAbstractSpinBox>
#include <QApplication>
#include <QCheckBox>
#include <QComboBox>
#include <QEvent>
#include <QFont>
#include <QHBoxLayout>
#include <QKeyEvent>
#include <QLabel>
#include <QMenu>
#include <QLineEdit>
#include <QPalette>
#include <QTabBar>
#include <QMouseEvent>
#include <QPainter>
#include <QPushButton>
#include <QSlider>
#include <QSpinBox>
#include <QStackedWidget>
#include <QThread>
#include <QTimer>
#include <QVBoxLayout>
#include <QWheelEvent>

#include <algorithm>
#include <limits>
#include <array>
#include <cmath>
#include <cstdlib>
#include <functional>
#include <future>
#include <set>
#include <stdexcept>

#include "i18n.h"
#include "key_bindings.h"
#include "shortcuts.h"
#include "stills_at_times_dialog.h"
#include "keyboard.h"
#include "key_guide.h"
#include "metric_order.h"
#include "text_panel.h"
#include "theme.h"
#include "video_compare_view.h"
#ifdef VML_NATIVE_PLAYBACK
#include "native_backend.h"
#endif
#include "video_surround.h"
#include "widgets.h"
#include "window_helpers.h"
#include "vml/app_log.h"
#include "vml/film_grain_scoring.h"
#include "vml/metrics.h"
#include "vml/number_format.h"
#include "vml/python_text.h"
#include "vml/time_format.h"

// Use app::tr() explicitly because inside a Q_OBJECT class, bare tr() resolves to Qt's QObject::tr().
namespace vml::app {

using frame_compare_parts::log_off_screen;
using frame_compare_parts::release_after_ms;
using frame_compare_parts::takes_typing;

namespace {

// Shown whenever there is no pair to inspect. Does not ask for a run because
// frames can be compared before any metrics are calculated.
const char* const nothing_to_compare = N_("Select a source video and add a test video to compare their frames.");

#ifdef VML_NATIVE_PLAYBACK
// Retry interval when native_backend::unload() defers releasing the GPU device
// because a background load or teardown is still using it.
constexpr int retry_unload_ms = 2'000;
#endif

}  // namespace

double parse_timestamp(const QString& value) {
    // Reuses the core timestamp parser (shared with the CLI) and maps error codes to UI messages.
    const TimeReading reading = read_time(value.toStdString());
    if (reading.seconds) {
        return *reading.seconds;
    }
    switch (reading.error) {
    case TimeError::negative:
        throw std::invalid_argument(app::tr("Timestamp cannot be negative").toStdString());
    case TimeError::not_finite:
        throw std::invalid_argument(app::tr("Timestamp must be a finite number").toStdString());
    case TimeError::not_whole:
        throw std::invalid_argument(app::tr("Hours and minutes must be whole numbers").toStdString());
    case TimeError::seconds_too_large:
        throw std::invalid_argument(app::tr("Seconds must be below 60").toStdString());
    case TimeError::minutes_too_large:
        throw std::invalid_argument(app::tr("Minutes must be below 60").toStdString());
    case TimeError::format:
        break;
    }
    throw std::invalid_argument(app::tr("Use seconds, M:SS, or H:MM:SS.sss").toStdString());
}

// ------------------------------------------------------------------ FrameView

FrameView::FrameView(Zoom& zoom, QWidget* parent)
    : PannableFrame(
          parent,
          [this] {
              return !image_.isNull() &&
                     zoom_.can_drag({width(), height()}, {image_.width(), image_.height()}, devicePixelRatioF());
          },
          [this](QPointF moved) {
              if (!image_.isNull() && zoom_.drag(moved.x(), moved.y(), {width(), height()},
                                                 {image_.width(), image_.height()}, devicePixelRatioF())) {
                  update();
              }
          }),
      zoom_(zoom) {
    set_accessible_role(this, QAccessible::Graphic);  // Accessible name is set by FrameComparePanel.
    // Centered overlay showing a status message and the shortcut guide beneath it.
    screen_text_ = new QWidget(this);
    screen_text_->setAttribute(Qt::WA_TransparentForMouseEvents);
    auto* column = new QVBoxLayout(screen_text_);
    column->addStretch(1);
    label_ = new QLabel(app::tr(nothing_to_compare));
    label_->setAlignment(Qt::AlignCenter);
    label_->setWordWrap(true);
    column->addWidget(label_);
    column->addSpacing(16);
    key_guide_ = new KeyGuide;
    column->addWidget(key_guide_, 0, Qt::AlignHCenter);
    column->addStretch(1);
    show_look();  // Light text on dark surround until show_empty() switches to theme colors.
}

void FrameView::set_message(const QString& message, bool with_keys) {
    if (empty_) {
        empty_ = false;
        show_look();
    }
    image_ = QImage();
    scaled_ = QPixmap();
    label_->setText(message);
    key_guide_->setVisible(with_keys);
    screen_text_->show();
    fit_screen_text();
    zoom_changed();
}

void FrameView::show_empty(const QString& message) {
    set_message(message, true);
    empty_ = true;
    show_look();
    update();
}

void FrameView::show_look() {
    // In empty state, use the window theme palette; otherwise use light text on the dark video surround.
    label_->setStyleSheet(empty_ ? QStringLiteral("background: transparent;")
                                 : QStringLiteral("color: #ddd; background: transparent;"));
    key_guide_->set_themed(empty_);
}

void FrameView::set_image(const QImage& image) {
    if (empty_) {
        empty_ = false;
        show_look();
    }
    image_ = image;
    scaled_ = QPixmap();
    screen_text_->hide();
    zoom_changed();
}

void FrameView::fit_screen_text() {
    // Size the key guide to the largest dimensions that still leave room for the message.
    screen_text_->setGeometry(rect());
    const int message_height = label_->text().isEmpty() ? 0 : label_->heightForWidth(width() * 9 / 10) + 16;
    key_guide_->fit(QSize(width() * 9 / 10, std::max(0, height() * 9 / 10 - message_height)));
}

void FrameView::zoom_changed() {
    refresh_cursor();
    update();
}

void FrameView::resizeEvent(QResizeEvent* event) {
    if (screen_text_->isVisibleTo(this)) {
        fit_screen_text();
    }
    QWidget::resizeEvent(event);
    refresh_cursor();
}

void FrameView::paintEvent(QPaintEvent* /*event*/) {
    // Draw the frame at the current zoom placement, caching the downscaled pixmap per size.
    QPainter painter(this);
    // Dark surround around frames and while loading (video_surround.h); window theme color when empty.
    painter.fillRect(rect(), empty_ ? palette().color(QPalette::Window) : video_surround());
    if (!image_.isNull()) {
        const double ratio = devicePixelRatioF();
        const Placement place = zoom_.placement({width(), height()}, {image_.width(), image_.height()}, ratio);
        const QSize size(static_cast<int>(std::lround(place.width * ratio)),
                         static_cast<int>(std::lround(place.height * ratio)));
        if (size.width() < image_.width()) {
            // Downscaling (e.g. fit-to-window): smooth filter, cached per target size.
            if (scaled_.isNull() || scaled_.size() != size) {
                scaled_ = QPixmap::fromImage(image_.scaled(size, Qt::IgnoreAspectRatio, Qt::SmoothTransformation));
                scaled_.setDevicePixelRatio(ratio);
            }
            painter.drawPixmap(QPointF(place.x, place.y), scaled_);
        } else {
            // 100% or zoomed in: nearest-neighbor rendering so individual pixels stay sharp.
            painter.drawImage(QRectF(place.x, place.y, place.width, place.height), image_);
        }
    }
    painter.setPen(palette().color(QPalette::Mid));
    painter.drawRect(rect().adjusted(0, 0, -1, -1));
}


// ------------------------------------------------------------------ Panel construction

FrameComparePanel::FrameComparePanel(PreviewColorMode color_mode, int decoded_videos, TaskPool& pool, Host& host,
                                     QWidget* parent)
    : QWidget(parent), pool_(pool), host_(host), decoded_videos_(std::max(1, decoded_videos)), color_mode_(color_mode) {
    // Reordering can change the fallback metric as well as the order of the pills and scores.
    connect(&metric_order_signal(), &MetricOrderSignal::changed, this, [this] {
        update_worst_row(true);
        update_frame_line();
    });
    // Fires a single-click gesture once the double-click window has elapsed.
    click_timer_.setSingleShot(true);
    connect(&click_timer_, &QTimer::timeout, this, [this] {
        if (const std::string action = action_for_gesture("click"); !action.empty()) {
            run_compare_action(action);
        }
    });
    auto* root = new QVBoxLayout(this);

    // Top controls sit in a toolbar container; bottom playback/seek/loop controls sit in a card.
    QBoxLayout* top_layout = nullptr;
    QWidget* top_bar = theme::container("toolbar", false, &top_layout);
    add_video_row(top_layout);
    add_colour_row(top_layout);
    root->addWidget(top_bar);
    add_view(root);
    QBoxLayout* controls_layout = nullptr;
    QWidget* controls = theme::container("card", false, &controls_layout);
    add_seek_rows(controls_layout);
    add_inspect_row(controls_layout);
    root->addWidget(controls);
    add_labels(root);
    make_timers();
    // Return focus to the playback controls after mouse selection in a combo box
    // (mirroring timeline clicks): otherwise S (hold to show source) would
    // jump to an item starting with "s", Space would reopen the popup, and
    // arrows would cycle the combo instead of videos/frames. Keyboard users who
    // tabbed to the combo keep focus (focus ring visible). Dismissing the popup
    // with Esc or an outside click is handled via QEvent::Hide in eventFilter.
    const std::array<QComboBox*, 4> combos{video_combo, zoom_combo, color_mode_combo, source_resolution_combo};
    for (QComboBox* combo : combos) {
        connect(combo, &QComboBox::activated, this, [this] { give_back_focus_after_choice(); });
    }

    // Install the event filter on this panel's widgets rather than QApplication
    // so closed windows are not kept referenced.
    installEventFilter(this);
    for (QWidget* child : findChildren<QWidget*>()) {
        child->installEventFilter(this);
    }
    for (QComboBox* combo : combos) {
        combo->view()->window()->installEventFilter(this);  // Filter the combo popup window too.
    }
    update_enabled_state();
}

// Test-video selector row: previous/next buttons, video combo, and zoom combo.
void FrameComparePanel::add_video_row(QBoxLayout* root) {
    auto* top = new QHBoxLayout;
    previous_video_button = new QPushButton(QString::fromUtf8("\xE2\x86\x90"));  // ←
    connect(previous_video_button, &QPushButton::clicked, this, [this] { cycle_distorted(-1); });
    video_combo = new QComboBox;
    // Show full names in the popup (issue #200) without letting the longest name
    // inflate the window's minimum width.
    video_combo->setSizeAdjustPolicy(QComboBox::AdjustToMinimumContentsLengthWithIcon);
    video_combo->setMinimumContentsLength(30);
    connect(video_combo, &QComboBox::currentIndexChanged, this, [this](int index) { on_video_selected(index); });
    next_video_button = new QPushButton(QString::fromUtf8("\xE2\x86\x92"));  // →
    connect(next_video_button, &QPushButton::clicked, this, [this] { cycle_distorted(1); });
    // Shared zoom state across stills, playback, source, and test encodes.
    // Every keyboard zoom step has a matching combo entry.
    zoom_combo = new QComboBox;
    zoom_combo->addItem(app::tr("Fit to window"), QVariant());
    for (const double factor : zoom_steps) {
        zoom_combo->addItem(percent_text(factor), factor);
    }
    zoom_combo->setToolTip(app::tr("Fit to window or pick a zoom level (at 100%, one video pixel equals one screen "
                                   "pixel). Drag a zoomed frame to pan."));
    connect(zoom_combo, &QComboBox::activated, this, [this](int index) { on_zoom_chosen(index); });
    // Associate each label with its control for screen readers.
    auto* video_label = new QLabel(app::tr("Test video:"));
    video_label->setBuddy(video_combo);
    top->addWidget(video_label);
    top->addWidget(previous_video_button);
    top->addWidget(video_combo, 1);
    top->addWidget(next_video_button);
    top->addWidget(theme::separator());
    auto* zoom_label = new QLabel(app::tr("Zoom:"));
    zoom_label->setBuddy(zoom_combo);
    top->addWidget(zoom_label);
    top->addWidget(zoom_combo);
    root->addLayout(top);
}

// Color row: HDR preview mode, reference playback resolution, color status,
// Advanced info, and Save stills.
void FrameComparePanel::add_colour_row(QBoxLayout* root) {
    auto* color_row = new QHBoxLayout;
    color_mode_combo = new QComboBox;
    color_mode_combo->addItem(app::tr("Display-aware (recommended)"), "display_aware");
    color_mode_combo->addItem(app::tr("HDR \xE2\x86\x92 SDR (100 nit; assume PQ if untagged)"), "hdr_to_sdr");
    color_mode_combo->addItem(app::tr("Unmanaged (diagnostic)"), "unmanaged");
    color_mode_combo->setCurrentIndex(
        std::max(0, color_mode_combo->findData(qt_text(std::string(preview_color_mode_value(color_mode_))))));
#ifdef __APPLE__
    color_mode_combo->setToolTip(app::tr("Display-aware detects PQ/HLG tags and shows them in HDR on an HDR display, "
                                         "tone-mapped to SDR on an SDR display. The fixed mode can recover an untagged "
                                         "PQ file."));
#else
    color_mode_combo->setToolTip(app::tr("Display-aware detects PQ/HLG tags and uses the Windows monitor's "
                                         "SDR-white setting. The fixed mode can recover an untagged PQ file."));
#endif
    connect(color_mode_combo, &QComboBox::currentIndexChanged, this, [this](int index) { on_color_mode_changed(index); });
    color_status_label = new ElidedLabel;  // Elides when narrow; full text stays in tooltip.
    theme::style(color_status_label, "color: {muted};");
    auto* color_mode_label = new QLabel(app::tr("HDR preview:"));
    color_mode_label->setBuddy(color_mode_combo);
    color_row->addWidget(color_mode_label);
    color_row->addWidget(color_mode_combo);
    source_resolution_combo = new QComboBox;
    source_resolution_combo->addItem(app::tr("Native resolution"), true);
    source_resolution_combo->addItem(app::tr("Downscale to test resolution"), false);
    source_resolution_combo->setToolTip(app::tr(
        "Playback only. Keep the cropped source at native resolution, or downscale "
        "it to fit the selected encode's cropped resolution. Both fit the window. "
        "Changing this may briefly buffer. Metric calculations are unaffected."));
    source_resolution_combo->setEnabled(false);
    connect(source_resolution_combo, &QComboBox::currentIndexChanged, this, [this](int /*index*/) {
        if (is_video_mode()) {
            load_current_video();
        }
    });
    auto* resolution_label = new QLabel(app::tr("Reference playback:"));
    resolution_label->setBuddy(source_resolution_combo);
    color_row->addWidget(resolution_label);
    color_row->addWidget(source_resolution_combo);
    // Cap minimum width so long translations (e.g. Spanish with a wide font)
    // do not push the window past its 1280 px default width; popups still open full width.
    for (QComboBox* combo : {color_mode_combo, source_resolution_combo}) {
        const int full = combo->sizeHint().width();
        combo->setMinimumWidth(std::min(full, theme::scaled(170)));
        combo->view()->setMinimumWidth(full);
    }
    color_row->addWidget(color_status_label, 1);
    color_row->addWidget(theme::separator());
    advanced_info_button = new QPushButton(app::tr("Advanced info"));
    advanced_info_button->setToolTip(app::tr("Shows decoder, display/HDR mode, and audio details for the current "
                                             "playback (selectable and copyable)."));
    PopupPanel::open_on_press(advanced_info_button, [this] { open_advanced_info(); });
    color_row->addWidget(advanced_info_button);
    // Quick-save button for exporting the current reference + test frame pair as PNGs (issue #224).
    save_still_button = new SaveButton(app::tr("Save stills"), SaveKind::picture);
    save_still_button->why_not = [this] {
        return current_entry() == nullptr ? nothing_shown_text() : still_save_ ? app::tr("Saving...") : QString();
    };
    save_still_button->describe = [] {
        return quick_save_tooltip(app::tr("this frame pair as PNG: the reference's frame and the test video's"), {}) +
               QStringLiteral("\n") +
               app::tr("Cropped and scaled to match metric comparison, with HDR tone-mapped to SDR.");
    };
    save_still_button->save = [this] { save_still(shown_still(StillSize::compared), host_.export_folder()); };
    save_still_button->save_as = [this](QMenu& menu) {
        const auto save_in_a_folder = [this](StillSize size) {
            // Capture the current frame pair before opening the folder dialog, since playback may continue.
            std::optional<StillSaveJob> still = shown_still(size);
            if (const QString folder = host_.choose_folder(); !folder.isEmpty()) {
                save_still(std::move(still), folder);
            }
        };
        connect(menu.addAction(app::tr("Frame pair as PNG...")), &QAction::triggered, this,
                [save_in_a_folder] { save_in_a_folder(StillSize::compared); });
        // Save each frame at its own native resolution (cropped for black bars, not scaled to match).
        QAction* native = menu.addAction(app::tr("Frame pair at native resolution..."));
        native->setToolTip(app::tr("Saves each frame at its native resolution (with black bars cropped as compared, "
                                   "without scaling one video to the other)."));
        connect(native, &QAction::triggered, this, [save_in_a_folder] { save_in_a_folder(StillSize::native); });
        connect(menu.addAction(app::tr("Frame pairs at times...")), &QAction::triggered, this, [this] {
            StillsAtTimesDialog dialog(*this, host_);
            dialog.exec();
        });
    };
    color_row->addWidget(save_still_button);
    root->addLayout(color_row);
}

// Header label and stacked viewer (still FrameView + lazy VideoCompareView).
void FrameComparePanel::add_view(QVBoxLayout* root) {
    // Show the full name when it fits, else the shortened name (Settings > Window > Video names),
    // middle-eliding if neither fits (issue #200).
    showing_label = new ElidedLabel;
    showing_label->set_elide_mode(Qt::ElideMiddle);
    QFont font = showing_label->font();
    font.setBold(true);
    font.setPointSize(font.pointSize() + 1);
    showing_label->setFont(font);
    showing_label->setAlignment(Qt::AlignCenter);
    showing_label->set_text(app::tr("No videos loaded"));
    root->addWidget(showing_label);

    viewer = new FrameView(zoom_);
    viewer->setAccessibleName(app::tr("Frame shown"));
    content_stack_ = new QStackedWidget;
    content_stack_->addWidget(viewer);
    root->addWidget(content_stack_, 1);
}

// Play/pause, audio toggle, frame/timestamp inputs, and timeline slider.
void FrameComparePanel::add_seek_rows(QBoxLayout* root) {
    auto* seek = new QHBoxLayout;
    play_button = new PlayPauseButton;
    theme::set_role(play_button, "primary");  // Primary action button in VML Modern.
    connect(play_button, &QPushButton::clicked, this, [this] { on_play_clicked(); });
    audio_checkbox = new QCheckBox(app::tr("Audio"));  // Tooltip populated in show_keys().
    audio_checkbox->setChecked(true);
    connect(audio_checkbox, &QCheckBox::toggled, this, [this](bool enabled) {
        if (video_view != nullptr) {
            video_view->set_audio_enabled(enabled);
        }
        if (is_video_mode()) {
            update_frame_line();  // "No sound" is only shown when Audio is checked.
        }
    });
    previous_frame_button = new QPushButton(app::tr("\xE2\x88\x92 Frame"));
    connect(previous_frame_button, &QPushButton::clicked, this, [this] { set_frame(frame_ - 1); });
    frame_spin = new QSpinBox;
    frame_spin->setRange(0, 0);
    frame_spin->setKeyboardTracking(false);
    connect(frame_spin, &QSpinBox::valueChanged, this, [this](int value) { set_frame(value); });
    frame_spin_edit_ = frame_spin->findChild<QLineEdit*>();
    // Commit on Enter even if the spinbox value equals what it held before typing
    // (playback may have moved frame_ since then, so valueChanged would not fire).
    connect(frame_spin_edit_, &QLineEdit::returnPressed, this, [this] {
        frame_typing_ = false;
        if (frame_spin->value() != frame_) {
            set_frame(frame_spin->value());
        }
    });
    timestamp_edit = new QLineEdit("0:00:00.000");
    timestamp_edit->setMaximumWidth(timestamp_edit->fontMetrics().horizontalAdvance(QStringLiteral("0:00:00.000")) +
                                    theme::scaled(24));
    timestamp_edit->setToolTip(app::tr("Enter seconds, M:SS, or H:MM:SS.sss"));
    connect(timestamp_edit, &QLineEdit::editingFinished, this, [this] { on_timestamp_committed(); });
    next_frame_button = new QPushButton(app::tr("+ Frame"));
    connect(next_frame_button, &QPushButton::clicked, this, [this] { set_frame(frame_ + 1); });
    seek->addWidget(play_button);
    seek->addWidget(audio_checkbox);
    seek->addWidget(theme::separator());
    seek->addWidget(previous_frame_button);
    auto* frame_label = new QLabel(app::tr("Frame:"));
    frame_label->setBuddy(frame_spin);
    seek->addWidget(frame_label);
    seek->addWidget(frame_spin);
    auto* timestamp_label = new QLabel(app::tr("Timestamp:"));
    timestamp_label->setBuddy(timestamp_edit);
    seek->addWidget(timestamp_label);
    seek->addWidget(timestamp_edit);
    seek->addWidget(next_frame_button);
    root->addLayout(seek);

    timeline = new BandSlider(Qt::Horizontal);
    timeline->setAccessibleName(app::tr("Timeline"));
    timeline->setRange(0, 0);
    connect(timeline, &QSlider::valueChanged, this, [this](int value) { set_frame(value); });
    // Keep arrow keys bound to video switching after clicking the timeline:
    // TabFocus prevents mouse clicks from focusing the slider, and clicking it
    // while typing in a seek box moves focus back to the playback controls.
    timeline->setFocusPolicy(Qt::TabFocus);
    connect(timeline, &QSlider::sliderPressed, this, [this] {
        if (takes_typing(QApplication::focusWidget())) {
            focus_controls();
        }
    });
    root->addWidget(timeline);
}

// Frame details readout and shortcut hint line.
void FrameComparePanel::add_labels(QVBoxLayout* root) {
    // WrappingLabel avoids widening the page's minimum width (see QuietTabWidget).
    detail_label = new WrappingLabel;
    detail_label->setTextFormat(Qt::RichText);  // Active metric is bolded in update_frame_line().
    detail_label->setAlignment(Qt::AlignCenter);
    detail_label->set_text(app::tr("No frame selected."));
    root->addWidget(detail_label);
    guide_label = new QLabel;
    guide_label->setAlignment(Qt::AlignCenter);
    theme::style(guide_label, "color: {muted};");
    guide_label->setWordWrap(true);
    root->addWidget(guide_label);
    // Keep shortcut hints and button tooltips in sync with Settings > Shortcuts.
    show_keys();
    connect(key_bindings_signal(), &KeyBindingsSignal::changed, this, [this] { show_keys(); });
}

void FrameComparePanel::show_keys() {
    guide_label->setText(video_compare_hint());
    // Refer to "show_source" by its key cap if bound, otherwise by action name.
    const std::vector<QKeySequence> source_keys = keys_for("show_source");
    audio_checkbox->setToolTip(app::tr(
        "Native playback plays one source soundtrack continuously across {source} and encode switches. "
        "Missing/unsupported source audio stays silent. The FFmpeg fallback plays the "
        "source's soundtrack too. Video buffering also pauses audio.",
        {{"source", source_keys.empty() ? QStringLiteral("\"%1\"").arg(action_text("show_source"))
                                        : key_cap_text(source_keys.front())}}));
    set_tip_before_shortcut(previous_video_button, action_text("previous_video"));
    set_tip_before_shortcut(next_video_button, action_text("next_video"));
    show_shortcut_in_tip(play_button, "play_pause");
    show_shortcut_in_tip(previous_frame_button, "previous_frame");
    show_shortcut_in_tip(next_frame_button, "next_frame");
    show_shortcut_in_tip(previous_video_button, "previous_video");
    show_shortcut_in_tip(next_video_button, "next_video");
    show_shortcut_in_tip(previous_worst_button, "previous_worst");
    show_shortcut_in_tip(next_worst_button, "next_worst");
    show_shortcut_in_tip(worst_frames_choice, "worst_or_segments");
    show_shortcut_in_tip(weak_segments_choice, "worst_or_segments");
}

void FrameComparePanel::make_timers() {
    seek_timer_ = new QTimer(this);
    seek_timer_->setSingleShot(true);
    seek_timer_->setInterval(120);
    connect(seek_timer_, &QTimer::timeout, this, [this] { request_current_frames(); });
    display_timer_ = new QTimer(this);
    display_timer_->setSingleShot(true);
    display_timer_->setInterval(200);
    connect(display_timer_, &QTimer::timeout, this, [this] { on_display_maybe_changed(); });
    display_watch_ = std::make_unique<DisplayWatch>([this] { display_timer_->start(); });
    // Treat app hide like an explicit pause so Loop does not auto-resume it.
    app_hide_watch_ = std::make_unique<AppHideWatch>([this] {
        if (video_view != nullptr && video_view->playback_requested()) {
            loop_.set_paused_by_user(true);
            video_view->set_playing(false);
        }
    });
    // Throttle seek-widget and readout updates to 10 Hz during playback.
    position_timer_ = new QTimer(this);
    position_timer_->setSingleShot(true);
    position_timer_->setInterval(100);
    connect(position_timer_, &QTimer::timeout, this, [this] { show_video_position(); });
    // Release decoders, caches, and GPU device after the tab stays hidden;
    // showEvent reloads from the same frame.
    release_timer_ = new QTimer(this);
    release_timer_->setSingleShot(true);
    connect(release_timer_, &QTimer::timeout, this, [this] { release_held(); });
    // Periodically re-check missing files while the tab is visible.
    missing_timer_ = new QTimer(this);
    missing_timer_->setInterval(static_cast<int>(FileChecks::refresh_seconds * 1000));
    connect(missing_timer_, &QTimer::timeout, this, [this] { look_for_missing_files(); });
}

// Releases held playback/still resources while hidden, then retries unloading
// the GPU device until no worker still references it.
void FrameComparePanel::release_held() {
    if (release_stage_ == ReleaseStage::everything) {
        if (off_screen_since_.isValid() && !videos_released_) {
            videos_released_ = true;
            log_off_screen("its videos are let go of", off_screen_since_.elapsed());
        }
        if (video_view != nullptr) {
            video_view->clear();
        }
        // Drop cached stills and the displayed image (~33 MB each at 4K) so they
        // are re-extracted on return, while preserving any status message.
        stills_.forget_images();
        if (!viewer->image().isNull()) {
            viewer->set_message(QString());
        }
        release_stage_ = ReleaseStage::device;
    }
#ifdef VML_NATIVE_PLAYBACK
    // Unload the shared GPU device once decoders and presenter have released it.
    if (!native_backend::unload()) {
        release_timer_->start(retry_unload_ms);
    }
#endif
}

FrameComparePanel::~FrameComparePanel() {
    // QWidget closes a focused editor after this panel's members have gone.
    // Its final value change must no longer seek or update the frame labels.
    timestamp_edit->disconnect(this);
    frame_spin->disconnect(this);
    frame_spin_edit_->disconnect(this);
    cancel();
    if (video_view != nullptr) {
        for (QThread* worker : video_view->live_workers()) {
            worker->wait();
        }
    }
}

// ------------------------------------------------------------------ Window API

void FrameComparePanel::set_runs(std::vector<FrameComparisonEntry> entries) {
    for (auto& entry : entries) apply_auto_crop(entry);
    // Match by row across score updates, before replacing the old comparison.
    const auto* old = current_entry();
    const auto found = old == nullptr ? entries.end() : std::ranges::find_if(entries, [old](const auto& entry) {
        return old->row.empty() ? entry.identity == old->identity : entry.row == old->row;
    });
    const bool retained = found != entries.end();
    const bool reload = !retained || !VideoCompareView::plays_alike(old->comparison, found->comparison);
    current_index_ = retained ? static_cast<std::size_t>(found - entries.begin()) : 0;
    entries_ = std::move(entries);
    ++generation_;
    cancel_frame_extracts();
    // Clear previous frame-extraction errors so files that returned are retried.
    stills_.forget_errors();

    if (!retained) {
        show_unplayable_error({});
    }
    {
        const QSignalBlocker blocker(video_combo);
        video_combo->clear();
        for (const FrameComparisonEntry& entry : entries_) {
            video_combo->addItem(entry.label);
            video_combo->setItemData(video_combo->count() - 1, entry.label, Qt::ToolTipRole);
        }
        name_videos();
        if (!entries_.empty()) {
            video_combo->setCurrentIndex(static_cast<int>(current_index_));
        }
    }
    apply_last_frame();
    update_enabled_state();
    update_labels();
    if (entries_.empty()) {
        viewer->show_empty(app::tr(nothing_to_compare));
        content_stack_->setCurrentWidget(viewer);
        if (video_view != nullptr) {
            video_view->clear();
        }
    } else if (on_screen_) {
        if (is_video_mode()) {
            // Only reload when the displayed pair's playable properties actually
            // changed: avoids restarting decoders on score updates or metadata
            // arrivals that playback does not read (VideoCompareView::plays_alike).
            if (reload) {
                load_current_video();
            }
        } else {
            show_still();
        }
    }
}

long long FrameComparePanel::tab_last_frame(const FrameComparisonEntry* shown) const {
    // Shortest frame count across all playable pairs plus the currently shown
    // pair (matching VideoCompareView's series end). Unplayable rows (missing
    // files, resolution tests) only cap the range while selected. While hidden,
    // skip disk checks (recomputed in showEvent).
    const VideoCompareView::Found found =
        on_screen_ ? found_ : VideoCompareView::Found([](const std::filesystem::path&) { return true; });
    std::optional<long long> shortest;
    for (const FrameComparisonEntry& entry : entries_) {
        if (&entry == shown || VideoCompareView::can_play(entry.comparison, found).first) {
            const long long count = std::max(1LL, entry.comparison.frame_count);
            shortest = shortest ? std::min(*shortest, count) : count;
        }
    }
    // Both Qt seek controls take int. Use their common limit for open_at and loop bounds too.
    return std::min<long long>(shortest.value_or(1) - 1, std::numeric_limits<int>::max());
}

void FrameComparePanel::apply_last_frame() {
    const long long maximum = tab_last_frame(current_entry());
    frame_ = std::min(frame_, maximum);
    // Clamp the loop center too so the loop row never references a frame past the end.
    loop_.keep_within(maximum);
    sync_seek_widgets(maximum);
}

const FrameComparisonEntry* FrameComparePanel::current_entry() const {
    return entries_.empty() ? nullptr : &entries_[current_index_];
}

void FrameComparePanel::set_frame(long long frame) {
    if (entries_.empty()) {
        return;
    }
    const long long bounded = std::clamp(frame, 0LL, static_cast<long long>(frame_spin->maximum()));
    const bool changed = bounded != frame_;
    frame_ = bounded;
    if (!syncing_video_position_) {
        // User-initiated seek: re-center the loop around this frame.
        loop_.go_to(frame_);
        refresh_loop_text();
    }
    sync_seek_widgets();
    update_labels();
    if (is_video_mode()) {
        // Seek playback unless this call originated from playback position sync.
        const double fps = current_entry()->comparison.fps;
        if (!syncing_video_position_ && video_view != nullptr && fps > 0) {
            video_view->set_position(static_cast<int>(std::nearbyint(static_cast<double>(frame_) / fps * 1000)));
        }
    } else if (changed || current_image() == nullptr) {
        ++generation_;
        seek_timer_->start();
    }
}

FrameComparePanel::OpenAt FrameComparePanel::open_at(const std::string& identity, long long frame) {
    const auto found = std::find_if(entries_.begin(), entries_.end(),
                                    [&identity](const FrameComparisonEntry& entry) { return entry.identity == identity; });
    if (found == entries_.end()) {
        return OpenAt::no_pair;
    }
    if (frame < 0 || frame > tab_last_frame(&*found)) {  // Range with that pair selected.
        return OpenAt::past_end;
    }
    const auto index = static_cast<std::size_t>(found - entries_.begin());
    if (index == current_index_) {
        set_frame(frame);
        return OpenAt::shown;
    }
    select_video(index);
    // Set the target frame before loading so stills/playback start there directly.
    frame_ = frame;
    loop_.go_to(frame);
    refresh_loop_text();
    if (on_screen_) {
        show_chosen_video();
    } else {
        sync_seek_widgets();
        show_unplayable_error({});
        update_labels();  // Actual load happens in showEvent.
        update_enabled_state();
    }
    return OpenAt::shown;
}

long long FrameComparePanel::last_frame() const { return frame_spin->maximum(); }

void FrameComparePanel::cycle_distorted(int direction) {
    if (entries_.size() < 2) {
        return;
    }
    // Wrap around in both directions (C++ % can be negative).
    const auto count = static_cast<long long>(entries_.size());
    const long long next = (static_cast<long long>(current_index_) + direction) % count;
    select_video(static_cast<std::size_t>((next + count) % count));
    show_chosen_video();
}

void FrameComparePanel::set_decoded_videos(int count) {
    decoded_videos_ = std::max(1, count);
    if (video_view != nullptr) {
        video_view->set_decoded_videos(decoded_videos_);
    }
}

void FrameComparePanel::prepare_playback() {
#ifdef VML_NATIVE_PLAYBACK
    (void)native_backend::load();  // Reuses any in-progress load.
    if (!on_screen_) {
        release_stage_ = ReleaseStage::everything;
        release_timer_->start(release_after_ms);
    }
#endif
}

bool FrameComparePanel::busy() const {
    return tasks_.busy() || (video_view != nullptr && !video_view->live_workers().empty());
}

void FrameComparePanel::cancel() {
    seek_timer_->stop();
    ++generation_;
    cancel_frame_extracts();
    black_bars_.cancel_detections();
    if (still_save_) {
        still_save_->cancel();
    }
    if (video_view != nullptr) {
        video_view->clear();
    }
}

// ------------------------------------------------------------------ Lifecycle


void FrameComparePanel::set_video_name_rule(const VideoNameRule& rule) {
    name_rule_ = rule;
    name_videos();
    update_labels();
}

void FrameComparePanel::name_videos() {
    std::vector<QString> labels;
    labels.reserve(entries_.size());
    for (const FrameComparisonEntry& entry : entries_) {
        labels.push_back(entry.label);
    }
    shown_names_ = shown_video_names(labels, name_rule_);
}

void FrameComparePanel::update_labels() {
    const FrameComparisonEntry* entry = current_entry();
    if (entry == nullptr) {
        showing_label->set_text(app::tr("No videos to compare"));
        detail_label->set_text(app::tr("No frame selected."));
        color_status_label->set_text(app::tr("No video selected."));
        update_worst_row();  // Hide the worst-frame row when no pair is selected.
        return;
    }
    const FrameComparison& comparison = entry->comparison;
    const QString side =
        showing_source_ ? app::tr("SOURCE")
                        : app::tr("{side} {number} of {count}",
                                  {{"side", app::tr("TEST")}, {"number", current_index_ + 1}, {"count", entries_.size()}});
    const QString name = showing_source_ ? qt_text(platform::path_text(comparison.source_info.path.filename()))
                                         : entry->label;
    const QString shorter =
        !showing_source_ && current_index_ < shown_names_.size() ? shown_names_[current_index_] : name;
    // FFmpeg-extracted stills omit H.274 film grain that VVdeC synthesizes;
    // stills extracted via the app's own decoder (still_from_the_app) include it.
    const VideoInfo& shown = frame_video_info(comparison, showing_source_ ? FrameSide::source : FrameSide::distorted);
    const bool video = is_video_mode();
    const bool grain_not_shown =
        !video && app_managed_only(effective_film_grain(shown)) && !still_from_the_app(shown);
    const QString note =
        grain_not_shown ? QString::fromUtf8(" \xC2\xB7 ") + app::tr("film grain not shown in stills") : QString();
    const QString dash = QString::fromUtf8(" \xE2\x80\x94 ");
    showing_label->set_text_or_shorter(side + dash + name + note, side + dash + shorter + note);
    update_worst_row();
    update_frame_line(video);
    update_color_status(video);
}

void FrameComparePanel::update_frame_line(bool video) {
    const FrameComparisonEntry* entry = current_entry();
    if (entry == nullptr) {
        return;
    }
    const FrameComparison& comparison = entry->comparison;
    const double seconds = comparison.fps > 0 ? static_cast<double>(frame_) / comparison.fps : 0;
    // Rich text so the active metric can be bolded; escape all other fields.
    QStringList parts{app::tr("Frame {frame:,}", {{"frame", frame_}}).toHtmlEscaped(),
                      qt_text(format_hms(seconds, 3)).toHtmlEscaped(), score_text(*entry)};
    if (video) {
        parts.append(concise_playback_status().toHtmlEscaped());
    }
    if (comparison.auto_crop_pending) {
        // Warn explicitly while auto-crop is pending so uncropped frames are not mistaken for cropped ones.
        parts.append((black_bars_.detecting(pair_key(*entry))
                          ? app::tr("detecting black bars\xE2\x80\xA6")
                          : app::tr("black bars not detected yet \xE2\x80\x94 shown uncropped"))
                         .toHtmlEscaped());
    }
    // Preserve three-space padding around the middot in rich text (HTML collapses
    // ordinary spaces, so use two NBSPs plus one breakable space).
    detail_label->set_text(parts.join(QString::fromUtf8("\xC2\xA0\xC2\xA0 \xC2\xB7 \xC2\xA0\xC2\xA0")));
}

QString FrameComparePanel::score_text(const FrameComparisonEntry& entry) const {
    // Formats per-frame metric scores for the current frame, or an explanation if unavailable.
    if (!entry.scores) {
        return app::tr("No scores loaded").toHtmlEscaped();
    }
    const std::string chosen = stepper_.metric(entry.identity, entry.scores);
    QStringList values;
    for (const MetricDefinition* shown : shown_metrics()) {
        const MetricDefinition& metric = *shown;
        if (metric.kind != MetricKind::frame) {
            continue;
        }
        const FrameMetricResult* scores = entry.scores->metric_results.frame(metric.key);
        if (scores == nullptr) {
            continue;
        }
        const auto found = std::lower_bound(scores->frame.begin(), scores->frame.end(), frame_);
        if (found == scores->frame.end() || *found != frame_) {
            continue;
        }
        const double value = scores->values[static_cast<std::size_t>(found - scores->frame.begin())];
        if (std::isnan(value)) {
            continue;
        }
        // Keep each metric's name and value together when the line wraps.
        const QString text = WrappingLabel::unbroken(
            qt_text(std::string(metric.label) + " " + metric.format_value(value) + std::string(metric.value_suffix))
                .toHtmlEscaped());
        if (metric.key == chosen) {
            values.prepend(QStringLiteral("<b>") + text + QStringLiteral("</b>"));
        } else {
            values.append(text);
        }
    }
    if (!values.isEmpty()) {
        return values.join(QString::fromUtf8(" \xC2\xB7 "));
    }
    return app::tr("Metrics not calculated for this frame").toHtmlEscaped();
}

PreviewColorSettings FrameComparePanel::color_settings() const {
    return {color_mode_, display_hdr_.hdr_enabled, display_hdr_.sdr_white_nits};
}

bool FrameComparePanel::refresh_display_hdr() {
    // Re-queries the display's HDR state; returns true if it changed.
    const std::optional<platform::DisplayHdrInfo> found = window_display_hdr(window());
    if (!found && !display_retried_) {
        display_retried_ = true;
        display_timer_->start();
    }
    // Keep the last known state if the display is momentarily unavailable (e.g. mid-drag between monitors).
    const platform::DisplayHdrInfo current = found.value_or(display_hdr_);
    if (current == display_hdr_) {
        return false;
    }
    display_hdr_ = current;
    ++generation_;
    cancel_frame_extracts();
    update_labels();
    return true;
}

void FrameComparePanel::on_display_maybe_changed() {
    if (isVisible() && refresh_display_hdr()) {
        show_or_request();
    }
}

void FrameComparePanel::update_color_status(bool video) {
    // Updates the color-management status label for the currently shown frame/video.
    const FrameComparisonEntry* entry = current_entry();
    if (entry == nullptr) {
        return;
    }
    const VideoInfo& info = frame_video_info(entry->comparison, shown_side());
    const std::optional<std::string> kind = hdr_kind(info);
    // FFmpeg fallback playback is always SDR, never native HDR presentation.
    const bool ffmpeg_playback = video_view != nullptr && video_view->plays_with_ffmpeg();
    const QString prefix = video ? app::tr("Video playback \xC2\xB7 ") : QString();
    if (color_mode_ == PreviewColorMode::unmanaged) {
        color_status_label->set_text(
            app::tr("{prefix}{kind} input \xC2\xB7 tone mapping off",
                    {{"prefix", prefix}, {"kind", kind ? qt_text(*kind) : app::tr("SDR / untagged")}}));
        return;
    }
    const PreviewColorSettings settings = color_settings();
    if (color_mode_ == PreviewColorMode::hdr_to_sdr) {
        QString source = kind ? qt_text(*kind) : app::tr("Untagged input (assuming HDR10 / PQ)");
        if (video) {
            static const std::set<std::string, std::less<>> untagged{"", "unknown", "unspecified"};
            if (!kind && !untagged.contains(info.color_transfer)) {
                source = app::tr("SDR input");
            }
            color_status_label->set_text(
                app::tr("{prefix}{source} \xC2\xB7 SDR preview", {{"prefix", prefix}, {"source", source}}));
            return;
        }
        color_status_label->set_text(
            app::tr("{prefix}{source} \xC2\xB7 fixed HDR \xE2\x86\x92 SDR at {target_nits:g} nit",
                    {{"prefix", prefix}, {"source", source}, {"target_nits", settings.target_nits()}}));
        return;
    }
    if (!kind) {
        const std::string primaries = ascii_lower(info.color_primaries);
        const bool wide_gamut = primaries == "bt2020" || primaries == "bt.2020";
        if (video && wide_gamut && display_hdr_.hdr_enabled == true && !ffmpeg_playback) {
#ifdef __APPLE__
            color_status_label->set_text(app::tr(
                "{prefix}BT.2020 wide-gamut input \xC2\xB7 HDR display \xC2\xB7 native 10-bit Metal presentation",
                {{"prefix", prefix}}));
#else
            color_status_label->set_text(app::tr(
                "{prefix}BT.2020 wide-gamut input \xC2\xB7 Windows HDR on \xC2\xB7 native 10-bit D3D11 presentation",
                {{"prefix", prefix}}));
#endif
            return;
        }
        color_status_label->set_text(
            app::tr("{prefix}SDR / untagged input \xC2\xB7 no tone mapping", {{"prefix", prefix}}));
        return;
    }
    const QString target = video ? app::tr("SDR preview") : app::tr("SDR at 100 nit");
    if (display_hdr_.hdr_enabled == true) {
        if (video) {
            if (ffmpeg_playback) {
                color_status_label->set_text(app::tr("{prefix}{kind} \xC2\xB7 SDR preview (native HDR unavailable)",
                                                     {{"prefix", prefix}, {"kind", qt_text(*kind)}}));
                return;
            }
#ifdef __APPLE__
            color_status_label->set_text(app::tr(
                "{prefix}{kind} \xC2\xB7 HDR display \xC2\xB7 native 10-bit Metal presentation \xC2\xB7 tone mapping off",
                {{"prefix", prefix}, {"kind", qt_text(*kind)}}));
#else
            color_status_label->set_text(app::tr(
                "{prefix}{kind} \xC2\xB7 Windows HDR on \xC2\xB7 native 10-bit D3D11 presentation \xC2\xB7 tone "
                "mapping off",
                {{"prefix", prefix}, {"kind", qt_text(*kind)}}));
#endif
            return;
        }
#ifdef __APPLE__
        color_status_label->set_text(
            app::tr("{prefix}{kind} \xC2\xB7 display-aware HDR \xE2\x86\x92 SDR at {target_nits:g} nit \xC2\xB7 HDR "
                    "display",
                    {{"prefix", prefix}, {"kind", qt_text(*kind)}, {"target_nits", settings.target_nits()}}));
#else
        color_status_label->set_text(app::tr(
            "{prefix}{kind} \xC2\xB7 display-aware HDR \xE2\x86\x92 SDR \xC2\xB7 Windows HDR on \xC2\xB7 SDR white "
            "{target_nits:g} nit",
            {{"prefix", prefix}, {"kind", qt_text(*kind)}, {"target_nits", settings.target_nits()}}));
#endif
    } else if (display_hdr_.hdr_enabled == false) {
#ifdef __APPLE__
        color_status_label->set_text(app::tr("{prefix}{kind} \xC2\xB7 HDR \xE2\x86\x92 {target} \xC2\xB7 SDR display",
                                             {{"prefix", prefix}, {"kind", qt_text(*kind)}, {"target", target}}));
#else
        color_status_label->set_text(
            app::tr("{prefix}{kind} \xC2\xB7 HDR \xE2\x86\x92 {target} \xC2\xB7 Windows HDR off",
                    {{"prefix", prefix}, {"kind", qt_text(*kind)}, {"target", target}}));
#endif
    } else {
        color_status_label->set_text(
            app::tr("{prefix}{kind} \xC2\xB7 HDR \xE2\x86\x92 {target} \xC2\xB7 display HDR state unavailable",
                    {{"prefix", prefix}, {"kind", qt_text(*kind)}, {"target", target}}));
    }
}

// ------------------------------------------------------------------ Still decoding


}  // namespace vml::app
