#include "frame_compare_panel.h"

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
#include "native_pool.h"
#endif
#include "video_surround.h"
#include "widgets.h"
#include "window_helpers.h"
#include "vml/app_log.h"
#include "vml/crop_detect.h"
#include "vml/film_grain_scoring.h"
#include "vml/metrics.h"
#include "vml/number_format.h"
#include "vml/python_text.h"
#include "vml/time_format.h"

// Use app::tr() explicitly because inside a Q_OBJECT class, bare tr() resolves to Qt's QObject::tr().
namespace vml::app {

namespace {

// Shown whenever there is no pair to inspect. Does not ask for a run because
// frames can be compared before any metrics are calculated.
const char* const nothing_to_compare = N_("Select a source video and add a test video to compare their frames.");

// Still-frame cache caps: at most this many frames, and while holding more than
// two frames, at most this many bytes.
constexpr std::size_t cache_limit = 12;
constexpr qsizetype cache_byte_limit = 192LL * 1024 * 1024;

// How long the tab can remain hidden before hideEvent releases all held
// resources (decoders, frames, presenter, audio, cached stills, and the GPU
// device). When shown again, playback resumes from the same frame and the
// device is recreated off the UI thread (pre-warmed on hover via prepare_playback).
constexpr int release_after_ms = 30'000;
#ifdef VML_NATIVE_PLAYBACK
// Retry interval when NativePool::unload() defers releasing the GPU device
// because a background load or teardown is still using it.
constexpr int retry_unload_ms = 2'000;
#endif

// Logs tab hide/show transitions with elapsed hidden duration so reloads after
// release_after_ms can be distinguished from other reloads.
void log_off_screen(const std::string& what, std::optional<qint64> off_screen_ms = std::nullopt) {
    std::string line = "Video Compare: " + what;
    if (off_screen_ms) {
        line += " (off screen " + QString::number(static_cast<double>(*off_screen_ms) / 1000.0, 'f', 1).toStdString() +
                " s)";
    }
    app_log::write(app_log::Level::info, "vml.playback", line);
}

// Crop mode for a pair: source_only when the test video preserves its full
// frame (test_full_frame), otherwise automatic.
CropMode crop_mode(bool test_full_frame) { return test_full_frame ? CropMode::source_only : CropMode::automatic; }

// Resolves the compared crop boxes from each file's detected black bars.
// Pass ffmpeg (on a worker thread) when crops_need_pictures() is true; omit it
// to compute from geometry alone.
DetectedCrops compared_crops(const VideoInfo& source, const VideoInfo& distorted, const DetectedCrops& files,
                             bool test_full_frame, const std::string* ffmpeg = nullptr,
                             const CancelToken* cancel = nullptr) {
    const auto [source_crop, distorted_crop] =
        crops_of_files(crop_mode(test_full_frame), source, distorted, files.source, files.distorted, ffmpeg, cancel);
    return {source_crop, distorted_crop};
}

// Matches a key event against an action's base key (ignoring modifiers, since
// key-release events may carry different modifiers than the press).
bool same_key(const QKeyEvent& key, std::string_view id) {
    for (const QKeySequence& keys : keys_for(id)) {
        if (keys[0].key() == key.key()) {
            return true;
        }
    }
    return false;
}

// Forwards application-wide key press/release events to a callback that returns
// true when the event is consumed.
class KeyWatch : public QObject {
public:
    KeyWatch(std::function<bool(QObject*, QKeyEvent&)> on_key, QObject* parent)
        : QObject(parent), on_key_(std::move(on_key)) {}

    bool eventFilter(QObject* watched, QEvent* event) override {
        const QEvent::Type type = event->type();
        return (type == QEvent::KeyPress || type == QEvent::KeyRelease) &&
               on_key_(watched, *static_cast<QKeyEvent*>(event));
    }

private:
    std::function<bool(QObject*, QKeyEvent&)> on_key_;
};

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
    : QWidget(parent),
      zoom_(zoom),
      drag_(
          *this,
          [this] {
              return !image_.isNull() &&
                     zoom_.can_drag({width(), height()}, {image_.width(), image_.height()}, devicePixelRatioF());
          },
          [this](QPointF moved) {
              if (!image_.isNull() && zoom_.drag(moved.x(), moved.y(), {width(), height()},
                                                 {image_.width(), image_.height()}, devicePixelRatioF())) {
                  update();
              }
          }) {
    setFocusPolicy(Qt::StrongFocus);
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
    drag_.refresh_cursor();
    update();
}

void FrameView::resizeEvent(QResizeEvent* event) {
    if (screen_text_->isVisibleTo(this)) {
        fit_screen_text();
    }
    QWidget::resizeEvent(event);
    drag_.refresh_cursor();
}

void FrameView::mousePressEvent(QMouseEvent* event) {
    // Take keyboard focus for compare shortcuts, and begin panning if zoomed in.
    setFocus(Qt::MouseFocusReason);
    if (!drag_.press(event)) {
        QWidget::mousePressEvent(event);
    }
}

void FrameView::mouseMoveEvent(QMouseEvent* event) {
    if (!drag_.move(event)) {
        QWidget::mouseMoveEvent(event);
    }
}

void FrameView::mouseReleaseEvent(QMouseEvent* event) {
    if (!drag_.release(event)) {
        QWidget::mouseReleaseEvent(event);
    }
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
    painter.setPen(QColor("#444"));
    painter.drawRect(rect().adjusted(0, 0, -1, -1));
}

// ------------------------------------------------------------------ Background tasks

namespace {

// Detects black bars for a single file, or returns nullopt if none/unreadable.
std::optional<CropBox> detect_bars(const std::string& ffmpeg, const VideoInfo& info, const CancelToken& cancel) {
    try {
        return detect_crop(ffmpeg, info, cancel, std::nullopt, "");  // No scaler needed: never scaled_to here.
    } catch (const Cancelled&) {
        throw;
    } catch (const std::exception&) {
        // Keep the preview usable when a file has no steady bars or cannot be sampled.
        return std::nullopt;
    }
}

// Returns true when focus is in an editable text, spin, or combo widget that
// should keep typing and cursor-navigation keys.
bool takes_typing(const QWidget* focus) {
    return qobject_cast<const QLineEdit*>(focus) != nullptr ||
           qobject_cast<const QAbstractSpinBox*>(focus) != nullptr ||
           qobject_cast<const QComboBox*>(focus) != nullptr;
}

// Returns true when a key pressed in a seek box begins editing its text.
// Excludes value-stepping keys (Up/Down/PageUp/PageDown, which seek
// immediately) and standalone modifier/lock keys (e.g. Windows SendKeys
// toggling Num Lock around typed input).
bool edits_box(const QKeyEvent& key) {
    const int pressed = key.key();
    const bool steps = pressed == Qt::Key_Up || pressed == Qt::Key_Down || pressed == Qt::Key_PageUp ||
                       pressed == Qt::Key_PageDown;
    const bool alone = (pressed >= Qt::Key_Shift && pressed <= Qt::Key_ScrollLock) || pressed == Qt::Key_AltGr;
    return !steps && !alone;
}

// Stable identifier for an entry across score updates: its row key, or its
// comparison identity if it has no row.
const std::string& row_key(const FrameComparisonEntry& entry) { return entry.row.empty() ? entry.identity : entry.row; }

}  // namespace

void FrameComparePanel::extract_frames(const FrameExtractJob& job, FrameComparePanel* panel,
                                       const BackgroundTasks::Post& post, const CancelToken& cancel) {
    for (const FrameSide side : job.sides) {
        if (cancel.cancelled()) {
            return;
        }
        std::string png;
        try {
            png = extract_frame_png(job.ffmpeg, job.comparison, side, job.frame, cancel, job.colors);
        } catch (const Cancelled&) {
            return;
        } catch (const std::exception& error) {
            if (!cancel.cancelled()) {
                post([panel, generation = job.generation, side, error = QString::fromUtf8(error.what())] {
                    panel->on_frame_failed(generation, static_cast<int>(side), error);
                });
            }
            continue;
        }
        if (!cancel.cancelled()) {
            // Decode PNG on the worker thread so a 4K frame does not stall the UI thread (~64-104 ms).
            // Produces a null QImage if the bytes are unreadable.
            QImage image =
                QImage::fromData(reinterpret_cast<const uchar*>(png.data()), static_cast<int>(png.size()), "PNG");
            post([panel, generation = job.generation, side, image = std::move(image)] {
                panel->on_frame_ready(generation, static_cast<int>(side), image);
            });
        }
    }
}

void FrameComparePanel::detect_crops(const PairKey& key, const CropDetectJob& job, FrameComparePanel* panel,
                                     const BackgroundTasks::Post& post, const CancelToken& cancel) {
    try {
        const bool same_file = job.distorted.path == job.source.path;
        DetectedCrops crops;
        if (!job.known_source && !job.known_distorted && !same_file) {
            // Detect both files concurrently to cut wait time roughly in half.
            std::future<std::optional<CropBox>> distorted =
                std::async(std::launch::async, [&] { return detect_bars(job.ffmpeg, job.distorted, cancel); });
            crops.source = detect_bars(job.ffmpeg, job.source, cancel);
            crops.distorted = distorted.get();
        } else {
            crops.source = job.known_source ? *job.known_source : detect_bars(job.ffmpeg, job.source, cancel);
            crops.distorted = same_file             ? crops.source
                              : job.known_distorted ? *job.known_distorted
                                                    : detect_bars(job.ffmpeg, job.distorted, cancel);
        }
        DetectedCrops compared =
            compared_crops(job.source, job.distorted, crops, job.test_full_frame, &job.ffmpeg, &cancel);
        if (!cancel.cancelled()) {
            post([panel, key, source = job.source, distorted = job.distorted, crops, compared = std::move(compared)] {
                panel->on_auto_crop_ready(key, source, distorted, crops, compared);
            });
        }
    } catch (const Cancelled&) {
    }
}

// ------------------------------------------------------------------ Panel construction

FrameComparePanel::FrameComparePanel(PreviewColorMode color_mode, int decoded_videos, TaskPool& pool, Host& host,
                                     QWidget* parent)
    : QWidget(parent), pool_(pool), host_(host), decoded_videos_(std::max(1, decoded_videos)), color_mode_(color_mode) {
    // Keep the frame readout scores in the user's chosen metric order.
    connect(&metric_order_signal(), &MetricOrderSignal::changed, this, [this] { update_frame_line(); });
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
    zoom_combo->setToolTip(app::tr("Fit to window, or a zoom you choose: at 100% one pixel of the video is one pixel "
                                   "of the screen. Drag a zoomed frame to move it."));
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
        combo->setMinimumWidth(std::min(full, 170));
        combo->view()->setMinimumWidth(full);
    }
    color_row->addWidget(color_status_label, 1);
    color_row->addWidget(theme::separator());
    advanced_info_button = new QPushButton(app::tr("Advanced info"));
    advanced_info_button->setToolTip(app::tr("Playback's details: how each video is decoded and shown, and its "
                                             "sound. Selectable and copyable."));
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
               app::tr("Cropped and scaled as they are compared, HDR mapped to SDR, decoded as Video Compare's still "
                       "frames are.");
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
        native->setToolTip(app::tr("Each frame at its video's own size, its black bars cropped as compared, not "
                                   "scaled to the other's."));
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
    timestamp_edit->setMaximumWidth(120);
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
    // Show shortcut key in tooltips for play and frame-step buttons.
    for (const auto& [button, id] : {std::pair<QAbstractButton*, const char*>{play_button, "play_pause"},
                                     std::pair<QAbstractButton*, const char*>{previous_frame_button, "previous_frame"},
                                     std::pair<QAbstractButton*, const char*>{next_frame_button, "next_frame"}}) {
        const std::vector<QKeySequence> keys = keys_for(id);
        show_shortcut_in_tip(button, keys.empty() ? QKeySequence() : keys.front(), !keys.empty());
    }
    set_tip_before_shortcut(previous_video_button, action_text("previous_video"));
    set_tip_before_shortcut(next_video_button, action_text("next_video"));
    for (const auto& [button, id] : {std::pair{previous_video_button, "previous_video"}, std::pair{next_video_button, "next_video"}}) {
        const std::vector<QKeySequence> keys = keys_for(id);
        if (!keys.empty()) {
            show_shortcut_in_tip(button, keys.front());
        }
    }
    // Append shortcut keys to the worst-frame stepper and mode toggle tooltips.
    for (const auto& [button, id] :
         {std::pair{previous_worst_button, "previous_worst"}, std::pair{next_worst_button, "next_worst"},
          std::pair{worst_frames_choice, "worst_or_segments"}, std::pair{weak_segments_choice, "worst_or_segments"}}) {
        const std::vector<QKeySequence> keys = keys_for(id);
        show_shortcut_in_tip(button, keys.empty() ? QKeySequence() : keys.front(), !keys.empty());
    }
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
            user_paused_ = true;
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
        cache_.clear();
        if (!viewer->image().isNull()) {
            viewer->set_message(QString());
        }
        release_stage_ = ReleaseStage::device;
    }
#ifdef VML_NATIVE_PLAYBACK
    // Unload the shared GPU device once decoders and presenter have released it.
    if (!NativePool::unload()) {
        release_timer_->start(retry_unload_ms);
    }
#endif
}

FrameComparePanel::~FrameComparePanel() {
    cancel();
    if (video_view != nullptr) {
        for (QThread* worker : video_view->live_workers()) {
            worker->wait();
        }
    }
}

// ------------------------------------------------------------------ Window API

void FrameComparePanel::set_runs(std::vector<FrameComparisonEntry> entries) {
    const FrameComparisonEntry* old_entry = current_entry();
    const std::optional<std::string> old_identity =
        old_entry != nullptr ? std::optional(old_entry->identity) : std::nullopt;
    const std::optional<std::string> old_row =
        old_entry != nullptr && !old_entry->row.empty() ? std::optional(old_entry->row) : std::nullopt;
    const std::optional<FrameComparison> old_comparison =
        old_entry != nullptr ? std::optional(old_entry->comparison) : std::nullopt;
    // Match the previously selected entry by row key (preserving selection across score updates).
    const auto was_shown = [&](const FrameComparisonEntry& entry) {
        return old_row ? entry.row == *old_row : old_identity && entry.identity == *old_identity;
    };
    entries_.clear();
    for (const FrameComparisonEntry& entry : entries) {
        entries_.push_back(apply_auto_crop(entry));
    }
    ++generation_;
    cancel_frame_extracts();
    // Clear previous frame-extraction errors so files that returned are retried.
    errors_.clear();

    std::size_t current = 0;
    for (std::size_t index = 0; index < entries_.size(); ++index) {
        if (was_shown(entries_[index])) {
            current = index;
            break;
        }
    }
    current_index_ = entries_.empty() ? 0 : std::min(current, entries_.size() - 1);
    if (entries_.empty() || !was_shown(entries_[current_index_])) {
        say_unplayable({});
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
            const FrameComparisonEntry* shown = current_entry();
            if (!was_shown(*shown) || !VideoCompareView::plays_alike(*old_comparison, shown->comparison)) {
                load_current_video();
            }
        } else {
            show_or_request();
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
    return shortest.value_or(1) - 1;
}

void FrameComparePanel::apply_last_frame() {
    const long long maximum = tab_last_frame(current_entry());
    frame_ = std::min(frame_, maximum);
    // Clamp the loop center too so the loop row never references a frame past the end.
    loop_centre_ = std::min(loop_centre_, maximum);
    set_ranges(maximum);
    sync_seek_widgets();  // Frame may have been clamped to the shorter video's end.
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
        loop_centre_ = frame_;
        loop_jump_pending_ = false;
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
    current_index_ = index;
    {
        const QSignalBlocker blocker(video_combo);
        video_combo->setCurrentIndex(static_cast<int>(index));
    }
    // Set the target frame before loading so stills/playback start there directly.
    frame_ = frame;
    loop_centre_ = frame;
    loop_jump_pending_ = false;
    refresh_loop_text();
    sync_seek_widgets();
    if (on_screen_) {
        show_chosen_video();
    } else {
        say_unplayable({});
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
    current_index_ = static_cast<std::size_t>((next + count) % count);
    {
        const QSignalBlocker blocker(video_combo);
        video_combo->setCurrentIndex(static_cast<int>(current_index_));
    }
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
    (void)NativePool::load();  // Reuses any in-progress load.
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
    cancel_crop_detections();
    if (still_save_) {
        still_save_->cancel();
    }
    if (video_view != nullptr) {
        video_view->clear();
    }
}

// ------------------------------------------------------------------ Lifecycle

void FrameComparePanel::showEvent(QShowEvent* event) {
    // Install window-level event filters, refresh display HDR state, and load the current pair.
    QWidget::showEvent(event);
    on_screen_ = true;
    release_timer_->stop();
    if (off_screen_since_.isValid()) {
        log_off_screen(videos_released_ ? "shown again; its videos load again" : "shown again; its videos were kept",
                       off_screen_since_.elapsed());
        off_screen_since_.invalidate();
    }
    if (!window_filters_installed_) {
        QWidget* top = window();
        top->installEventFilter(this);
        for (QWidget* child : top->findChildren<QWidget*>()) {
            child->installEventFilter(this);
        }
        window_filters_installed_ = true;
    }
    display_retried_ = false;
    refresh_display_hdr();
    apply_last_frame();  // Re-check file availability now that the tab is visible.
    update_worst_row();  // Re-clamp worst-frame stops to the updated range.
    if (!entries_.empty()) {
        if (is_video_mode()) {
            load_current_video();
        } else {
            show_or_request();
        }
    }
    // Defer focus until after the tab switch completes; keep existing focus on spontaneous restores (e.g. taskbar).
    if (!event->spontaneous()) {
        QTimer::singleShot(0, this, [this] { focus_controls(); });
    }
}

void FrameComparePanel::focus_controls() {
    // Move focus to Play (or "- Frame" in still mode) when entering the tab,
    // without stealing focus that sits outside this tab (e.g. on the tab bar).
    QWidget* focus = window()->focusWidget();
    if (!isVisible() || (focus != nullptr && !isAncestorOf(focus))) {
        return;
    }
    for (QWidget* control : {static_cast<QWidget*>(play_button), static_cast<QWidget*>(previous_frame_button)}) {
        if (control->isEnabled()) {
            control->setFocus(Qt::OtherFocusReason);
            return;
        }
    }
}

void FrameComparePanel::give_back_focus_after_choice() {
    // Defer until after the combo popup closes and returns focus to the combo box.
    if (!keyboard::focus_visible()) {
        QTimer::singleShot(0, this, [this] { focus_controls(); });
    }
}

void FrameComparePanel::hideEvent(QHideEvent* event) {
    // Stop background workers, pause playback, and schedule resource release if hidden for long.
    seek_timer_->stop();
    display_timer_->stop();
    missing_timer_->stop();
    // Cancel any pending single-click gesture so it does not fire after leaving the tab.
    click_timer_.stop();
    click_from_.reset();
    source_shown_by_click_ = false;
    display_retried_ = false;
    ++generation_;
    cancel_frame_extracts();
    cancel_crop_detections();
    // Mark off-screen before pausing so a Loop-enabled pause at the final frame
    // does not trigger restart_loop_at_end() on a hidden tab.
    on_screen_ = false;
    if (video_view != nullptr) {
        video_view->set_playing(false);
    }
    videos_released_ = false;
    if (is_video_mode() && video_view != nullptr) {
        off_screen_since_.start();
        const std::string release_note =
            "; its videos are let go of after " + std::to_string(release_after_ms / 1000) + " s off screen";
        log_off_screen((event->spontaneous() ? "hidden with the window" : "left") + release_note);
    } else {
        off_screen_since_.invalidate();
    }
    release_stage_ = ReleaseStage::everything;
    release_timer_->start(release_after_ms);
    showing_source_ = false;
    if (source_hold_watch_ != nullptr) {
        QApplication::instance()->removeEventFilter(source_hold_watch_);
    }
    update_labels();
    QWidget::hideEvent(event);
}

bool FrameComparePanel::eventFilter(QObject* watched, QEvent* event) {
    // Intercepts window-wide compare shortcuts, video mouse gestures, combo popup
    // dismissals, and window display moves.
    const QEvent::Type type = event->type();
    if (type == QEvent::ChildAdded && watched == video_view) {
        // Attach the filter to native playback surfaces created dynamically after startup.
        if (QObject* child = static_cast<QChildEvent*>(event)->child(); child->isWidgetType()) {
            child->installEventFilter(this);
        }
    }
    if (!isVisible()) {
        return QWidget::eventFilter(watched, event);
    }
    // Track active text editing in Frame and Timestamp boxes (from first edit key
    // or text click until Enter or focus loss) so playback sync does not overwrite
    // what the user is typing.
    if (watched == frame_spin || watched == frame_spin_edit_ || watched == timestamp_edit) {
        bool& typing = watched == timestamp_edit ? time_typing_ : frame_typing_;
        if ((type == QEvent::KeyPress && edits_box(*static_cast<QKeyEvent*>(event))) ||
            (type == QEvent::MouseButtonPress && watched != frame_spin)) {
            typing = true;
        } else if (type == QEvent::FocusOut) {
            typing = false;
        }
    }
    if (type == QEvent::Hide) {
        // Combo popup closed (with or without a selection, e.g. Esc or outside click).
        if (const auto* list = qobject_cast<QWidget*>(watched);
            list != nullptr && list->isWindow() && qobject_cast<QComboBox*>(list->parentWidget()) != nullptr) {
            give_back_focus_after_choice();
        }
    }
    if (watched == window() && (type == QEvent::Move || type == QEvent::ScreenChangeInternal)) {
        // Re-check display HDR state once the window finishes moving.
        display_timer_->start();
    }
    if (on_video_mouse(watched, event)) {
        return true;
    }
    // Only intercept key events belonging to the main window (not child popups,
    // menus, or dialogs). Key releases for show_source over a popup are handled
    // by watch_source_hold().
    const auto* watched_widget = qobject_cast<QWidget*>(watched);
    const bool in_window = watched_widget == nullptr || watched_widget->window() == window();
    const bool key_event = (type == QEvent::KeyPress || type == QEvent::KeyRelease) && in_window;
    const auto* key = key_event ? static_cast<QKeyEvent*>(event) : nullptr;
    if (key != nullptr) {
        if (std::optional<bool> taken = on_compare_key(*key)) {
            return *taken ? true : QWidget::eventFilter(watched, event);
        }
    }
    // Clear hold-to-show-source if the panel or window hides/deactivates (ignore child hides).
    if ((type == QEvent::WindowDeactivate || (type == QEvent::Hide && (watched == this || watched == window()))) &&
        showing_source_) {
        showing_source_ = false;
        update_labels();
        show_or_request();
    }
    return QWidget::eventFilter(watched, event);
}

void FrameComparePanel::watch_source_hold() {
    // Temporarily filter application-wide key events while show_source is held so
    // key repeats/releases directed at a popup (combo list, menu, Advanced info)
    // still end the hold cleanly instead of typing into the popup.
    if (source_hold_watch_ == nullptr) {
        source_hold_watch_ = new KeyWatch(
            [this](QObject* watched, QKeyEvent& key) {
                if (!showing_source_) {
                    QApplication::instance()->removeEventFilter(source_hold_watch_);
                    return false;
                }
                const auto* widget = qobject_cast<QWidget*>(watched);
                if (widget == nullptr || widget->window() == window() || !same_key(key, "show_source")) {
                    return false;  // Main-window keys are handled by eventFilter().
                }
                if (key.type() == QEvent::KeyRelease && !key.isAutoRepeat()) {
                    showing_source_ = false;
                    update_labels();
                    show_or_request();
                }
                return true;
            },
            this);
    }
    QApplication::instance()->installEventFilter(source_hold_watch_);
}

std::optional<bool> FrameComparePanel::on_compare_key(const QKeyEvent& key) {
    // Dispatches configured Video Compare shortcuts (key_bindings.h).
    // Returns true if consumed, false if deferred to the focused widget, or
    // nullopt if the key does not match any compare action.
    const QEvent::Type type = key.type();
    // Editable boxes keep their keys (including show_source), except a release
    // still ends an active show_source hold regardless of current focus.
    QWidget* focus = QApplication::focusWidget();
    const bool typing = takes_typing(focus);
    if ((type == QEvent::KeyPress && matches(key, "show_source") && !typing) ||
        (type == QEvent::KeyRelease && same_key(key, "show_source") && (showing_source_ || !typing))) {
        if (!key.isAutoRepeat()) {
            showing_source_ = type == QEvent::KeyPress;
            if (showing_source_) {
                watch_source_hold();
            }
            update_labels();
            show_or_request();
        }
        return true;
    }
    if (type != QEvent::KeyPress) {
        return std::nullopt;
    }
    // Let QTabBar and TabPills handle their own navigation keys when focused.
    const bool tab_bar_key = (qobject_cast<QTabBar*>(focus) != nullptr || qobject_cast<TabPills*>(focus) != nullptr) &&
                             (key.modifiers() & ~Qt::KeypadModifier) == Qt::NoModifier &&
                             (key.key() == Qt::Key_Left || key.key() == Qt::Key_Right || key.key() == Qt::Key_Home ||
                              key.key() == Qt::Key_End);
    if (matches(key, "play_pause")) {
        // When a button/checkbox was reached via keyboard (focus ring visible),
        // let Space activate it; mouse-focused buttons leave Space to play/pause.
        const bool focus_takes_space = key.key() == Qt::Key_Space && keyboard::focus_visible() &&
                                       qobject_cast<QAbstractButton*>(focus) != nullptr;
        if (typing || focus_takes_space) {
            return false;
        }
        if (!key.isAutoRepeat()) {
            run_compare_action("play_pause");
        }
        return true;
    }
    for (const KeyAction& action : key_actions()) {
        const std::string_view id = action.id;
        // Skip actions from other groups and the two handled above.
        if (action.group != KeyGroup::video_compare || id == "show_source" || id == "play_pause" || !matches(key, id)) {
            continue;
        }
        // Only handle worst-frame shortcuts when the worst-frame row is visible.
        const bool worst = id.ends_with("_worst") || id == "worst_or_segments";
        if (worst && worst_row_->isHidden()) {
            return std::nullopt;
        }
        // Allow previous/next worst-frame keys (PageUp/PageDown by default) even
        // when a closed QComboBox has focus, so jumping from Worst Frames does
        // not accidentally cycle the video combo instead of stepping worst frames.
        const bool steps = id.ends_with("_worst");
        const bool combo = qobject_cast<QComboBox*>(focus) != nullptr;
        const bool kept_by_focus = steps ? typing && !combo : typing;
        if (kept_by_focus || tab_bar_key || qobject_cast<QSlider*>(focus) != nullptr) {
            return false;
        }
        // Allow auto-repeat for single-frame steps, but not for video or worst-frame switches.
        if (!key.isAutoRepeat() || id.ends_with("_frame")) {
            run_compare_action(id);
        }
        return true;
    }
    return std::nullopt;
}

void FrameComparePanel::run_compare_action(std::string_view id) {
    // Executes a Video Compare keyboard or mouse action (key_bindings.h).
    if (id == "play_pause") {
        on_play_clicked();
    } else if (id == "show_source") {
        showing_source_ = !showing_source_;  // Toggle mode for non-held gestures.
        update_labels();
        show_or_request();
    } else if (id == "previous_video" || id == "next_video") {
        cycle_distorted(id == "previous_video" ? -1 : 1);
    } else if (id == "previous_frame" || id == "next_frame") {
        set_frame(frame_ + (id == "previous_frame" ? -1 : 1));
    } else if (id == "previous_worst" || id == "next_worst") {
        if (!worst_row_->isHidden()) {  // Only active when a scored pair is shown.
            step_worst(id == "previous_worst" ? -1 : 1);
        }
    } else if (id == "worst_or_segments") {
        if (!worst_row_->isHidden()) {
            set_segments_stepped(!segments_stepped());
        }
    } else if (id == "zoom_fit") {
        apply_zoom(std::nullopt);
    } else if (id == "zoom_100") {
        apply_zoom(1.0);
    } else if (id == "zoom_toggle") {
        apply_zoom(zoom_.factor ? std::nullopt : std::optional(1.0));
    } else if (id == "zoom_in") {
        // Step up from the current zoom (treating fit-to-window as 100%).
        const double now = zoom_.factor.value_or(1.0);
        const auto next = std::find_if(zoom_steps.begin(), zoom_steps.end(), [now](double step) { return step > now; });
        apply_zoom(next != zoom_steps.end() ? *next : zoom_steps.back());
    } else if (id == "zoom_out") {
        const double now = zoom_.factor.value_or(1.0);
        const auto next =
            std::find_if(zoom_steps.rbegin(), zoom_steps.rend(), [now](double step) { return step < now; });
        apply_zoom(next != zoom_steps.rend() ? *next : zoom_steps.front());
    }
}

void FrameComparePanel::on_video_click() {
    // Delay single-click actions until the double-click interval elapses so a
    // double-click does not also trigger single-click. Exceptions that run
    // immediately: no double-click action is bound, play_pause (never combined
    // with double-click per mouse_bindings_without_clash), and show_source
    // (which a double-click cleanly undoes before running its own action).
    const std::string action = action_for_gesture("click");
    if (action.empty()) {
        return;
    }
    if (action_for_gesture("double_click").empty() || action == "play_pause") {
        run_compare_action(action);
    } else if (action == "show_source") {
        run_compare_action(action);
        source_shown_by_click_ = true;
    } else {
        click_timer_.start(QApplication::doubleClickInterval());
    }
}

bool FrameComparePanel::on_video_mouse(QObject* watched, QEvent* event) {
    // Handles configured mouse gestures on the still viewer and playback surfaces.
    // A click requires press+release within startDragDistance so panning a zoomed
    // frame does not trigger click actions. Returns true if the event is consumed.
    // Check event type first since this filter sees every event on all watched widgets.
    const QEvent::Type type = event->type();
    if (type != QEvent::MouseButtonPress && type != QEvent::MouseButtonRelease &&
        type != QEvent::MouseButtonDblClick && type != QEvent::Wheel) {
        return false;
    }
    // Still viewer, FFmpeg playback surface, or native playback host widget.
    if (!watched->inherits("vml::app::FrameView") && !watched->inherits("vml::app::StreamSurface") &&
        !watched->inherits("vml::app::PairedFrameWidget")) {
        return false;
    }
    const auto run = [this](const char* gesture) {
        const std::string action = action_for_gesture(gesture);
        if (!action.empty()) {
            run_compare_action(action);
        }
        return !action.empty();
    };
    const auto show_source_while = [this](bool down) {
        showing_source_ = down;
        update_labels();
        show_or_request();
    };
    switch (type) {
    case QEvent::MouseButtonPress: {
        const auto* mouse = static_cast<QMouseEvent*>(event);
        if (mouse->button() == Qt::LeftButton) {
            click_from_ = mouse->globalPosition().toPoint();
            return false;  // Let FrameDrag handle panning too.
        }
        if (mouse->button() == Qt::MiddleButton) {
            if (action_for_gesture("middle") == "show_source") {  // Hold while middle button is down.
                show_source_while(true);
                return true;
            }
            return run("middle");
        }
        if (mouse->button() == Qt::BackButton || mouse->button() == Qt::ForwardButton) {
            return run(mouse->button() == Qt::BackButton ? "back" : "forward");
        }
        return false;
    }
    case QEvent::MouseButtonRelease: {
        const auto* mouse = static_cast<QMouseEvent*>(event);
        if (mouse->button() == Qt::MiddleButton && action_for_gesture("middle") == "show_source") {
            show_source_while(false);
            return true;
        }
        if (mouse->button() == Qt::LeftButton) {
            source_shown_by_click_ = false;  // Clear on drag release too.
            if (click_from_ && (mouse->globalPosition().toPoint() - *click_from_).manhattanLength() <=
                                   QApplication::startDragDistance()) {
                on_video_click();
            }
        }
        click_from_.reset();
        return false;
    }
    case QEvent::MouseButtonDblClick:
        if (const auto* mouse = static_cast<QMouseEvent*>(event); mouse->button() == Qt::LeftButton) {
            if (action_for_gesture("double_click").empty()) {
                // No double-click action: treat as the press of a second single click
                // (Qt omits MouseButtonPress for the second click of a double-click).
                click_from_ = mouse->globalPosition().toPoint();
                return false;
            }
            click_timer_.stop();  // Suppress pending single-click action.
            click_from_.reset();
            if (source_shown_by_click_) {
                run_compare_action("show_source");  // Undo the immediate first-click toggle.
                source_shown_by_click_ = false;
            }
            return run("double_click");
        }
        return false;
    case QEvent::Wheel: {
        // Trigger once per wheel notch; small touchpad deltas accumulate and
        // post-lift momentum is ignored by WheelNotches.
        const auto* wheel = static_cast<QWheelEvent*>(event);
        const int delta = wheel->angleDelta().y();
        if (delta == 0) {
            return false;
        }
        const bool ctrl = wheel->modifiers().testFlag(Qt::ControlModifier);
        const char* const up = ctrl ? "ctrl_wheel_up" : "wheel_up";
        const char* const down = ctrl ? "ctrl_wheel_down" : "wheel_down";
        if (action_for_gesture(delta > 0 ? up : down).empty()) {
            return false;
        }
        const int notches = wheel_notches_.add(*wheel);
        for (int notch = 0; notch < std::abs(notches); ++notch) {
            run(notches > 0 ? up : down);
        }
        return true;  // Consume partial notches too so the bound wheel does not scroll elsewhere.
    }
    default:
        return false;
    }
}

// ------------------------------------------------------------------ Playback

bool FrameComparePanel::is_video_mode() const {
    // Use playback mode whenever the pair is playable (even when paused); fall
    // back to still frames for resolution tests, missing files, and raw streams.
    const FrameComparisonEntry* entry = current_entry();
    return entry != nullptr && VideoCompareView::can_play(entry->comparison, found_).first;
}

VideoCompareView& FrameComparePanel::ensure_video_view() {
    // Lazily created on the first playable pair.
    if (video_view != nullptr) {
        return *video_view;
    }
    auto* view = new VideoCompareView([this] { return host_.ffmpeg(); }, zoom_);
    view->set_found(found_);
    view->set_decoded_videos(decoded_videos_);
    connect(view, &VideoCompareView::position_changed, this, [this](int position) { on_video_position_changed(position); });
    connect(view, &VideoCompareView::playing_changed, this, [this](bool playing) { on_video_playing_changed(playing); });
    connect(view, &VideoCompareView::status_changed, this,
            [this](const PlaybackStatus& status) { on_video_status_changed(status); });
    view->set_audio_enabled(audio_checkbox->isChecked());
    content_stack_->addWidget(view);
    // Place the lazily created view in the tab order right after viewer, above the controls.
    QWidget::setTabOrder(viewer, view);
    // Forward shortcuts and mouse gestures from the view and its children.
    view->installEventFilter(this);
    for (QWidget* child : view->findChildren<QWidget*>()) {
        child->installEventFilter(this);
    }
    video_view = view;
    return *view;
}

void FrameComparePanel::load_current_video(std::optional<bool> playing) {
    // Loads the current pair into VideoCompareView, preserving play/pause unless specified.
    const FrameComparisonEntry* entry = current_entry();
    if (entry == nullptr) {
        if (video_view != nullptr) {
            video_view->clear();
        }
        return;
    }
    VideoCompareView& view = ensure_video_view();
    say_unplayable({});  // Clear any prior unplayable message (e.g. file returned).
    // Apply cached black-bar crops if already detected.
    ensure_auto_crop(entry);
    entry = current_entry();
    seek_timer_->stop();
    cancel_frame_extracts();
    content_stack_->setCurrentWidget(&view);
    const bool play = playing.value_or(view.is_playing() || view.playback_requested());
    const double fps = entry->comparison.fps;
    const int position_ms = fps > 0 ? static_cast<int>(std::nearbyint(static_cast<double>(frame_) / fps * 1000)) : 0;
    std::vector<FrameComparison> series;
    played_rows_.clear();
    for (const FrameComparisonEntry& item : entries_) {
        if (VideoCompareView::can_play(item.comparison, found_).first) {
            series.push_back(item.comparison);
            played_rows_.push_back(row_key(item));
        }
    }
    if (!view.load(entry->comparison, position_ms, play, color_settings(), series,
                   source_resolution_combo->currentData().toBool())) {
        play_button->set_playing(false);
    } else if (!play && fps > 0 && std::abs(view.position() - position_ms) * fps > 500) {
        // Re-sync position if frame_ moved (> 0.5 frames) while viewing stills.
        view.set_position(position_ms);
    }
    view.show_source(showing_source_);
    update_enabled_state();
}

void FrameComparePanel::say_unplayable(const QString& why) {
    if (why == unplayable_) {
        return;
    }
    unplayable_ = why;
    if (advanced_info_panel_ != nullptr) {
        advanced_info_panel_->set_text(advanced_info_text());
    }
}

void FrameComparePanel::on_play_clicked() {
    const FrameComparisonEntry* entry = current_entry();
    if (entry == nullptr) {
        return;
    }
    VideoCompareView& view = ensure_video_view();
    if (const auto [available, reason] = VideoCompareView::can_play(entry->comparison, found_); !available) {
        say_unplayable(qt_text(reason));
        return;
    }
    const bool play = !view.playback_requested();
    // Log button press alongside current view state to diagnose ignored Play presses (issue #220).
    app_log::write(app_log::Level::info, "vml.playback",
                   std::string("Video Compare: ") + (play ? "Play" : "Pause") + " pressed (playing asked for: " +
                       (view.playback_requested() ? "yes" : "no") + ", playing: " +
                       (view.is_playing() ? "yes" : "no") + ", at frame " + std::to_string(frame_) + ")");
    user_paused_ = !play;
    if (play && loop_checkbox->isChecked() && frame_ == loop_centre_ && entry->comparison.fps > 0) {
        // Starting playback right on the loop center: jump to loop start first.
        loop_jump_to(loop_start(loop_centre_, loop_before_spin->value(), entry->comparison.fps));
    }
    view.set_playing(play);
}

void FrameComparePanel::on_video_position_changed(int position_ms) {
    // Sync seek widgets immediately when paused, or at 10 Hz while playing.
    const FrameComparisonEntry* entry = current_entry();
    if (entry == nullptr || !is_video_mode() || entry->comparison.fps <= 0) {
        return;
    }
    const auto frame = static_cast<long long>(std::nearbyint(position_ms / 1000.0 * entry->comparison.fps));
    follow_loop(frame);
    const long long bounded = std::clamp(frame, 0LL, static_cast<long long>(frame_spin->maximum()));
    if (bounded == frame_) {
        return;
    }
    frame_ = bounded;
    if (video_view != nullptr && video_view->is_playing()) {
        if (!position_timer_->isActive()) {
            position_timer_->start();
        }
        return;
    }
    show_video_position();
}

void FrameComparePanel::show_video_position() {
    // Update only the seek widgets and frame readout (header and color status do not change per frame).
    position_timer_->stop();
    syncing_video_position_ = true;
    sync_seek_widgets();
    update_frame_line();
    syncing_video_position_ = false;
}

void FrameComparePanel::on_video_playing_changed(bool playing) {
    play_button->set_playing(playing);
    // Keep the detailed status already set by VideoCompareView::playing_status;
    // flush any throttled position update immediately on pause.
    if (!playing && position_timer_->isActive()) {
        show_video_position();  // Show the exact paused frame immediately.
    } else if (is_video_mode()) {
        update_frame_line();
    }
    if (is_video_mode()) {
        update_color_status();
    }
    if (!playing) {
        restart_loop_at_end();
    }
}

void FrameComparePanel::on_video_status_changed(const PlaybackStatus& status) {
    // Full status goes to Advanced info; concise summary goes to the frame line.
    if (const auto* failed = std::get_if<playback::Failed>(&status); failed != nullptr && failed->video) {
        const std::optional<int> number = number_in_tab(*failed->video);
        if (!number) {
            return;  // Row was removed; keep the existing status.
        }
        playback_status_ = playback::Failed{number, failed->error};
    } else {
        playback_status_ = status;
    }
    if (advanced_info_panel_ != nullptr) {
        advanced_info_panel_->set_text(advanced_info_text());  // Live-update if open.
    }
    if (is_video_mode()) {
        update_color_status();
        // Refresh the frame line now so status changes (e.g. end-of-stream or decoder switch) appear immediately.
        update_frame_line();
    }
}

std::optional<int> FrameComparePanel::number_in_tab(int number) const {
    const auto played = static_cast<std::size_t>(number - 1);
    if (played >= played_rows_.size()) {
        return std::nullopt;
    }
    const auto found = std::ranges::find(entries_, played_rows_[played], row_key);
    return found != entries_.end() ? std::optional(static_cast<int>(found - entries_.begin()) + 1) : std::nullopt;
}

QString FrameComparePanel::advanced_info_text() const {
    if (!unplayable_.isEmpty()) {
        return tr_message(unplayable_);
    }
    return playback_status_ ? playback_details(*playback_status_).join(QLatin1Char('\n'))
                            : app::tr("Playback details will appear here when a video is loaded.");
}

void FrameComparePanel::open_advanced_info() {
    if (advanced_info_panel_ == nullptr) {
        advanced_info_panel_ = new TextPanel(app::tr("Advanced info"), this);
    }
    advanced_info_panel_->set_text(advanced_info_text());
    advanced_info_panel_->open_under(advanced_info_button);
}

QString FrameComparePanel::concise_playback_status() const {
    return playback_status_ ? playback_line(*playback_status_, audio_checkbox->isChecked()) : QString();
}

// ------------------------------------------------------------------ Controls

void FrameComparePanel::on_video_selected(int index) {
    if (index < 0 || static_cast<std::size_t>(index) >= entries_.size() ||
        static_cast<std::size_t>(index) == current_index_) {
        return;
    }
    current_index_ = static_cast<std::size_t>(index);
    show_chosen_video();
}

void FrameComparePanel::show_chosen_video() {
    ++generation_;
    say_unplayable({});
    apply_last_frame();  // Include the newly selected pair in the frame range.
    update_labels();
    update_enabled_state();  // Playable and still-only pairs enable different controls.
    if (is_video_mode()) {
        load_current_video();
    } else {
        show_or_request();
    }
}

void FrameComparePanel::on_zoom_chosen(int index) {
    const QVariant chosen = zoom_combo->itemData(index);
    apply_zoom(chosen.isValid() ? std::optional(chosen.toDouble()) : std::nullopt);
}

void FrameComparePanel::apply_zoom(std::optional<double> factor) {
    // Fit-to-window (nullopt) or fixed zoom factor centered on the viewport.
    const bool changed = factor != zoom_.factor;
    zoom_.factor = factor;
    show_zoom();
    if (changed) {
        viewer->zoom_changed();
        if (video_view != nullptr) {
            video_view->zoom_changed();
        }
    }
}

void FrameComparePanel::show_zoom() {
    int index = -1;
    for (int item = 0; item < zoom_combo->count(); ++item) {
        const QVariant listed = zoom_combo->itemData(item);
        if (zoom_.factor ? listed.isValid() && listed.toDouble() == *zoom_.factor : !listed.isValid()) {
            index = item;
            break;
        }
    }
    if (index >= 0) {  // Every valid zoom factor is present in zoom_steps.
        zoom_combo->setCurrentIndex(index);
    }
}

void FrameComparePanel::on_color_mode_changed(int index) {
    const PreviewColorMode mode = preview_color_mode_from(color_mode_combo->itemData(index).toString().toStdString());
    if (mode == color_mode_) {
        return;
    }
    color_mode_ = mode;
    ++generation_;
    cancel_frame_extracts();
    update_labels();
    emit color_mode_changed(qt_text(std::string(preview_color_mode_value(mode))));
    show_or_request();
}

void FrameComparePanel::on_timestamp_committed() {
    const FrameComparisonEntry* entry = current_entry();
    if (entry == nullptr) {
        return;
    }
    double seconds = 0;
    try {
        seconds = parse_timestamp(timestamp_edit->text());
    } catch (const std::invalid_argument& error) {
        theme::style(timestamp_edit, "border: 1px solid {error_border};");
        timestamp_edit->setToolTip(QString::fromUtf8(error.what()));
        timestamp_error_ = true;
        return;
    }
    clear_timestamp_error();
    time_typing_ = false;  // Committed: allow playback sync to update the field again.
    // Round half-to-even and clamp before casting to avoid overflow on huge timestamps.
    const double frame = std::nearbyint(seconds * entry->comparison.fps);
    set_frame(static_cast<long long>(std::min(frame, static_cast<double>(frame_spin->maximum()))));
}

void FrameComparePanel::set_ranges(long long maximum) {
    const QSignalBlocker spin_blocker(frame_spin);
    const QSignalBlocker slider_blocker(timeline);
    frame_spin->setRange(0, static_cast<int>(maximum));
    frame_spin->setValue(static_cast<int>(frame_));
    timeline->setRange(0, static_cast<int>(maximum));
    timeline->setValue(static_cast<int>(frame_));
}

void FrameComparePanel::sync_seek_widgets() {
    {
        const QSignalBlocker spin_blocker(frame_spin);
        const QSignalBlocker slider_blocker(timeline);
        if (!(frame_typing_ && frame_spin->hasFocus())) {
            frame_spin->setValue(static_cast<int>(frame_));
        }
        timeline->setValue(static_cast<int>(frame_));
    }
    if (time_typing_ && timestamp_edit->hasFocus()) {
        return;
    }
    const FrameComparisonEntry* entry = current_entry();
    const double seconds =
        entry != nullptr && entry->comparison.fps > 0 ? static_cast<double>(frame_) / entry->comparison.fps : 0;
    const QSignalBlocker blocker(timestamp_edit);
    timestamp_edit->setText(qt_text(format_hms(seconds, 3)));
    clear_timestamp_error();  // Displayed timestamp is now valid.
}

void FrameComparePanel::clear_timestamp_error() {
    // Guarded because sync_seek_widgets() runs on every playback tick and
    // calling theme::style() unconditionally would restyle the widget each time.
    if (timestamp_error_) {
        timestamp_error_ = false;
        theme::style(timestamp_edit, "");
        timestamp_edit->setToolTip(app::tr("Enter seconds, M:SS, or H:MM:SS.sss"));
    }
}

void FrameComparePanel::update_enabled_state() {
    const bool available = !entries_.empty();
    for (QWidget* widget : std::initializer_list<QWidget*>{video_combo, frame_spin, timestamp_edit, timeline,
                                                          previous_frame_button, next_frame_button}) {
        widget->setEnabled(available);
    }
    const bool several = entries_.size() > 1;
    previous_video_button->setEnabled(several);
    next_video_button->setEnabled(several);
    const bool playable = is_video_mode();
    play_button->setEnabled(available && playable);
    audio_checkbox->setEnabled(available && playable);
    loop_checkbox->setEnabled(available && playable);
    refresh_loop_frames();  // Recompute loop span at the current pair's frame rate.
    save_still_button->refresh();
    source_resolution_combo->setEnabled(playable);
    color_mode_combo->setEnabled(available);
}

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
    const bool grain_not_shown =
        !is_video_mode() && only_the_app_adds(effective_film_grain(shown)) && !still_from_the_app(shown);
    const QString note =
        grain_not_shown ? QString::fromUtf8(" \xC2\xB7 ") + app::tr("film grain not shown in stills") : QString();
    const QString dash = QString::fromUtf8(" \xE2\x80\x94 ");
    showing_label->set_text_or_shorter(side + dash + name + note, side + dash + shorter + note);
    update_worst_row();
    update_frame_line();
    update_color_status();
}

void FrameComparePanel::update_frame_line() {
    const FrameComparisonEntry* entry = current_entry();
    if (entry == nullptr) {
        return;
    }
    const FrameComparison& comparison = entry->comparison;
    const double seconds = comparison.fps > 0 ? static_cast<double>(frame_) / comparison.fps : 0;
    // Rich text so the active metric can be bolded; escape all other fields.
    QStringList parts{app::tr("Frame {frame:,}", {{"frame", frame_}}).toHtmlEscaped(),
                      qt_text(format_hms(seconds, 3)).toHtmlEscaped(), score_text(*entry)};
    if (is_video_mode()) {
        parts.append(concise_playback_status().toHtmlEscaped());
    }
    if (comparison.auto_crop_pending) {
        // Warn explicitly while auto-crop is pending so uncropped frames are not mistaken for cropped ones.
        parts.append((crop_detections_.contains(pair_key(*entry))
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
        const FrameMetricResult* scores = entry.scores->metric_results.frame(std::string(metric.key));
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

void FrameComparePanel::update_color_status() {
    // Updates the color-management status label for the currently shown frame/video.
    const FrameComparisonEntry* entry = current_entry();
    if (entry == nullptr) {
        return;
    }
    const VideoInfo& info = frame_video_info(entry->comparison, shown_side());
    const std::optional<std::string> kind = hdr_kind(info);
    const bool video = is_video_mode();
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

std::optional<FrameComparePanel::CacheKey> FrameComparePanel::cache_key(FrameSide side) const {
    const FrameComparisonEntry* entry = current_entry();
    if (entry == nullptr) {
        return std::nullopt;
    }
    const FrameComparison& comparison = entry->comparison;
    const PreviewColorSettings colors = color_settings();
    const VideoInfo& info = frame_video_info(comparison, side);
    // Key by the video's own aligned frame index so changing lead-in offsets invalidates the cache.
    return CacheKey{entry->identity,
                    std::max(0LL, video_frame(comparison, side, frame_)),
                    static_cast<int>(side),
                    platform::path_text(info.path),
                    python_repr(info.start_offset) + " " + python_repr(comparison.fps) +
                        (seeks_to_any_packet(info) ? " any packet" : ""),
                    colors.cache_token(),
                    frame_filter(comparison, side, colors),
                    still_grain(info)};
}

const QImage* FrameComparePanel::current_image() const {
    const std::optional<CacheKey> key = cache_key(shown_side());
    if (!key) {
        return nullptr;
    }
    const auto found =
        std::find_if(cache_.begin(), cache_.end(), [&key](const auto& item) { return item.first == *key; });
    return found == cache_.end() ? nullptr : &found->second;
}

void FrameComparePanel::show_or_request() {
    // Displays the current frame (or requests extraction if uncached); delegates playable pairs to video_view.
    if (is_video_mode()) {
        if (video_view != nullptr) {
            video_view->set_color_settings(color_settings());
            video_view->show_source(showing_source_);
        }
        return;
    }
    if (video_view != nullptr) {
        video_view->set_playing(false);
    }
    content_stack_->setCurrentWidget(viewer);
    watch_missing_files();
    const FrameComparisonEntry* entry = current_entry();
    if (entry != nullptr) {
        if (const std::optional<std::string> problem =
                untimed_pair_problem(entry->comparison.source_info, entry->comparison.distorted_info)) {
            // Do not extract frames using a guessed frame rate; show the same error runs report.
            viewer->set_message(tr_message(qt_text(*problem)));
            return;
        }
    }
    ensure_auto_crop(entry);
    const std::optional<CacheKey> key = cache_key(shown_side());
    if (key) {
        if (show_kept_frame(*key)) {
            return;
        }
        if (!errors_.contains(*key)) {
            // Omit the key guide on transient loading messages so it does not flash between frames.
            viewer->set_message(shown_side() == FrameSide::source
                                    ? app::tr("Loading source frame {frame:,}\xE2\x80\xA6", {{"frame", frame_}})
                                    : app::tr("Loading test frame {frame:,}\xE2\x80\xA6", {{"frame", frame_}}),
                                false);
        }
    }
    seek_timer_->start();
}

bool FrameComparePanel::show_kept_frame(const CacheKey& key) {
    // Displays the cached frame (promoting it to MRU) or cached error for key; returns true if an image was shown.
    const auto found = std::find_if(cache_.begin(), cache_.end(), [&key](const auto& item) { return item.first == key; });
    if (found != cache_.end()) {
        std::pair<CacheKey, QImage> item = *found;  // Promote to most recently used.
        cache_.erase(found);
        cache_.push_back(std::move(item));
        viewer->set_image(cache_.back().second);
        return true;
    }
    if (const auto error = errors_.find(key); error != errors_.end()) {
        viewer->set_message(app::tr("Could not load frame:\n{error}", {{"error", tr_message(error->second)}}));
    }
    return false;
}

void FrameComparePanel::request_current_frames() {
    // Extracts uncached sides for the current frame, prioritizing the visible side.
    const FrameComparisonEntry* entry = current_entry();
    if (entry == nullptr || !on_screen_ || is_video_mode()) {
        return;
    }
    if (untimed_pair_problem(entry->comparison.source_info, entry->comparison.distorted_info)) {
        show_or_request();  // Display the error message; nothing to extract.
        return;
    }
    refresh_display_hdr();
    std::vector<FrameSide> sides;
    const FrameSide preferred = shown_side();
    for (const FrameSide side :
         {preferred, preferred == FrameSide::source ? FrameSide::distorted : FrameSide::source}) {
        const std::optional<CacheKey> key = cache_key(side);
        const bool cached =
            std::any_of(cache_.begin(), cache_.end(), [&key](const auto& item) { return item.first == *key; });
        if (!cached && !errors_.contains(*key)) {
            sides.push_back(side);
        }
    }
    if (sides.empty()) {
        show_or_request();
        return;
    }
    if (sides.front() != preferred) {
        // The visible side is already cached (only the hidden side needs extraction):
        // show it now so the previous frame does not remain under the new frame's label.
        show_kept_frame(*cache_key(preferred));
    }
    cancel_frame_extracts();
    // `this` is only dereferenced in callbacks posted to the UI thread via tasks_,
    // which drops callbacks if the panel is destroyed.
    frame_extract_ = tasks_.run(
        pool_, TaskPool::When::now,
        [this, job = FrameExtractJob{generation_, host_.ffmpeg(), entry->comparison, frame_, std::move(sides),
                                     color_settings()}](const BackgroundTasks::Post& post, const CancelToken& cancel) {
            extract_frames(job, this, post, cancel);
        });
}

// ------------------------------------------------------------------ Black-bar detection

FrameComparisonEntry FrameComparePanel::apply_auto_crop(const FrameComparisonEntry& entry) const {
    // Applies cached auto-crop boxes to entry if available.
    if (!entry.comparison.auto_crop_pending) {
        return entry;
    }
    const auto found = auto_crops_.find(pair_key(entry));
    if (found == auto_crops_.end()) {
        return entry;
    }
    FrameComparisonEntry cropped = entry;
    cropped.comparison.source_crop = found->second.source;
    cropped.comparison.distorted_crop = found->second.distorted;
    cropped.comparison.auto_crop_pending = false;
    return cropped;
}

void FrameComparePanel::ensure_auto_crop(const FrameComparisonEntry* entry) {
    // Starts black-bar detection for the shown pair unless already cached or
    // in flight. Cancels detections for other pairs so rapid stepping does not
    // saturate the task pool with stale work.
    if (entry == nullptr) {
        cancel_crop_detections();
        return;
    }
    const PairKey key = pair_key(*entry);
    cancel_crop_detections(key);
    if (!entry->comparison.auto_crop_pending) {
        return;
    }
    const std::string identity = entry->identity;
    if (auto_crops_.contains(key)) {
        // Normally applied in set_runs(), but the entry may have been replaced while a result arrived.
        for (FrameComparisonEntry& current : entries_) {
            if (current.identity == identity) {
                current = apply_auto_crop(current);
                break;
            }
        }
        return;
    }
    if (crop_detections_.contains(key)) {
        return;
    }
    const VideoInfo source = entry->comparison.source_info;
    const VideoInfo distorted = entry->comparison.distorted_info;
    if (!found_(source.path) || !found_(distorted.path)) {
        return;
    }
    const auto known = [this](const std::string& file) -> CropDetectJob::Known {
        const auto found = auto_crop_files_.find(file);
        return found == auto_crop_files_.end() ? CropDetectJob::Known() : CropDetectJob::Known(found->second);
    };
    const CropDetectJob::Known source_crop = known(key.source_file);
    const CropDetectJob::Known distorted_crop = known(key.distorted_file);
    // Both per-file crops are cached: resolve compared crops synchronously unless
    // picture decoding is required (in which case run on the worker pool).
    if (source_crop && distorted_crop &&
        !crops_need_pictures(crop_mode(key.test_full_frame), source, distorted, *source_crop, *distorted_crop)) {
        auto_crops_[key] = compared_crops(source, distorted, {*source_crop, *distorted_crop}, key.test_full_frame);
        for (FrameComparisonEntry& current : entries_) {
            current = apply_auto_crop(current);
        }
        update_labels();
        return;
    }
    const std::uint64_t number = next_crop_detection_++;
    CancelToken cancel = tasks_.run(
        pool_, TaskPool::When::later,
        [this, key,
         job = CropDetectJob{host_.ffmpeg(), source, distorted, source_crop, distorted_crop, key.test_full_frame}](
            const BackgroundTasks::Post& post, const CancelToken& cancel) {
            detect_crops(key, job, this, post, cancel);
        },
        [this, key, number] {
            const auto found = crop_detections_.find(key);
            if (found != crop_detections_.end() && found->second.number == number) {
                crop_detections_.erase(found);
            }
        });
    crop_detections_.insert_or_assign(key, CropDetection{std::move(cancel), number});
    update_labels();
}

FrameComparePanel::PairKey FrameComparePanel::pair_key(const FrameComparisonEntry& entry) const {
    return {entry.identity, file_checks_.facts(entry.comparison.source_info.path).identity,
            file_checks_.facts(entry.comparison.distorted_info.path).identity, entry.comparison.test_full_frame};
}

void FrameComparePanel::reread_file(const std::filesystem::path& path) {
    // Run FileChecks disk stat on the worker pool so slow network shares do not stall the UI.
    auto facts = std::make_shared<std::optional<FileChecks::Facts>>();
    tasks_.run(
        pool_, TaskPool::When::now,
        [path, facts](const BackgroundTasks::Post&, const CancelToken& cancel) {
            if (!cancel.cancelled()) {
                *facts = FileChecks::read_from_disk(path);
            }
        },
        [this, path, facts] {
            file_checks_.read_done(path, *facts);
            missing_files_looked_at();
        });
}

bool FrameComparePanel::current_files_known() const {
    // Non-blocking check against cached FileChecks state (resolution tests skip file checks for stills).
    const FrameComparisonEntry* entry = current_entry();
    if (entry == nullptr || entry->comparison.resample_target) {
        return true;
    }
    return file_checks_.known_found(frame_input_path(entry->comparison, FrameSide::source)) &&
           file_checks_.known_found(frame_input_path(entry->comparison, FrameSide::distorted));
}

void FrameComparePanel::watch_missing_files() {
    // Poll while visible so a restored file is detected without requiring a tab switch.
    if (!on_screen_ || current_files_known()) {
        missing_timer_->stop();
        return;
    }
    missing_watched_ = current_entry()->identity;
    if (!missing_timer_->isActive()) {
        missing_timer_->start();
    }
}

void FrameComparePanel::look_for_missing_files() {
    const FrameComparisonEntry* entry = current_entry();
    if (!on_screen_ || entry == nullptr || entry->identity != missing_watched_) {
        missing_timer_->stop();  // Switched pairs; the new pair starts its own watch if needed.
        return;
    }
    if (current_files_known()) {
        missing_files_looked_at();  // Already found by another lookup.
        return;
    }
    file_checks_.look_again(frame_input_path(entry->comparison, FrameSide::source));
    file_checks_.look_again(frame_input_path(entry->comparison, FrameSide::distorted));
}

void FrameComparePanel::missing_files_looked_at() {
    // Reload the pair once both previously missing files are back on disk.
    const FrameComparisonEntry* entry = current_entry();
    if (!missing_timer_->isActive() || !on_screen_ || entry == nullptr || entry->identity != missing_watched_ ||
        !current_files_known()) {
        return;
    }
    missing_timer_->stop();
    app_log::write(app_log::Level::info, "vml.playback", "Video Compare: the pair's missing file is there again");
    if (is_video_mode()) {
        load_current_video();
    } else {
        show_or_request();
    }
}

void FrameComparePanel::on_auto_crop_ready(const PairKey& key, const VideoInfo& source, const VideoInfo& distorted,
                                           const DetectedCrops& files, const std::optional<DetectedCrops>& compared) {
    // Caches per-file and compared crop boxes, and reloads the pair if it is still active.
    auto_crop_files_[key.source_file] = files.source;
    auto_crop_files_[key.distorted_file] = files.distorted;
    auto_crops_[key] = compared ? *compared : compared_crops(source, distorted, files, key.test_full_frame);
    std::optional<FrameComparison> previous;
    for (FrameComparisonEntry& entry : entries_) {
        if (pair_key(entry) == key) {
            previous = entry.comparison;
            entry = apply_auto_crop(entry);
            break;
        }
    }
    const FrameComparisonEntry* current = current_entry();
    if (current != nullptr && pair_key(*current) == key) {
        const bool playing = video_view != nullptr && (video_view->is_playing() || video_view->playback_requested());
        ++generation_;
        update_labels();
        if (is_video_mode()) {
            // Skip reloading playback if the detected crops do not change the visible frame,
            // avoiding an unnecessary ~1s decoder restart mid-playback.
            if (previous && previous->auto_crop_pending &&
                VideoCompareView::crops_change_nothing(*previous, current->comparison)) {
                return;  // Current playback already matches the detected crops.
            }
            load_current_video(playing);
        } else {
            show_or_request();
        }
    }
}

void FrameComparePanel::cancel_crop_detections(const std::optional<PairKey>& keep) {
    // Erase cancelled entries so returning to a pair restarts detection instead
    // of leaving it stuck on "detecting black bars".
    std::erase_if(crop_detections_, [&keep](auto& item) {
        if (keep && item.first == *keep) {
            return false;
        }
        item.second.cancel.cancel();
        return true;
    });
}

void FrameComparePanel::on_frame_ready(int generation, int side, const QImage& image) {
    // Caches an extracted still frame and displays it if it belongs to the active side.
    if (generation != generation_) {
        return;
    }
    if (image.isNull()) {
        on_frame_failed(generation, side, app::tr("FFmpeg returned an unreadable image."));
        return;
    }
    const std::optional<CacheKey> key = cache_key(static_cast<FrameSide>(side));
    if (!key) {
        return;
    }
    std::erase_if(cache_, [&key](const auto& item) { return item.first == *key; });
    cache_.emplace_back(*key, image);
    const auto bytes = [this] {
        qsizetype total = 0;
        for (const auto& [kept_key, kept] : cache_) {
            total += kept.sizeInBytes();
        }
        return total;
    };
    while (cache_.size() > cache_limit || (cache_.size() > 2 && bytes() > cache_byte_limit)) {
        cache_.pop_front();
    }
    if (static_cast<FrameSide>(side) == shown_side()) {
        viewer->set_image(image);
    }
}

void FrameComparePanel::on_frame_failed(int generation, int side, const QString& error) {
    // Records and displays a frame-extraction error for the active side.
    if (generation != generation_) {
        return;
    }
    if (const std::optional<CacheKey> key = cache_key(static_cast<FrameSide>(side))) {
        errors_[*key] = error;
    }
    if (static_cast<FrameSide>(side) == shown_side()) {
        viewer->set_message(app::tr("Could not load frame:\n{error}", {{"error", tr_message(error)}}));
    }
}

void FrameComparePanel::cancel_frame_extracts() { frame_extract_.cancel(); }

}  // namespace vml::app
