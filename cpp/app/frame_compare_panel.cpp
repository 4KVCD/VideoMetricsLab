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
#include <QRegularExpression>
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
#include <set>
#include <stdexcept>
#include <thread>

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

// The panel's text is app::tr's: inside a Q_OBJECT class, tr() is Qt's.
namespace vml::app {

namespace {

// Shown whenever there is no pair to look at. It does not ask for a run:
// frames are worth comparing before anything has been measured.
const char* const nothing_to_compare = N_("Select a source video and add a test video to compare their frames.");

// The frames kept: at most this many, and while more than two, this many
// bytes.
constexpr std::size_t cache_limit = 12;
constexpr qsizetype cache_byte_limit = 192LL * 1024 * 1024;

// How long the tab may be off screen before it lets go of everything it
// holds (hideEvent): playback's decoders, frames, presenter and sound, the
// still frames kept, and the GPU's device. Shown again, it plays from the
// same frame; the device is made again off the window's thread, from when
// the pointer comes over the tab (prepare_playback).
constexpr int release_after_ms = 30'000;
#ifdef VML_NATIVE_PLAYBACK
// The device being made for a start meanwhile: how long until it is let go
// of after all, unless the tab is shown.
constexpr int retry_unload_ms = 2'000;
#endif

// Logs the tab's videos going off screen or coming back, with how long they
// were off screen if given: a reload seen on return is then told from the
// release after release_after_ms.
void log_off_screen(const std::string& what, std::optional<qint64> off_screen_ms = std::nullopt) {
    std::string line = "Video Compare: " + what;
    if (off_screen_ms) {
        line += " (off screen " + QString::number(static_cast<double>(*off_screen_ms) / 1000.0, 'f', 1).toStdString() +
                " s)";
    }
    app_log::write(app_log::Level::info, "vml.playback", line);
}

// Black bars' mode for a pair: Source only where the test video keeps its
// full frame (`test_full_frame`), else Auto.
CropMode crop_mode(bool test_full_frame) { return test_full_frame ? CropMode::source_only : CropMode::automatic; }

// The boxes a run compares for a pair, from its two files' own black bars
// (crops_of_files). Where that needs pictures decoded (crops_need_pictures),
// only with a `ffmpeg` (a worker's thread); without, the boxes alone.
DetectedCrops compared_crops(const VideoInfo& source, const VideoInfo& distorted, const DetectedCrops& files,
                             bool test_full_frame, const std::string* ffmpeg = nullptr,
                             const CancelToken* cancel = nullptr) {
    const auto [source_crop, distorted_crop] =
        crops_of_files(crop_mode(test_full_frame), source, distorted, files.source, files.distorted, ffmpeg, cancel);
    return {source_crop, distorted_crop};
}

// Whether a key is one of an action's keys, by the key alone: a release
// carries whatever modifiers are down by then.
bool same_key(const QKeyEvent& key, std::string_view id) {
    for (const QKeySequence& keys : keys_for(id)) {
        if (keys[0].key() == key.key()) {
            return true;
        }
    }
    return false;
}

// Hands the application's key events to a function, which says whether it
// takes them.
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
    // The core's reading (read_time), also the command line's; the reasons in the window's words.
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
    set_accessible_role(this, QAccessible::Graphic);  // the frame shown (its name: FrameComparePanel's)
    // The black screen's text: the message, and the tab's keys under it.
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
    show_look();  // light on black until show_empty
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
    // With nothing to compare, the tab's screen is the theme's: its text and
    // the keys' guide in the palette's colours. Else the message is light on
    // the black screen.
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
    // The keys at the largest size that leaves the message room.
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
    // Takes the keyboard focus, for the keys that switch and step, and
    // starts dragging a frame larger than the view.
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
    // The frame where the zoom puts it, scaled once per size.
    QPainter painter(this);
    // Black around a frame and while one loads (video_surround.h); with
    // nothing to compare, the theme's own (show_empty).
    painter.fillRect(rect(), empty_ ? palette().color(QPalette::Window) : video_surround());
    if (!image_.isNull()) {
        const double ratio = devicePixelRatioF();
        const Placement place = zoom_.placement({width(), height()}, {image_.width(), image_.height()}, ratio);
        const QSize size(static_cast<int>(std::lround(place.width * ratio)),
                         static_cast<int>(std::lround(place.height * ratio)));
        if (size.width() < image_.width()) {
            // Smaller than its own pixels, as when fitted: scaled smoothly.
            if (scaled_.isNull() || scaled_.size() != size) {
                scaled_ = QPixmap::fromImage(image_.scaled(size, Qt::IgnoreAspectRatio, Qt::SmoothTransformation));
                scaled_.setDevicePixelRatio(ratio);
            }
            painter.drawPixmap(QPointF(place.x, place.y), scaled_);
        } else {
            // Its own size or larger: each pixel a sharp square, to look at.
            painter.drawImage(QRectF(place.x, place.y, place.width, place.height), image_);
        }
    }
    painter.setPen(QColor("#444"));
    painter.drawRect(rect().adjusted(0, 0, -1, -1));
}

// ----------------------------------------------------------------- the tasks

namespace {

// A file's black bars, or none.
std::optional<CropBox> detect_bars(const std::string& ffmpeg, const VideoInfo& info, const CancelToken& cancel) {
    try {
        return detect_crop(ffmpeg, info, cancel, std::nullopt, "");  // no scaler: never scaled_to here
    } catch (const Cancelled&) {
        throw;
    } catch (const std::exception&) {
        // The preview stays usable when a file has no steady bars or cannot
        // be sampled: a run decides for good.
        return std::nullopt;
    }
}

// Whether the focus is a box being typed in (text, spin or drop-down), which
// keeps the keys it types and moves its cursor with.
bool takes_typing(const QWidget* focus) {
    return qobject_cast<const QLineEdit*>(focus) != nullptr ||
           qobject_cast<const QAbstractSpinBox*>(focus) != nullptr ||
           qobject_cast<const QComboBox*>(focus) != nullptr;
}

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
            // Decoded here, off the window's thread, which a 4K frame would
            // hold up for 64-104 ms. A null image if it could not be read.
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
            // Both at once: two decoders, in about half the time.
            std::exception_ptr failure;
            std::thread other([&] {
                try {
                    crops.distorted = detect_bars(job.ffmpeg, job.distorted, cancel);
                } catch (...) {
                    failure = std::current_exception();
                }
            });
            try {
                crops.source = detect_bars(job.ffmpeg, job.source, cancel);
            } catch (...) {
                other.join();
                throw;
            }
            other.join();
            if (failure) {
                std::rethrow_exception(failure);
            }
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

// ----------------------------------------------------------------- the panel

FrameComparePanel::FrameComparePanel(PreviewColorMode color_mode, int decoded_videos, TaskPool& pool, Host& host,
                                     QWidget* parent)
    : QWidget(parent), pool_(pool), host_(host), decoded_videos_(std::max(1, decoded_videos)), color_mode_(color_mode) {
    // The frame line's scores in the metrics' new order (score_text).
    connect(&metric_order_signal(), &MetricOrderSignal::changed, this, [this] { update_frame_line(); });
    // A click on the video, once a double-click can no longer follow it.
    click_timer_.setSingleShot(true);
    connect(&click_timer_, &QTimer::timeout, this, [this] {
        if (const std::string action = action_for_gesture("click"); !action.empty()) {
            run_compare_action(action);
        }
    });
    auto* root = new QVBoxLayout(this);

    // The rows above the view, a toolbar of their own in VML Modern; the
    // controls under it (playback, the timeline, the loop) a card
    // (theme::container).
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
    // A choice made with the mouse in a drop-down gives the focus back to the tab's controls, as a click on the
    // timeline does: left on the drop-down, S (hold to see the source) picked the next entry starting with "s"
    // (another test video), Space opened the list, and the arrows switched nothing. A keyboard user who tabbed
    // there keeps it (the ring shows). After the list has closed and given the focus back.
    for (QComboBox* combo : {video_combo, zoom_combo, color_mode_combo, source_resolution_combo}) {
        connect(combo, &QComboBox::activated, this, [this] {
            if (!keyboard::focus_visible()) {
                QTimer::singleShot(0, this, [this] { focus_controls(); });
            }
        });
    }

    // This panel's own widgets' keys, rather than the whole application's:
    // a filter on the application would keep every window closed alive.
    installEventFilter(this);
    for (QWidget* child : findChildren<QWidget*>()) {
        child->installEventFilter(this);
    }
    update_enabled_state();
}

// The test video's row: the previous and next buttons, the list, and the
// zoom.
void FrameComparePanel::add_video_row(QBoxLayout* root) {
    auto* top = new QHBoxLayout;
    previous_video_button = new QPushButton(QString::fromUtf8("\xE2\x86\x90"));  // ←
    connect(previous_video_button, &QPushButton::clicked, this, [this] { cycle_distorted(-1); });
    video_combo = new QComboBox;
    // The whole names (issue #200), cut to the room the row gives it: as wide
    // as the longest, it would set the window's minimum width.
    video_combo->setSizeAdjustPolicy(QComboBox::AdjustToMinimumContentsLengthWithIcon);
    video_combo->setMinimumContentsLength(30);
    connect(video_combo, &QComboBox::currentIndexChanged, this, [this](int index) { on_video_selected(index); });
    next_video_button = new QPushButton(QString::fromUtf8("\xE2\x86\x92"));  // →
    connect(next_video_button, &QPushButton::clicked, this, [this] { cycle_distorted(1); });
    // One zoom for the still frames and playback alike: switching between
    // them, or between the source and an encode, keeps the same view.
    // A drop-down only, as every other: each zoom the zoom keys step to is
    // an entry, so whatever zoom is in force is one it shows.
    zoom_combo = new QComboBox;
    zoom_combo->addItem(app::tr("Fit to window"), QVariant());
    for (const double factor : zoom_steps) {
        zoom_combo->addItem(percent_text(factor), factor);
    }
    zoom_combo->setToolTip(app::tr("Fit to window, or a zoom you choose: at 100% one pixel of the video is one pixel "
                                   "of the screen. Drag a zoomed frame to move it."));
    connect(zoom_combo, &QComboBox::activated, this, [this](int index) { on_zoom_chosen(index); });
    // Each box named by its label, to a screen reader (setBuddy).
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

// The colours' row: the HDR preview's mode and the reference's playback
// size, the colour status, and Advanced info.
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
    color_status_label = new ElidedLabel;  // cut with "…" where the row is narrow, whole in its tooltip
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
    // This row would set the window's minimum width: a drop-down is never
    // narrower than its longest choice by default, and in Spanish, with a
    // wide system font, the two would push the window past the 1280 pixels
    // it opens at. So they may be squeezed (their lists still open at full
    // width), and keep their size while there is room.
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
    // The frame pair's save button, at the top card's right end (issue #224):
    // this frame of the reference and of the test video, as PNG.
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
    save_still_button->save = [this] { save_still(host_.export_folder()); };
    save_still_button->save_as = [this](QMenu& menu) {
        connect(menu.addAction(app::tr("Frame pair as PNG...")), &QAction::triggered, this, [this] {
            const QString folder = host_.choose_folder();
            if (!folder.isEmpty()) {
                save_still(folder);
            }
        });
        // Each video's frame at its own size: two releases of different
        // resolutions as each one is, black bars cropped.
        QAction* native = menu.addAction(app::tr("Frame pair at native resolution..."));
        native->setToolTip(app::tr("Each frame at its video's own size, its black bars cropped as compared, not "
                                   "scaled to the other's."));
        connect(native, &QAction::triggered, this, [this] {
            const QString folder = host_.choose_folder();
            if (!folder.isEmpty()) {
                save_still(folder, StillSize::native);
            }
        });
        connect(menu.addAction(app::tr("Frame pairs at times...")), &QAction::triggered, this, [this] {
            StillsAtTimesDialog dialog(*this, host_);
            dialog.exec();
        });
    };
    color_row->addWidget(save_still_button);
    root->addLayout(color_row);
}

// What is shown, and the frames (or the playback) under it.
void FrameComparePanel::add_view(QVBoxLayout* root) {
    // The whole name where it fits, else the shortened one (Settings >
    // Window > Video names), cut in the middle where neither does. Issue
    // #200.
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

// Play, the audio, the frame and timestamp steps, and the timeline.
void FrameComparePanel::add_seek_rows(QBoxLayout* root) {
    auto* seek = new QHBoxLayout;
    play_button = new PlayPauseButton;
    theme::set_role(play_button, "primary");  // the tab's own action (VML Modern)
    connect(play_button, &QPushButton::clicked, this, [this] { on_play_clicked(); });
    audio_checkbox = new QCheckBox(app::tr("Audio"));  // its tooltip names a key in use (show_keys)
    audio_checkbox->setChecked(true);
    connect(audio_checkbox, &QCheckBox::toggled, this, [this](bool enabled) {
        if (video_view != nullptr) {
            video_view->set_audio_enabled(enabled);
        }
        if (is_video_mode()) {
            update_frame_line();  // "No sound" is said only while Audio is ticked
        }
    });
    previous_frame_button = new QPushButton(app::tr("\xE2\x88\x92 Frame"));
    connect(previous_frame_button, &QPushButton::clicked, this, [this] { set_frame(frame_ - 1); });
    frame_spin = new QSpinBox;
    frame_spin->setRange(0, 0);
    frame_spin->setKeyboardTracking(false);
    connect(frame_spin, &QSpinBox::valueChanged, this, [this](int value) { set_frame(value); });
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
    // A click on it leaves the arrow keys switching the video: it takes no
    // focus from the mouse (Tab still reaches it), and one in a box being
    // typed in goes to Play (or "- Frame"), where the keys are the tab's.
    // The click has already moved the boxes to its frame.
    timeline->setFocusPolicy(Qt::TabFocus);
    connect(timeline, &QSlider::sliderPressed, this, [this] {
        if (takes_typing(QApplication::focusWidget())) {
            focus_controls();
        }
    });
    root->addWidget(timeline);
}

// The frame's details, and the keys' guide.
void FrameComparePanel::add_labels(QVBoxLayout* root) {
    // Elided, so that the text's width is not the page's (see
    // QuietTabWidget).
    detail_label = new WrappingLabel;
    detail_label->setTextFormat(Qt::RichText);  // the metric chosen in bold (update_frame_line)
    detail_label->setAlignment(Qt::AlignCenter);
    detail_label->set_text(app::tr("No frame selected."));
    root->addWidget(detail_label);
    guide_label = new QLabel;
    guide_label->setAlignment(Qt::AlignCenter);
    theme::style(guide_label, "color: {muted};");
    guide_label->setWordWrap(true);
    root->addWidget(guide_label);
    // The keys in that line and in the buttons' tooltips are the ones in use
    // (Settings > Shortcuts).
    show_keys();
    connect(key_bindings_signal(), &KeyBindingsSignal::changed, this, [this] { show_keys(); });
}

void FrameComparePanel::show_keys() {
    guide_label->setText(video_compare_hint());
    // "Hold to see the source" by its key, or by its name with none.
    const std::vector<QKeySequence> source_keys = keys_for("show_source");
    audio_checkbox->setToolTip(app::tr(
        "Native playback plays one source soundtrack continuously across {source} and encode switches. "
        "Missing/unsupported source audio stays silent. The FFmpeg fallback plays the "
        "source's soundtrack too. Video buffering also pauses audio.",
        {{"source", source_keys.empty() ? QStringLiteral("\"%1\"").arg(action_text("show_source"))
                                        : key_cap_text(source_keys.front())}}));
    // Play and the frame steps keep their (empty) tooltip, with the key in it.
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
    // The worst frames' buttons and the two kinds keep their tooltip, with
    // the key under it.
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
    // While playing, the seek widgets and the frame line follow the frames
    // ten times a second, not at each.
    position_timer_ = new QTimer(this);
    position_timer_->setSingleShot(true);
    position_timer_->setInterval(100);
    connect(position_timer_, &QTimer::timeout, this, [this] { show_video_position(); });
    // Off screen for a while, the tab lets go of everything it holds
    // (release_held). Shown again, it plays from the same frame (showEvent).
    release_timer_ = new QTimer(this);
    release_timer_->setSingleShot(true);
    connect(release_timer_, &QTimer::timeout, this, [this] { release_held(); });
    // A file missing from the pair shown, looked for again while the tab is
    // shown (watch_missing_files).
    missing_timer_ = new QTimer(this);
    missing_timer_->setInterval(static_cast<int>(FileChecks::refresh_seconds * 1000));
    connect(missing_timer_, &QTimer::timeout, this, [this] { look_for_missing_files(); });
}

// Lets go of what the tab holds while off screen: the playback and the
// still frames first, then the GPU's device, tried again until it can go.
void FrameComparePanel::release_held() {
    if (release_stage_ == ReleaseStage::everything) {
        if (off_screen_since_.isValid() && !videos_released_) {
            videos_released_ = true;
            log_off_screen("its videos are let go of", off_screen_since_.elapsed());
        }
        if (video_view != nullptr) {
            video_view->clear();
        }
        // The still frames too, the one shown with them (33 MB for a 4K
        // frame): shown again, the tab extracts it again. A message shown
        // instead (nothing to compare, say) stays.
        cache_.clear();
        if (!viewer->image().isNull()) {
            viewer->set_message(QString());
        }
        release_stage_ = ReleaseStage::device;
    }
#ifdef VML_NATIVE_PLAYBACK
    // The device goes once the decoders and the presenter still ending
    // have let go of it.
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

// ------------------------------------------------------------- for the window

void FrameComparePanel::set_runs(std::vector<FrameComparisonEntry> entries) {
    const FrameComparisonEntry* old_entry = current_entry();
    const std::optional<std::string> old_identity =
        old_entry != nullptr ? std::optional(old_entry->identity) : std::nullopt;
    const std::optional<std::string> old_row =
        old_entry != nullptr && !old_entry->row.empty() ? std::optional(old_entry->row) : std::nullopt;
    const std::optional<FrameComparison> old_comparison =
        old_entry != nullptr ? std::optional(old_entry->comparison) : std::nullopt;
    // The entry chosen before: its row's, whatever scores it has now.
    const auto was_shown = [&](const FrameComparisonEntry& entry) {
        return old_row ? entry.row == *old_row : old_identity && entry.identity == *old_identity;
    };
    entries_.clear();
    for (const FrameComparisonEntry& entry : entries) {
        entries_.push_back(apply_auto_crop(entry));
    }
    ++generation_;
    cancel_frame_extracts();
    // A file that was missing or unreadable may be back since: tried again.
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
            // Only when what is on screen changed: a result arrives for a
            // video several times while a run goes on, which must not
            // restart the video being watched; nor must the files' facts
            // that come in after they are opened and that nothing playing
            // reads (VideoCompareView::plays_alike: on opening the tab,
            // every decoder started twice).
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
    // The shortest of the pairs that play and of the pair shown: the same pairs playback plays and ends at
    // the shortest of (load_current_video's series, VideoCompareView::at_end). A row that can't play (its
    // file gone, a resolution test) ended the tab short of the pairs that play, so the frame box, time and
    // scores stayed on its last frame while later pictures played; it now ends it only while shown. Off
    // screen the files are not asked of the disk (on showing, this is worked out again).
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
    // The loop's centre too: the row would name a frame past the end.
    loop_centre_ = std::min(loop_centre_, maximum);
    set_ranges(maximum);
    sync_seek_widgets();  // the frame may have come down to the shorter video's end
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
        // A frame the user went to: the loop is around it now.
        loop_centre_ = frame_;
        loop_jump_pending_ = false;
        refresh_loop_text();
    }
    sync_seek_widgets();
    update_labels();
    if (is_video_mode()) {
        // Playback seeks there, unless it is playback moving the widgets.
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
    if (frame < 0 || frame > tab_last_frame(&*found)) {  // the tab's end with that pair shown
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
    // The frame first: the pair is shown, or loaded to play, from it.
    frame_ = frame;
    loop_centre_ = frame;
    loop_jump_pending_ = false;
    refresh_loop_text();
    sync_seek_widgets();
    if (on_screen_) {
        show_chosen_video();
    } else {
        say_unplayable({});
        update_labels();  // showEvent shows it
        update_enabled_state();
    }
    return OpenAt::shown;
}

long long FrameComparePanel::last_frame() const { return frame_spin->maximum(); }

void FrameComparePanel::cycle_distorted(int direction) {
    if (entries_.size() < 2) {
        return;
    }
    // Around the ends either way, as Python's % wraps a negative number.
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
    (void)NativePool::load();  // the same loading while it runs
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

// ------------------------------------------------------------------ lifecycle

void FrameComparePanel::showEvent(QShowEvent* event) {
    // Watches the window's keys and moves, and shows the current pair.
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
    apply_last_frame();  // its files asked now (tab_last_frame)
    if (!entries_.empty()) {
        if (is_video_mode()) {
            load_current_video();
        } else {
            show_or_request();
        }
    }
    // Once the tab switch has placed the focus (after this event): the
    // window restored from the taskbar keeps its own.
    if (!event->spontaneous()) {
        QTimer::singleShot(0, this, [this] { focus_controls(); });
    }
}

void FrameComparePanel::focus_controls() {
    // Arrived at (Worst Frames' or Metric Graphs' jump, Ctrl+4, the tab
    // clicked), the tab's focus is on Play, or "- Frame" for still frames:
    // Qt gave the page back the control it last had, the video once it was
    // clicked, or nothing after a click on the tab. A focus outside the tab
    // stays, as the tab bar's for its arrows.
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

void FrameComparePanel::hideEvent(QHideEvent* event) {
    // Stops the workers and pauses playback; everything the tab holds is let
    // go of if it stays off screen.
    seek_timer_->stop();
    display_timer_->stop();
    missing_timer_->stop();
    // A click on the video waiting out the double-click time acts on a tab
    // no longer seen otherwise.
    click_timer_.stop();
    click_from_.reset();
    source_shown_by_click_ = false;
    display_retried_ = false;
    ++generation_;
    cancel_frame_extracts();
    cancel_crop_detections();
    // Off screen before the pause: the pause says playback stopped, and with
    // Loop ticked at the last frame that would play the loop again
    // (restart_loop_at_end), on a tab no longer seen.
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
    // The tab's keys anywhere in the window (key_bindings.h: S, Space, the
    // arrows, by default), its mouse on the video, and the window's moves
    // between displays.
    const QEvent::Type type = event->type();
    if (type == QEvent::ChildAdded && watched == video_view) {
        // Native playback's surface, made over the view as each pair starts
        // to play natively (native_pool.cpp), long after the panel looked at
        // the view's children: its mouse too.
        if (QObject* child = static_cast<QChildEvent*>(event)->child(); child->isWidgetType()) {
            child->installEventFilter(this);
        }
    }
    if (!isVisible()) {
        return QWidget::eventFilter(watched, event);
    }
    if (watched == window() && (type == QEvent::Move || type == QEvent::ScreenChangeInternal)) {
        // Asked once the system has finished the move.
        display_timer_->start();
    }
    if (on_video_mouse(watched, event)) {
        return true;
    }
    // Keys typed in the window itself: the filter is also on the window's
    // menus, panels and dialogs that existed when the tab was first shown
    // (the Theme menu, the Export panel), whose keys are their own. Hold to
    // see the source's key let go over one is watch_source_hold's.
    const auto* watched_widget = qobject_cast<QWidget*>(watched);
    const bool in_window = watched_widget == nullptr || watched_widget->window() == window();
    const bool key_event = (type == QEvent::KeyPress || type == QEvent::KeyRelease) && in_window;
    const auto* key = key_event ? static_cast<QKeyEvent*>(event) : nullptr;
    if (key != nullptr) {
        if (std::optional<bool> taken = on_compare_key(*key)) {
            return *taken ? true : QWidget::eventFilter(watched, event);
        }
    }
    // The panel or the window going: the filter also sees its children hide,
    // as the frame's own text does when the frame arrives.
    if ((type == QEvent::WindowDeactivate || (type == QEvent::Hide && (watched == this || watched == window()))) &&
        showing_source_) {
        showing_source_ = false;
        update_labels();
        show_or_request();
    }
    return QWidget::eventFilter(watched, event);
}

void FrameComparePanel::watch_source_hold() {
    // While the source is held by its key, the key's repeats and release go
    // wherever the keys go: to a popup opened meanwhile too (a drop-down's
    // list, a menu, Advanced info), which takes them and deactivates no
    // window that would end the showing. Taken from it: the release ends the
    // showing; the repeats are no letters typed in it. Watched on the
    // application, for that while only.
    if (source_hold_watch_ == nullptr) {
        source_hold_watch_ = new KeyWatch(
            [this](QObject* watched, QKeyEvent& key) {
                if (!showing_source_) {
                    QApplication::instance()->removeEventFilter(source_hold_watch_);
                    return false;
                }
                const auto* widget = qobject_cast<QWidget*>(watched);
                if (widget == nullptr || widget->window() == window() || !same_key(key, "show_source")) {
                    return false;  // the window's own keys are its filter's (eventFilter)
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
    // The tab's keys are the user's (Settings > Shortcuts), else the defaults
    // (key_bindings.h). Returns whether the key is taken, or nothing for a
    // key that is none of the tab's. "Hold to see the source": while its key
    // is down; its release counts with a modifier held too, as it pressed
    // none of its own.
    const QEvent::Type type = key.type();
    // A box being typed in keeps its keys, "hold to see the source"'s too (a
    // digit given to it stays a digit in the frame box); a release ends a
    // showing wherever the focus went meanwhile.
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
    // The window's tab bar, where the keys start, and the metric pills keep
    // the keys they move through their tabs with.
    const bool tab_bar_key = (qobject_cast<QTabBar*>(focus) != nullptr || qobject_cast<TabPills*>(focus) != nullptr) &&
                             (key.modifiers() & ~Qt::KeypadModifier) == Qt::NoModifier &&
                             (key.key() == Qt::Key_Left || key.key() == Qt::Key_Right || key.key() == Qt::Key_Home ||
                              key.key() == Qt::Key_End);
    if (matches(key, "play_pause")) {
        // A button or check box the keys moved to (its focus ring shown)
        // takes Space, as on Windows; one clicked last leaves it to play.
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
    for (const char* id : {"previous_video", "next_video", "previous_frame", "next_frame", "previous_worst",
                           "next_worst", "worst_or_segments", "zoom_fit", "zoom_100", "zoom_toggle", "zoom_in",
                           "zoom_out"}) {
        if (!matches(key, id)) {
            continue;
        }
        // The worst frames' keys while their buttons are shown (a scored
        // pair); else the key is left to whatever has the focus.
        const bool worst = std::string_view(id).ends_with("_worst") || std::string_view(id) == "worst_or_segments";
        if (worst && worst_row_->isHidden()) {
            return std::nullopt;
        }
        // A closed drop-down's Page Up and Down pick its previous and next
        // item: with the focus on the test video's (where a jump from Worst
        // Frames can leave it), the default keys would switch the video, not
        // the worst frame. Text and spin boxes keep them; a drop-down keeps
        // the kind's key, a letter it finds an item by.
        const bool steps = std::string_view(id).ends_with("_worst");
        const bool combo = qobject_cast<QComboBox*>(focus) != nullptr;
        const bool kept_by_focus = steps ? typing && !combo : typing;
        if (kept_by_focus || tab_bar_key || qobject_cast<QSlider*>(focus) != nullptr) {
            return false;
        }
        // Switching videos or worst frames on a held key would race through
        // them; a frame step repeats, as a held button would.
        if (!key.isAutoRepeat() || std::string_view(id).ends_with("_frame")) {
            run_compare_action(id);
        }
        return true;
    }
    return std::nullopt;
}

void FrameComparePanel::run_compare_action(std::string_view id) {
    // What Video Compare's keys and mouse gestures do (key_bindings.h).
    if (id == "play_pause") {
        on_play_clicked();
    } else if (id == "show_source") {
        showing_source_ = !showing_source_;  // a gesture that is not held: on, then off
        update_labels();
        show_or_request();
    } else if (id == "previous_video" || id == "next_video") {
        cycle_distorted(id == "previous_video" ? -1 : 1);
    } else if (id == "previous_frame" || id == "next_frame") {
        set_frame(frame_ + (id == "previous_frame" ? -1 : 1));
    } else if (id == "previous_worst" || id == "next_worst") {
        if (!worst_row_->isHidden()) {  // as the buttons: only while a scored pair is shown
            step_worst(id == "previous_worst" ? -1 : 1);
        }
    } else if (id == "worst_or_segments") {
        if (!worst_row_->isHidden()) {
            set_segments_stepped(!segments_);
        }
    } else if (id == "zoom_fit") {
        apply_zoom(std::nullopt);
    } else if (id == "zoom_100") {
        apply_zoom(1.0);
    } else if (id == "zoom_toggle") {
        apply_zoom(zoom_.factor ? std::nullopt : std::optional(1.0));
    } else if (id == "zoom_in") {
        // The next step from the zoom in force; fitted counts as 100%.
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
    // A click acts once a double-click can no longer follow, so a
    // double-click is not two clicks as well; at once with nothing on the
    // double-click. Showing the source acts at once all the same, as a
    // double-click can hide it again first; the rest wait, as a second run
    // does not undo them (zoom_toggle from a zoom in or out does not come
    // back to that zoom). Play/Pause on the click comes only with nothing on
    // the double-click (mouse_bindings_without_clash, Settings > Shortcuts),
    // so it acts at once, never undone by one.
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
    // The mouse on the video or still frame (Settings > Shortcuts' gestures).
    // A click is a press and release in one place: a press that moves is
    // the drag that pans a zoomed frame, as before (on_video_click says when
    // a click acts). Returns whether the event is taken.
    // The type first: this sees every event of every widget while the tab
    // is shown (playback's paints too), and inherits() walks names.
    const QEvent::Type type = event->type();
    if (type != QEvent::MouseButtonPress && type != QEvent::MouseButtonRelease &&
        type != QEvent::MouseButtonDblClick && type != QEvent::Wheel) {
        return false;
    }
    // A still frame, FFmpeg's playback, or native playback's surface (the
    // presenter's own window in it takes no mouse).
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
            return false;  // the drag's, too
        }
        if (mouse->button() == Qt::MiddleButton) {
            if (action_for_gesture("middle") == "show_source") {  // held: shown while down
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
            source_shown_by_click_ = false;  // a drag's release clears it too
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
                // Nothing on the double-click: it is the second click's
                // press (Qt sends no press for it), so its release clicks.
                click_from_ = mouse->globalPosition().toPoint();
                return false;
            }
            click_timer_.stop();  // not a click as well
            click_from_.reset();
            if (source_shown_by_click_) {
                run_compare_action("show_source");  // the click's undone: the source hidden
                source_shown_by_click_ = false;
            }
            return run("double_click");
        }
        return false;
    case QEvent::Wheel: {
        // A gesture a notch: a touchpad's small deltas add up to one, and
        // its glide after the fingers lift does nothing.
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
        return true;  // a part of a notch too: the wheel is the gesture's here
    }
    default:
        return false;
    }
}

// ------------------------------------------------------------------- playback

bool FrameComparePanel::is_video_mode() const {
    // A pair that can play is always played (its paused frames too); still
    // frames are for the rest: resolution tests, missing files, raw streams.
    const FrameComparisonEntry* entry = current_entry();
    return entry != nullptr && VideoCompareView::can_play(entry->comparison, found_).first;
}

VideoCompareView& FrameComparePanel::ensure_video_view() {
    // Made the first time a pair plays.
    if (video_view != nullptr) {
        return *video_view;
    }
    auto* view = new VideoCompareView([this] { return host_.ffmpeg(); }, zoom_);
    view->set_found(found_);
    view->set_decoded_videos(decoded_videos_);
    connect(view, &VideoCompareView::position_changed, this, [this](int position) { on_video_position_changed(position); });
    connect(view, &VideoCompareView::playing_changed, this, [this](bool playing) { on_video_playing_changed(playing); });
    connect(view, &VideoCompareView::status_changed, this,
            [this](const QString& status) { on_video_status_changed(status); });
    view->set_audio_enabled(audio_checkbox->isChecked());
    content_stack_->addWidget(view);
    // Made when first played, long after the controls under it: its Tab stop
    // goes where the still frame's is, above them.
    QWidget::setTabOrder(viewer, view);
    // The tab's keys reach the panel from the view too.
    view->installEventFilter(this);
    for (QWidget* child : view->findChildren<QWidget*>()) {
        child->installEventFilter(this);
    }
    video_view = view;
    return *view;
}

void FrameComparePanel::load_current_video(std::optional<bool> playing) {
    // Plays the pair shown, playing or paused as before unless `playing`.
    const FrameComparisonEntry* entry = current_entry();
    if (entry == nullptr) {
        if (video_view != nullptr) {
            video_view->clear();
        }
        return;
    }
    VideoCompareView& view = ensure_video_view();
    say_unplayable({});  // it plays: its file is back, say
    // Black bars already known for its files give a cropped copy.
    ensure_auto_crop(entry);
    entry = current_entry();
    seek_timer_->stop();
    cancel_frame_extracts();
    content_stack_->setCurrentWidget(&view);
    const bool play = playing.value_or(view.is_playing() || view.playback_requested());
    const double fps = entry->comparison.fps;
    const int position_ms = fps > 0 ? static_cast<int>(std::nearbyint(static_cast<double>(frame_) / fps * 1000)) : 0;
    std::vector<FrameComparison> series;
    for (const FrameComparisonEntry& item : entries_) {
        if (VideoCompareView::can_play(item.comparison, found_).first) {
            series.push_back(item.comparison);
        }
    }
    if (!view.load(entry->comparison, position_ms, play, color_settings(), series,
                   source_resolution_combo->currentData().toBool())) {
        play_button->set_playing(false);
    } else if (!play && fps > 0 && std::abs(view.position() - position_ms) * fps > 500) {
        // Still on the frame it was left at: another test video of the series
        // goes on from there, while still frames moved on (more than half a
        // frame away).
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
    // What was pressed, and what the view held then: a Play that does
    // nothing (issue #220) shows here against the states logged.
    app_log::write(app_log::Level::info, "vml.playback",
                   std::string("Video Compare: ") + (play ? "Play" : "Pause") + " pressed (playing asked for: " +
                       (view.playback_requested() ? "yes" : "no") + ", playing: " +
                       (view.is_playing() ? "yes" : "no") + ", at frame " + std::to_string(frame_) + ")");
    user_paused_ = !play;
    if (play && loop_checkbox->isChecked() && frame_ == loop_centre_ && entry->comparison.fps > 0) {
        // Just gone to the frame: the loop plays from its beginning.
        loop_jump_to(loop_start(loop_centre_, loop_before_spin->value(), entry->comparison.fps));
    }
    view.set_playing(play);
}

void FrameComparePanel::on_video_position_changed(int position_ms) {
    // The seek widgets follow playback: at once when paused, ten times a
    // second while playing.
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
    // The frame in the seek widgets and the frame line, and only there:
    // what is shown and its colours are the same at every frame.
    position_timer_->stop();
    syncing_video_position_ = true;
    sync_seek_widgets();
    update_frame_line();
    syncing_video_position_ = false;
}

void FrameComparePanel::on_video_playing_changed(bool playing) {
    play_button->set_playing(playing);
    // The view's status, which came first, says Playing or Paused with its
    // details (VideoCompareView::playing_status): a bare "Playing" put in
    // its place here hid them until they changed.
    if (!playing && position_timer_->isActive()) {
        show_video_position();  // the frame it stopped on, now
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

void FrameComparePanel::on_video_status_changed(const QString& message) {
    // Playback's status: in full in Advanced info, short in the frame line.
    video_status_ = message;
    advanced_info_lines_.clear();
    for (const QString& part : message.split(QString::fromUtf8(" \xC2\xB7 "))) {
        advanced_info_lines_.append(tr_message(part));
    }
    if (advanced_info_panel_ != nullptr) {
        advanced_info_panel_->set_text(advanced_info_text());  // open: it follows playback
    }
    if (is_video_mode()) {
        update_color_status();
        // Drawn only as the frame moves, the line would keep the status from
        // before: "Playing" at the end, the last test video's decoder.
        update_frame_line();
    }
}

QString FrameComparePanel::advanced_info_text() const {
    if (!unplayable_.isEmpty()) {
        return tr_message(unplayable_);
    }
    return advanced_info_lines_.isEmpty() ? app::tr("Playback details will appear here when a video is loaded.")
                                          : advanced_info_lines_.join(QLatin1Char('\n'));
}

void FrameComparePanel::open_advanced_info() {
    if (advanced_info_panel_ == nullptr) {
        advanced_info_panel_ = new TextPanel(app::tr("Advanced info"), this);
    }
    advanced_info_panel_->set_text(advanced_info_text());
    advanced_info_panel_->open_under(advanced_info_button);
}

QString FrameComparePanel::concise_playback_status() const {
    // Playback's status, short and translated, the details left to Advanced
    // info. The view's messages are in English, read here for their words.
    const QString& message = video_status_;
    const QString separator = QString::fromUtf8(" \xC2\xB7 ");
    // No soundtrack: "audio unavailable", then why (NativePool::
    // description). Not an error of the pictures', so left out of the check
    // below; said as "No sound: why" while Audio is ticked (issue #204: it
    // was said nowhere but Advanced info), or as just "No audio track" when
    // the reference has none, there and in the full line of an error (its
    // reason in full stays in Advanced info). Nor is a way of decoding that
    // failed before the one now playing ("retry: " and its error, said in
    // Advanced info), or why native playback did not start ("native
    // fallback: ", while FFmpeg's decoders start): taken for one, the whole status, FFmpeg's error text
    // and all, filled the line while the video played. Nor are the ways of
    // playing that work, slower or in SDR, though their words say
    // "unavailable" (VideoCompareView::pool_status): on a PC with no usable
    // GPU they too filled the line, the retry's error with its memory
    // address and all.
    static const QStringList playing_anyway{QStringLiteral("CPU fallback (GPU processing unavailable)"),
                                            QStringLiteral("SDR preview (native playback unavailable)")};
    const QString no_audio_track = qt_text(no_audio_track_reason);
    QString no_sound;
    QStringList others;
    QStringList said;  // all but the retries' errors, if it is an error
    const QStringList all = message.split(separator);
    for (qsizetype i = 0; i < all.size(); ++i) {
        if (all[i].startsWith(QStringLiteral("retry: ")) || all[i].startsWith(QStringLiteral("native fallback: "))) {
            continue;
        }
        if (all[i] == QStringLiteral("audio unavailable")) {
            no_sound = i + 1 < all.size() ? all[i + 1] : QString();
            if (no_sound != no_audio_track) {
                said.append(all[i]);  // without a track, "No audio track" alone says it
            }
            if (!no_sound.isEmpty()) {
                said.append(no_sound);
                ++i;
            }
            continue;
        }
        said.append(all[i]);
        if (!playing_anyway.contains(all[i])) {
            others.append(all[i]);
        }
    }
    // Errors stay visible.
    const QString problem = others.join(separator).toLower();
    if (problem.contains("failed") || problem.contains("could not") || problem.contains("error") ||
        problem.contains("unavailable")) {
        QStringList parts;
        for (const QString& part : said) {
            parts.append(part == no_audio_track ? app::tr("No audio track") : tr_message(part));
        }
        return parts.join(separator);
    }
    QStringList parts{tr_message(message.section(separator, 0, 0))};
    for (const auto& [side, shown] : {std::pair("source", N_("Source")), std::pair("test", N_("Test"))}) {
        const QRegularExpression decoder(QStringLiteral("\\b%1 (GPU|software|cpu|cuda|d3d11va|qsv|vaapi)\\b").arg(side),
                                         QRegularExpression::CaseInsensitiveOption);
        if (const QRegularExpressionMatch match = decoder.match(message); match.hasMatch()) {
            const QString used = match.captured(1).toLower();
            const QString mode = used == "software" || used == "cpu" ? QStringLiteral("CPU") : QStringLiteral("GPU");
            parts.append(app::tr("{side}: {mode} decode", {{"side", app::tr(shown)}, {"mode", mode}}));
        }
    }
    if (!no_sound.isEmpty() && audio_checkbox->isChecked()) {
        parts.append(no_sound == no_audio_track
                         ? app::tr("No audio track")
                         : app::tr("No sound: {reason}", {{"reason", tr_message(no_sound)}}));
    }
    return parts.join(separator);
}

// ------------------------------------------------------------------- controls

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
    apply_last_frame();  // the pair shown counts, whether it plays or not
    update_labels();
    update_enabled_state();  // a pair that plays and one of still frames have other controls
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
    // Fitted (nothing) or at `factor`, around the middle of the view.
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
    if (index >= 0) {  // always: every zoom there is is an entry (zoom_steps)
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
    // As Python's round(): a half to the even frame. Past the last frame is
    // the last frame (and, cast, would not be a number at all).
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
        frame_spin->setValue(static_cast<int>(frame_));
        timeline->setValue(static_cast<int>(frame_));
    }
    const FrameComparisonEntry* entry = current_entry();
    const double seconds =
        entry != nullptr && entry->comparison.fps > 0 ? static_cast<double>(frame_) / entry->comparison.fps : 0;
    const QSignalBlocker blocker(timestamp_edit);
    timestamp_edit->setText(qt_text(format_hms(seconds, 3)));
    clear_timestamp_error();  // the time shown now is a good one
}

void FrameComparePanel::clear_timestamp_error() {
    // Only where one is shown: this runs at every frame played, and a style
    // set again restyles the box.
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
    refresh_loop_frames();  // at the frame rate of the pair now shown; the rest of the loop's row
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
        update_worst_row();  // hidden: the list's pair is gone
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
    // A still FFmpeg makes from the file leaves out H.274's grain where the
    // scores have it (only VVdeC adds it as it should); one from VVdeC's
    // pictures (still_from_the_app) has it, as Video Compare's player does.
    const VideoInfo& shown = frame_video_info(comparison, showing_source_ ? FrameSide::source : FrameSide::distorted);
    const bool grain_not_shown =
        !is_video_mode() && only_the_app_adds(effective_film_grain(shown)) && !still_from_the_app(shown);
    const QString note =
        grain_not_shown ? QString::fromUtf8(" \xC2\xB7 ") + app::tr("film grain not shown in stills") : QString();
    const QString dash = QString::fromUtf8(" \xE2\x80\x94 ");
    showing_label->set_text_or_shorter(side + dash + name + note, side + dash + shorter + note);
    update_worst_row();  // shown for the list's pair only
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
    // Rich text, for the metric chosen in bold: the rest escaped.
    QStringList parts{app::tr("Frame {frame:,}", {{"frame", frame_}}).toHtmlEscaped(),
                      qt_text(format_hms(seconds, 3)).toHtmlEscaped(), score_text(*entry)};
    if (is_video_mode()) {
        parts.append(concise_playback_status().toHtmlEscaped());
    }
    if (comparison.auto_crop_pending) {
        // Said, rather than showing frames that look cropped and are not:
        // auto black bars are measured during a run, and until then these
        // are the raw frames.
        parts.append((crop_detections_.contains(pair_key(*entry))
                          ? app::tr("detecting black bars\xE2\x80\xA6")
                          : app::tr("black bars not detected yet \xE2\x80\x94 shown uncropped"))
                         .toHtmlEscaped());
    }
    // Three spaces each side, as the plain line had: rich text keeps only one
    // of a run of ordinary spaces, so two are no-break spaces (and the line
    // still breaks at the third).
    detail_label->set_text(parts.join(QString::fromUtf8("\xC2\xA0\xC2\xA0 \xC2\xB7 \xC2\xA0\xC2\xA0")));
}

QString FrameComparePanel::score_text(const FrameComparisonEntry& entry) const {
    // What this frame scored, or why there is no number to show.
    if (!entry.scores) {
        return app::tr("No scores loaded").toHtmlEscaped();
    }
    const std::string chosen = shown_metric(entry);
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
        // Where the line wraps, a metric's name and score stay together.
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
    // The display's HDR state again; whether it changed.
    const std::optional<platform::DisplayHdrInfo> found = window_display_hdr(window());
    if (!found && !display_retried_) {
        display_retried_ = true;
        display_timer_->start();
    }
    // A display not found for a moment (the window between screens) keeps
    // the state known before.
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
    // How the frame's colours are shown.
    const FrameComparisonEntry* entry = current_entry();
    if (entry == nullptr) {
        return;
    }
    const VideoInfo& info = frame_video_info(entry->comparison, shown_side());
    const std::optional<std::string> kind = hdr_kind(info);
    const bool video = is_video_mode();
    // FFmpeg's playback (the fallback) is an SDR preview, never native.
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

// ------------------------------------------------------------------- decoding

std::optional<FrameComparePanel::CacheKey> FrameComparePanel::cache_key(FrameSide side) const {
    const FrameComparisonEntry* entry = current_entry();
    if (entry == nullptr) {
        return std::nullopt;
    }
    const FrameComparison& comparison = entry->comparison;
    const PreviewColorSettings colors = color_settings();
    const VideoInfo& info = frame_video_info(comparison, side);
    // The video's own frame (the leads: video_frame), so that a lead changed shows its new picture.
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
    // The current frame, extracted first if need be; a pair that plays is
    // the playback view's.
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
            // Not frames placed by a guessed frame rate: what runs say instead.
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
            // Without the keys: shown at each step to a frame not kept yet,
            // they would flash between the frames.
            viewer->set_message(shown_side() == FrameSide::source
                                    ? app::tr("Loading source frame {frame:,}\xE2\x80\xA6", {{"frame", frame_}})
                                    : app::tr("Loading test frame {frame:,}\xE2\x80\xA6", {{"frame", frame_}}),
                                false);
        }
    }
    seek_timer_->start();
}

bool FrameComparePanel::show_kept_frame(const CacheKey& key) {
    // The frame kept for `key`, or why there is none: true where it is shown.
    const auto found = std::find_if(cache_.begin(), cache_.end(), [&key](const auto& item) { return item.first == key; });
    if (found != cache_.end()) {
        std::pair<CacheKey, QImage> item = *found;  // kept as the newest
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
    // Extracts the current frame of each side not kept yet, the side shown
    // first.
    const FrameComparisonEntry* entry = current_entry();
    if (entry == nullptr || !on_screen_ || is_video_mode()) {
        return;
    }
    if (untimed_pair_problem(entry->comparison.source_info, entry->comparison.distorted_info)) {
        show_or_request();  // its explanation, and no frames to extract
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
        // Only the other side is still to come: nothing would draw this one,
        // kept since it was last shown, and the last frame would stay under
        // this frame's label.
        show_kept_frame(*cache_key(preferred));
    }
    cancel_frame_extracts();
    // `this` is only handed to the calls posted, which run on the window's
    // thread while the panel is there (tasks_); so for each task below.
    frame_extract_ = tasks_.run(
        pool_, TaskPool::When::now,
        [this, job = FrameExtractJob{generation_, host_.ffmpeg(), entry->comparison, frame_, std::move(sides),
                                     color_settings()}](const BackgroundTasks::Post& post, const CancelToken& cancel) {
            extract_frames(job, this, post, cancel);
        });
}

// -------------------------------------------------------------- black bars

FrameComparisonEntry FrameComparePanel::apply_auto_crop(const FrameComparisonEntry& entry) const {
    // The pair with its black bars, once they are known.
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
    // Starts detecting the shown pair's black bars, unless known or under
    // way. Those of pairs no longer shown are cancelled: stepping through
    // pairs left one reading both videos per pair passed, and past the
    // pool's limit they held up its other work (saved scores looked up).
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
        // Normally applied by set_runs, but an entry may have been replaced
        // while a result arrived.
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
    // Both files' boxes known: the compared boxes at once, unless they need
    // pictures decoded (then in the task, which detects nothing).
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
    // FileChecks' reread: on the pool, as a file on a busy share can take a
    // few hundred milliseconds to answer.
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
    // Asks nothing of the disk. A resolution test's files are not asked
    // about for its still frames.
    const FrameComparisonEntry* entry = current_entry();
    if (entry == nullptr || entry->comparison.resample_target) {
        return true;
    }
    return file_checks_.known_found(frame_input_path(entry->comparison, FrameSide::source)) &&
           file_checks_.known_found(frame_input_path(entry->comparison, FrameSide::distorted));
}

void FrameComparePanel::watch_missing_files() {
    // A file put back is otherwise seen only at the next tab switch
    // (FileChecks forgets a missing file; nothing asks while the tab sits).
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
        missing_timer_->stop();  // another pair is shown: its own watch, if it needs one
        return;
    }
    if (current_files_known()) {
        missing_files_looked_at();  // found by another ask meanwhile
        return;
    }
    file_checks_.look_again(frame_input_path(entry->comparison, FrameSide::source));
    file_checks_.look_again(frame_input_path(entry->comparison, FrameSide::distorted));
}

void FrameComparePanel::missing_files_looked_at() {
    // Both of the watched pair's files there: shown again, as showEvent does.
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
    // Keeps each file's own black bars and the pair's compared boxes, and
    // shows the pair cropped if it is still that pair.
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
            // Loading the pair again would restart every decoder for nothing,
            // buffering for a second or so mid-playback.
            if (previous && previous->auto_crop_pending &&
                VideoCompareView::crops_change_nothing(*previous, current->comparison)) {
                return;  // the pair playing already shows what the crops give
            }
            load_current_video(playing);
        } else {
            show_or_request();
        }
    }
}

void FrameComparePanel::cancel_crop_detections(const std::optional<PairKey>& keep) {
    // A cancelled detection ends with no answer: it no longer counts as under
    // way, so the pair shown again starts its detection anew (left under
    // way, it said "detecting black bars" for good and found none).
    std::erase_if(crop_detections_, [&keep](auto& item) {
        if (keep && item.first == *keep) {
            return false;
        }
        item.second.cancel.cancel();
        return true;
    });
}

void FrameComparePanel::on_frame_ready(int generation, int side, const QImage& image) {
    // Keeps an extracted frame, and shows it if it is the side shown.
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
    // Says why a frame could not be extracted.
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
