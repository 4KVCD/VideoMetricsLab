// Video Compare's tools for looking at a dip (issue #24): stepping through
// the Worst Frames tab's Worst frames list, looping playback around a frame, and
// saving a frame's stills.
#include <QButtonGroup>
#include <QCheckBox>
#include <QDoubleSpinBox>
#include <QFontMetrics>
#include <QHBoxLayout>
#include <QLabel>
#include <QPushButton>
#include <QSignalBlocker>
#include <QSpinBox>
#include <QTabBar>

#include <algorithm>
#include <cmath>
#include <utility>

#include "frame_compare_panel.h"
#include "i18n.h"
#include "key_bindings.h"
#include "shortcuts.h"
#include "theme.h"
#include "video_compare_view.h"
#include "vml/metrics.h"
#include "window_helpers.h"

namespace vml::app {

namespace {

// The loop's seconds before and after its frame: the spin boxes' limits,
// to the millisecond. None before or after is the frame alone on that side
// (loop_restart keeps the loop at least a frame long).
constexpr double loop_seconds_minimum = 0.0;
constexpr double loop_seconds_maximum = 30.0;
constexpr double default_loop_seconds = 1.0;
constexpr int loop_seconds_decimals = 3;
constexpr double loop_seconds_step = 0.1;

// `text` with each digit replaced by its script's widest digit in `metrics`:
// as wide as any number with as many digits is drawn. In a font whose digits
// differ in width (macOS's system font), the largest number is not always the
// widest: "119" is narrower than "108".
QString widest_digits(QString text, const QFontMetrics& metrics) {
    for (QChar& character : text) {
        const int value = character.digitValue();
        if (value < 0) {
            continue;
        }
        const char16_t zero = static_cast<char16_t>(character.unicode() - value);
        QChar widest(zero);
        for (char16_t digit = 1; digit <= 9; ++digit) {
            const QChar candidate(static_cast<char16_t>(zero + digit));
            if (metrics.horizontalAdvance(candidate) > metrics.horizontalAdvance(widest)) {
                widest = candidate;
            }
        }
        character = widest;
    }
    return text;
}

}  // namespace

long long loop_start(long long centre, double before, double fps) {
    return std::max(0LL, centre - std::llround(before * std::max(0.0, fps)));
}

std::optional<long long> loop_restart(long long frame, long long centre, double before, double after, double fps,
                                      long long last) {
    if (fps <= 0) {
        return std::nullopt;
    }
    const auto [first, end] = loop_frames(centre, before, after, fps, last);
    return frame > end ? std::optional(first) : std::nullopt;
}

std::pair<long long, long long> loop_frames(long long centre, double before, double after, double fps,
                                            long long last) {
    const long long first = loop_start(centre, before, fps);
    // At least a frame long, though it may then reach the last frame, where
    // playback stops (restart_loop_at_end starts it again).
    const long long end = std::max(first + 1, std::min(centre + std::llround(after * std::max(0.0, fps)), last - 1));
    return {first, end};
}

// ------------------------------------------------------------ Export frame as PNG

void FrameComparePanel::save_stills(const StillSaveJob& job, FrameComparePanel* panel,
                                    const BackgroundTasks::Post& post, const CancelToken& cancel) {
    // As the tab shows still frames on an SDR display: HDR mapped to SDR white
    // (100 nits), SDR as it is. The display's own HDR state is left out, as
    // the file outlives it.
    const PreviewColorSettings colors{job.mode, std::nullopt, std::nullopt};
    QStringList written;
    const int total = static_cast<int>(job.pairs.size());
    for (int index = 0; index < total; ++index) {
        if (cancel.cancelled()) {
            break;  // stopped: the pairs written are kept
        }
        try {
            for (const std::filesystem::path& file :
                 write_still_pair(job.ffmpeg, job.comparison, job.pairs[static_cast<std::size_t>(index)], job.folder,
                                  job.size, colors, job.metric_score, cancel)) {
                written.append(text_of(file));
            }
        } catch (const Cancelled&) {
            break;
        } catch (const std::exception& error) {
            // The core's English, in the window's words.
            const QString what = tr_message(QString::fromUtf8(error.what()));
            const QString at = total > 1 ? app::tr("Pair {number} of {count}: {error}",
                                                   {{"number", index + 1}, {"count", total}, {"error", what}})
                                         : what;
            post([panel, at, written] {
                emit panel->still_failed(written.isEmpty()
                                             ? at
                                             : at + QStringLiteral("\n") +
                                                   ntr("{count} file was saved before it.",
                                                       "{count} files were saved before it.", written.size()));
            });
            return;
        }
        post([panel, done = index + 1, total] { emit panel->stills_progress(done, total); });
    }
    // Stopped before any was written: nothing to say (stills_finished ends it).
    if (!written.isEmpty() || !cancel.cancelled()) {
        post([panel, written] { emit panel->still_saved(written); });
    }
}

// ------------------------------------------------------------ the row

// The metric pills, then Previous / Next worst with where the list is, each
// on a line of their own while a scored pair is shown, then the loop's
// sentence: centred, as the controls above and the frame's line below are.
// (On one line, they asked for more room than the window has at its usual
// sizes.)
void FrameComparePanel::add_inspect_row(QBoxLayout* root) {
    // The pair's metrics as pills, as Worst Frames' bar has them: the metric
    // stepped through, marked on the timeline and first in the frame's line.
    metric_row_ = new QWidget;
    metric_row_->setObjectName("compareMetricRow");
    auto* metrics = new QHBoxLayout(metric_row_);
    metrics->setContentsMargins(0, 0, 0, 0);
    metrics->addWidget(new QLabel(app::tr("Metric")));
    metric_bar_ = new WatchedTabBar(metric_row_);
    metric_bar_->hide();
    metric_pills_ = new TabPills(metric_bar_);
    metric_pills_->setAccessibleName(app::tr("Metrics"));
    step_by_ctrl_page(metric_bar_, metric_pills_);  // Ctrl+PgDn and PgUp, as on Metric Graphs
    connect(metric_bar_, &QTabBar::currentChanged, this, [this](int index) {
        if (index < 0) {
            return;
        }
        metric_key_ = metric_bar_->tabData(index).toString().toStdString();
        follow_handed_ = false;  // chosen: the one preferred
        update_worst_row();
        update_frame_line();
        emit metric_chosen(metric_key_);
    });
    metrics->addWidget(metric_pills_, 1);
    metric_row_->hide();
    root->addWidget(metric_row_);

    worst_row_ = new QWidget;
    auto* worst = new QHBoxLayout(worst_row_);
    worst->setContentsMargins(0, 0, 0, 0);
    worst->addStretch(1);
    // Worst frames | Weak segments: what Previous / Next worst step through.
    worst_frames_choice = new QPushButton(app::tr("Worst frames"));
    weak_segments_choice = new QPushButton(app::tr("Weak segments"));
    // A row of segments, as Settings' Theme: the one picked raised.
    auto* kinds_row = new QWidget;
    theme::set_role(kinds_row, "segments");
    auto* kinds_layout = new QHBoxLayout(kinds_row);
    kinds_layout->setContentsMargins(3, 3, 3, 3);
    kinds_layout->setSpacing(2);
    auto* kinds = new QButtonGroup(worst_row_);
    for (QPushButton* choice : {worst_frames_choice, weak_segments_choice}) {
        choice->setCheckable(true);
        kinds->addButton(choice);
        kinds_layout->addWidget(choice);
    }
    worst->addWidget(kinds_row);
    worst_frames_choice->setChecked(true);
    worst_frames_choice->setToolTip(
        app::tr("Previous worst and Next worst step through the worst frame of each dip of the metric chosen above."));
    weak_segments_choice->setToolTip(
        app::tr("Previous worst and Next worst step through the weak segments in time order, each at its worst "
                "frame by the metric chosen above. The segments are those of the rules handed over from the Worst "
                "Frames tab, or of the profile in use."));
    connect(weak_segments_choice, &QPushButton::toggled, this, [this](bool on) { set_segments_stepped(on); });
    worst->addSpacing(12);
    previous_worst_button = new QPushButton(app::tr("Previous worst"));
    connect(previous_worst_button, &QPushButton::clicked, this, [this] { step_worst(-1); });
    worst_label = new QLabel;
    next_worst_button = new QPushButton(app::tr("Next worst"));
    connect(next_worst_button, &QPushButton::clicked, this, [this] { step_worst(1); });
    for (QWidget* widget : std::initializer_list<QWidget*>{previous_worst_button, worst_label, next_worst_button}) {
        worst->addWidget(widget);  // their tooltips: show_worst_tips
    }
    worst->addStretch(1);
    worst_row_->hide();
    root->addWidget(worst_row_);

    auto* row = new QHBoxLayout;
    row->addStretch(1);

    // A sentence (issue #201): "Loop around frame N: from [s = frames]
    // before to [s = frames] after (looping frames a-b)", its numbers kept
    // up by refresh_loop_text.
    loop_checkbox = new QCheckBox;
    loop_checkbox->setToolTip(app::tr("Plays the seconds around the frame you went to, again and again: Play starts "
                                      "them from the beginning."));
    connect(loop_checkbox, &QCheckBox::toggled, this, [this](bool on) {
        on_loop_toggled(on);
        emit loop_changed(on);
    });
    // Each side in seconds, to the millisecond, and in frames of the pair
    // shown: either one typed sets the other (refresh_loop_frames). The
    // seconds are what is saved, and what the loop plays.
    const auto seconds_spin = [this] {
        auto* spin = new QDoubleSpinBox;
        spin->setRange(loop_seconds_minimum, loop_seconds_maximum);
        spin->setSingleStep(loop_seconds_step);
        spin->setDecimals(loop_seconds_decimals);
        spin->setValue(default_loop_seconds);
        spin->setSuffix(QStringLiteral(" s"));
        spin->setKeyboardTracking(false);
        connect(spin, &QDoubleSpinBox::valueChanged, this, [this] {
            refresh_loop_frames();
            emit loop_seconds_changed(loop_before_spin->value(), loop_after_spin->value());
        });
        return spin;
    };
    const auto frames_spin = [this](QDoubleSpinBox* seconds) {
        auto* spin = new QSpinBox;
        spin->setSuffix(app::tr(" frames"));
        spin->setKeyboardTracking(false);
        connect(spin, &QSpinBox::valueChanged, this, [this, seconds](int frames) {
            const double fps = loop_fps();
            if (fps > 0) {
                seconds->setValue(static_cast<double>(frames) / fps);  // to its millisecond
            }
        });
        return spin;
    };
    loop_before_spin = seconds_spin();
    loop_after_spin = seconds_spin();
    loop_before_frames_spin = frames_spin(loop_before_spin);
    loop_after_frames_spin = frames_spin(loop_after_spin);
    // Their tooltips say more; these say which box a screen reader is on.
    loop_before_spin->setAccessibleName(app::tr("Loop: seconds before"));
    loop_before_frames_spin->setAccessibleName(app::tr("Loop: frames before"));
    loop_after_spin->setAccessibleName(app::tr("Loop: seconds after"));
    loop_after_frames_spin->setAccessibleName(app::tr("Loop: frames after"));
    // Each side's seconds and frames one value: the two boxes side by side
    // with "=" between.
    const auto pair = [](QWidget* seconds, QWidget* frames) {
        auto* joined = new QWidget;
        auto* layout = new QHBoxLayout(joined);
        layout->setContentsMargins(0, 0, 0, 0);
        layout->setSpacing(4);
        layout->addWidget(seconds);
        layout->addWidget(new QLabel(QStringLiteral("=")));
        layout->addWidget(frames);
        return joined;
    };
    loop_from_label = new QLabel(app::tr("from"));
    loop_before_to_label = new QLabel(app::tr("before to"));
    loop_after_label = new QLabel(app::tr("after"));
    loop_range_label = new QLabel;
    theme::style(loop_range_label, "color: {muted};");
    row->addWidget(loop_checkbox);
    row->addWidget(loop_from_label);
    row->addWidget(pair(loop_before_spin, loop_before_frames_spin));
    row->addWidget(loop_before_to_label);
    row->addWidget(pair(loop_after_spin, loop_after_frames_spin));
    row->addWidget(loop_after_label);
    row->addWidget(loop_range_label);
    row->addStretch(1);
    root->addLayout(row);
}

// ------------------------------------------------------------ worst frames

void FrameComparePanel::set_worst_list(WorstFrameList list, std::size_t index) {
    if (list.stops.empty()) {
        clear_worst_list();
        return;
    }
    handed_stop_ = list.stops[std::min(index, list.stops.size() - 1)];
    // The pills show the list's metric while its pair is, without changing
    // the metric preferred elsewhere (follow_handed_), and the choice its kind.
    follow_handed_ = !list.key.empty();
    segments_ = list.kind == WorstFrameList::Kind::segments;
    {
        const QSignalBlocker blocker(weak_segments_choice);
        (segments_ ? weak_segments_choice : worst_frames_choice)->setChecked(true);
    }
    // The scores it was found in: the pair's now (the window opened it first).
    const FrameComparisonEntry* entry = current_entry();
    handed_from_ = entry != nullptr && entry->identity == list.identity ? entry->scores
                                                                        : std::shared_ptr<const ComparisonResult>();
    handed_ = std::move(list);
    worst_list_.reset();  // made again from the one handed over
    update_worst_row();
    update_frame_line();
}

void FrameComparePanel::clear_worst_list() {
    handed_.reset();
    handed_stop_.reset();
    follow_handed_ = false;
    worst_list_.reset();
    update_worst_row();
}

void FrameComparePanel::prefer_metric(const std::string& key) {
    if (key.empty() || (key == metric_key_ && !follow_handed_)) {
        return;
    }
    metric_key_ = key;
    follow_handed_ = false;
    update_worst_row();
    update_frame_line();
}

void FrameComparePanel::set_worst_count(int count) {
    const auto wanted = static_cast<std::size_t>(std::max(1, count));
    if (wanted != worst_count_) {
        worst_count_ = wanted;
        if (worst_list_ && worst_list_->kind == WorstFrameList::Kind::worst &&
            !(handed_ && worst_list_->identity == handed_->identity && worst_list_->kind == handed_->kind)) {
            worst_list_.reset();  // a list made here: made again with the new count
        }
        update_worst_row();
    }
}

void FrameComparePanel::set_segment_rules(SegmentRules rules) {
    segment_rules_ = std::move(rules);
    if (worst_list_ && worst_list_->kind == WorstFrameList::Kind::segments &&
        !(handed_ && handed_->identity == worst_list_->identity && handed_->kind == worst_list_->kind)) {
        worst_list_.reset();  // found by the profile's rules: found again
    }
    update_worst_row();
}

void FrameComparePanel::set_segments_stepped(bool segments) {
    if (segments == segments_) {
        return;
    }
    segments_ = segments;
    {
        const QSignalBlocker blocker(weak_segments_choice);
        (segments_ ? weak_segments_choice : worst_frames_choice)->setChecked(true);
    }
    update_worst_row();
}

std::string FrameComparePanel::shown_metric(const FrameComparisonEntry& entry) const {
    if (!entry.scores) {
        return {};
    }
    const std::vector<std::string> keys = metric_keys(*entry.scores);
    if (keys.empty()) {
        return {};
    }
    const auto has = [&keys](const std::string& key) { return std::find(keys.begin(), keys.end(), key) != keys.end(); };
    if (follow_handed_ && handed_ && handed_->identity == entry.identity && has(handed_->key)) {
        return handed_->key;
    }
    return has(metric_key_) ? metric_key_ : keys.front();
}

void FrameComparePanel::step_worst(int direction) {
    if (!worst_list_ || worst_list_->stops.empty()) {
        return;
    }
    // Not yet on a stop: Next goes to the first (the worst), Previous nowhere.
    const long long next = worst_index_ ? static_cast<long long>(*worst_index_) + direction : (direction > 0 ? 0 : -1);
    if (next < 0 || next >= static_cast<long long>(worst_list_->stops.size())) {
        return;
    }
    worst_index_ = static_cast<std::size_t>(next);
    // Where the list handed over was left: its segments' place whatever the
    // metric (the same segments), its worst frames' for its own metric.
    if (handed_ && handed_->identity == worst_list_->identity && handed_->kind == worst_list_->kind &&
        (worst_list_->kind == WorstFrameList::Kind::segments || handed_->key == worst_list_->key)) {
        handed_stop_ = worst_list_->stops[*worst_index_];
    }
    const WorstFrameList::Stop& stop = worst_list_->stops[*worst_index_];
    if (open_at(worst_list_->identity, stop.frame) == OpenAt::shown) {
        emit worst_stop_shown(worst_list_->identity, worst_list_->key, static_cast<int>(stop.frame),
                              worst_list_->kind == WorstFrameList::Kind::segments);
    }
    update_worst_row();
}

namespace {

// `list` without the stops past `last` (the frames the tab offers end at its
// shortest pair's), `index` kept on the same stop where it is still there.
void drop_past(WorstFrameList& list, std::optional<std::size_t>& index, long long last) {
    const std::optional<long long> on = index && *index < list.stops.size() ? std::optional(list.stops[*index].frame)
                                                                            : std::nullopt;
    std::erase_if(list.stops, [last](const WorstFrameList::Stop& stop) { return stop.frame > last; });
    index.reset();
    for (std::size_t each = 0; on && each < list.stops.size(); ++each) {
        if (list.stops[each].frame == *on) {
            index = each;
        }
    }
}

// Where `stop` is in `list`: a segment by its frames, a worst frame by its frame.
std::optional<std::size_t> place_of(const WorstFrameList& list, const std::optional<WorstFrameList::Stop>& stop) {
    for (std::size_t each = 0; stop && each < list.stops.size(); ++each) {
        const WorstFrameList::Stop& candidate = list.stops[each];
        if (list.kind == WorstFrameList::Kind::segments
                ? candidate.first == stop->first && candidate.last == stop->last
                : candidate.frame == stop->frame) {
            return each;
        }
    }
    return std::nullopt;
}

// The same segments, stop by stop.
bool same_segments(const WorstFrameList& a, const WorstFrameList& b) {
    return a.stops.size() == b.stops.size() &&
           std::equal(a.stops.begin(), a.stops.end(), b.stops.begin(), [](const auto& x, const auto& y) {
               return x.first == y.first && x.last == y.last;
           });
}

}  // namespace

// The pills and the list's controls: shown while the pair shown is scored.
// Its list is the one handed over where that is its pair, metric and kind's,
// else one made here: worst first, by Worst Frames' count (and the range the
// list handed over for the pair was found in), or the weak segments in time
// order by the rules handed over or the profile's. Made again where the
// pair's scores change, and without the stops past the tab's last frame.
void FrameComparePanel::update_worst_row() {
    const FrameComparisonEntry* entry = current_entry();
    if (entry != nullptr && handed_ && handed_->identity == entry->identity && handed_from_.lock() != entry->scores) {
        // New scores for the pair (a run's next piece, saved scores read):
        // the list handed over was found in the old ones.
        handed_.reset();
        handed_stop_.reset();
        follow_handed_ = false;
    }
    const std::string key = entry != nullptr ? shown_metric(*entry) : std::string();
    metric_row_->setVisible(!key.empty());
    worst_row_->setVisible(!key.empty());
    if (key.empty()) {
        worst_list_.reset();
        worst_index_.reset();
        timeline->set_marks({});
        return;
    }
    // The pills: the pair's metrics, `key` chosen. Made again only where they
    // change: this runs at each frame shown.
    const std::vector<std::string> keys = metric_keys(*entry->scores);
    bool same = metric_bar_->count() == static_cast<int>(keys.size());
    for (int tab = 0; same && tab < metric_bar_->count(); ++tab) {
        same = metric_bar_->tabData(tab).toString().toStdString() == keys[static_cast<std::size_t>(tab)];
    }
    const int chosen = static_cast<int>(std::find(keys.begin(), keys.end(), key) - keys.begin());
    if (!same || metric_bar_->currentIndex() != chosen) {
        {
            const QSignalBlocker blocker(metric_bar_);
            if (!same) {
                while (metric_bar_->count() > 0) {
                    metric_bar_->removeTab(0);
                }
                for (const std::string& each : keys) {
                    const int tab = metric_bar_->addTab(qt_text(metric_definition(each).short_label));
                    metric_bar_->setTabData(tab, qt_text(each));
                }
            }
            metric_bar_->setCurrentIndex(chosen);
        }
        metric_pills_->rebuild();  // the bar's signals were blocked
    }
    // The list, made again where it is another pair's, scores', metric's or kind's.
    const auto kind = segments_ ? WorstFrameList::Kind::segments : WorstFrameList::Kind::worst;
    const long long last = last_frame();
    if (!worst_list_ || worst_list_->identity != entry->identity || made_from_.lock() != entry->scores ||
        worst_list_->key != key || worst_list_->kind != kind) {
        const bool handed = handed_ && handed_->identity == entry->identity && handed_->kind == kind;
        std::optional<WorstFrameList> before = std::move(worst_list_);
        const std::optional<std::size_t> index_before = worst_index_;
        if (handed && handed_->key == key) {
            worst_list_ = *handed_;
            worst_index_ = place_of(*worst_list_, handed_stop_);
        } else if (segments_) {
            worst_list_ = segment_list(entry->identity, *entry->scores,
                                       handed ? handed_->rules : segment_rules_for(*entry->scores, segment_rules_, key),
                                       key);
            worst_index_.reset();  // Next goes to the first
        } else {
            // Only the frames the tab offers, within the range handed over.
            std::pair<int, int> range{0, static_cast<int>(std::max(0LL, last))};
            if (handed && handed_->range) {
                range = {std::max(range.first, handed_->range->first), std::min(range.second, handed_->range->second)};
            }
            worst_list_ = worst_frame_list(entry->identity, *entry->scores, key, handed ? handed_->count : worst_count_,
                                           range);
            worst_index_.reset();  // Next goes to its worst
        }
        drop_past(*worst_list_, worst_index_, last);
        // Another metric's worst frames of the same segments: the same place.
        if (segments_ && before && before->kind == kind && before->identity == entry->identity && index_before &&
            !worst_index_ && same_segments(*before, *worst_list_)) {
            worst_index_ = index_before;
        }
        made_from_ = entry->scores;
        fit_worst_label(key);
    }
    std::vector<int> marks;
    for (const WorstFrameList::Stop& stop : worst_list_->stops) {
        marks.push_back(static_cast<int>(stop.frame));
    }
    timeline->set_marks(std::move(marks));
    const std::size_t count = worst_list_->stops.size();
    if (segments_) {
        if (count == 0) {
            worst_label->setText(app::tr("No weak segments by the rules"));
        } else if (worst_index_) {
            const WorstFrameList::Stop& stop = worst_list_->stops[*worst_index_];
            worst_label->setText(app::tr("Segment {number} of {count}: frames {first:,}\xE2\x80\x93{last:,}",
                                         {{"number", *worst_index_ + 1},
                                          {"count", count},
                                          {"first", stop.first},
                                          {"last", stop.last}}));
        } else {
            worst_label->setText(ntr("{count} weak segment", "{count} weak segments", static_cast<long long>(count)));
        }
    } else if (count == 0) {
        worst_label->setText(app::tr("No worst frames: {metric} has no scores here",
                                     {{"metric", worst_list_->metric}}));
    } else if (worst_index_) {
        worst_label->setText(app::tr("Worst {number} of {count}: {metric} {score}",
                                     {{"number", *worst_index_ + 1},
                                      {"count", count},
                                      {"metric", worst_list_->metric},
                                      {"score", worst_list_->stops[*worst_index_].score}}));
    } else {
        worst_label->setText(ntr("{count} worst frame: {metric}", "{count} worst frames: {metric}",
                                 static_cast<long long>(count), {{"metric", worst_list_->metric}}));
    }
    previous_worst_button->setEnabled(worst_index_ && *worst_index_ > 0);
    next_worst_button->setEnabled(count > 0 && (!worst_index_ || *worst_index_ + 1 < count));
    show_worst_tips();
}

// The label as wide as the widest of its texts for the pair and `key`, in
// either kind: choosing the kind or stepping changes its text, and the row,
// centred, would move the buttons under the pointer.
void FrameComparePanel::fit_worst_label(const std::string& key) {
    const QFontMetrics metrics = worst_label->fontMetrics();
    const QString metric = qt_text(metric_definition(key).label);
    const long long last = std::max(last_frame(), 0LL);
    const long long many = std::max<long long>({static_cast<long long>(worst_count_), static_cast<long long>(worst_list_->stops.size()), 999});
    QString score;
    for (const WorstFrameList::Stop& stop : worst_list_->stops) {
        score = stop.score.size() > score.size() ? stop.score : score;
    }
    score = score.isEmpty() ? QStringLiteral("100.00") : score;
    int widest = 0;
    for (const QString& text :
         {app::tr("Worst {number} of {count}: {metric} {score}",
                  {{"number", many}, {"count", many}, {"metric", metric}, {"score", score}}),
          ntr("{count} worst frame: {metric}", "{count} worst frames: {metric}", many, {{"metric", metric}}),
          app::tr("No worst frames: {metric} has no scores here", {{"metric", metric}}),
          app::tr("Segment {number} of {count}: frames {first:,}\xE2\x80\x93{last:,}",
                  {{"number", many}, {"count", many}, {"first", last}, {"last", last}}),
          ntr("{count} weak segment", "{count} weak segments", many), app::tr("No weak segments by the rules")}) {
        widest = std::max(widest, metrics.horizontalAdvance(widest_digits(text, metrics)));
    }
    worst_label->setMinimumWidth(widest);
    worst_label->setAlignment(Qt::AlignCenter);
}

// The tooltips of Previous / Next worst and the label: what they step
// through now, with each key under it.
void FrameComparePanel::show_worst_tips() {
    const QString tip =
        segments_ ? app::tr("Steps through the weak segments in time order, each at its worst frame by the metric "
                            "chosen above.")
                  : app::tr("Steps through the worst frame of each dip of the metric chosen above, as the Worst Frames "
                            "tab finds them.");
    if (worst_label->toolTip() == tip) {
        return;  // as they are: this runs at each frame shown
    }
    worst_label->setToolTip(tip);
    for (const auto& [button, id] :
         {std::pair{previous_worst_button, "previous_worst"}, std::pair{next_worst_button, "next_worst"}}) {
        set_tip_before_shortcut(button, tip);
        const std::vector<QKeySequence> keys = keys_for(id);
        show_shortcut_in_tip(button, keys.empty() ? QKeySequence() : keys.front(), !keys.empty());
    }
}

// ------------------------------------------------------------ the loop

void FrameComparePanel::set_loop_seconds(double before, double after) {
    {
        const QSignalBlocker before_blocker(loop_before_spin);
        const QSignalBlocker after_blocker(loop_after_spin);
        loop_before_spin->setValue(before);
        loop_after_spin->setValue(after);
    }
    refresh_loop_frames();
}

void FrameComparePanel::set_loop_on(bool on) {
    // As it was left: no loop starts (none is playing yet); the next frame
    // gone to is its centre.
    {
        const QSignalBlocker blocker(loop_checkbox);
        loop_checkbox->setChecked(on);
    }
    refresh_loop_text();
}

double FrameComparePanel::loop_fps() const {
    const FrameComparisonEntry* entry = current_entry();
    return entry != nullptr ? entry->comparison.fps : 0.0;
}

void FrameComparePanel::refresh_loop_frames() {
    // The frame boxes show the seconds in the pair's frames, rounded as the
    // loop rounds them (loop_start), and reach as far as the seconds do. A
    // pair of no known frame rate leaves them empty, and they can't be used.
    const double fps = loop_fps();
    for (const auto& [seconds, frames] : {std::pair{loop_before_spin, loop_before_frames_spin},
                                          std::pair{loop_after_spin, loop_after_frames_spin}}) {
        const QSignalBlocker blocker(frames);
        if (fps <= 0) {
            frames->setRange(0, 0);
            frames->setSpecialValueText(QString::fromUtf8("\xE2\x80\x94"));  // an em dash: no frames
            frames->setValue(0);
            frames->setEnabled(false);
            continue;
        }
        frames->setSpecialValueText(QString());
        frames->setRange(static_cast<int>(std::llround(loop_seconds_minimum * fps)),
                         static_cast<int>(std::llround(loop_seconds_maximum * fps)));
        frames->setValue(static_cast<int>(std::llround(seconds->value() * fps)));
    }
    refresh_loop_text();
}

void FrameComparePanel::refresh_loop_text() {
    // Usable while ticked; the tick box itself while the pair can play.
    const bool usable = loop_checkbox->isEnabled() && loop_checkbox->isChecked();
    for (QWidget* widget : std::initializer_list<QWidget*>{loop_from_label, loop_before_spin, loop_before_to_label,
                                                          loop_after_spin, loop_after_label, loop_range_label}) {
        widget->setEnabled(usable);
    }
    const double fps = loop_fps();
    loop_before_frames_spin->setEnabled(usable && fps > 0);
    loop_after_frames_spin->setEnabled(usable && fps > 0);
    const QString centre = app::tr("Loop around frame {frame:,}:", {{"frame", loop_centre_}});
    // As wide as any frame of the video would make it: the row stays put as
    // the frame changes (it is centred). The box's own size with the widest
    // text, one measurement rather than a sum: a sum of separately rounded
    // widths, two of them of the frame shown, came out a pixel apart from
    // frame to frame where digits' advances are fractions of a pixel (macOS,
    // #242).
    const QString widest = widest_digits(
        app::tr("Loop around frame {frame:,}:", {{"frame", std::max(loop_centre_, last_frame())}}),
        loop_checkbox->fontMetrics());
    loop_checkbox->setText(widest);
    const int widest_width = loop_checkbox->sizeHint().width();
    loop_checkbox->setText(centre);
    loop_checkbox->setMinimumWidth(widest_width);
    const QString before_tip = app::tr("How far before frame {frame:,} the loop starts. Type seconds or frames: the "
                                       "other follows.",
                                       {{"frame", loop_centre_}});
    const QString after_tip = app::tr("How far after frame {frame:,} the loop ends. Type seconds or frames: the "
                                      "other follows.",
                                      {{"frame", loop_centre_}});
    for (QWidget* widget : std::initializer_list<QWidget*>{loop_before_spin, loop_before_frames_spin}) {
        widget->setToolTip(before_tip);
    }
    for (QWidget* widget : std::initializer_list<QWidget*>{loop_after_spin, loop_after_frames_spin}) {
        widget->setToolTip(after_tip);
    }
    if (fps <= 0 || current_entry() == nullptr) {
        loop_range_label->clear();
        timeline->set_band(std::nullopt);
        return;
    }
    const auto [first, last] =
        loop_frames(loop_centre_, loop_before_spin->value(), loop_after_spin->value(), fps, last_frame());
    loop_range_label->setText(
        app::tr("(looping frames {first:,}\xE2\x80\x93{last:,})", {{"first", first}, {"last", last}}));
    // As wide as the widest range the video has, for the same reason.
    const long long widest_frame = std::max(last_frame(), 0LL);
    loop_range_label->setMinimumWidth(loop_range_label->fontMetrics().horizontalAdvance(widest_digits(
        app::tr("(looping frames {first:,}\xE2\x80\x93{last:,})", {{"first", widest_frame}, {"last", widest_frame}}),
        loop_range_label->fontMetrics())));
    // The band only while the loop is on: what will repeat.
    timeline->set_band(usable ? std::optional(std::pair(static_cast<int>(first), static_cast<int>(last)))
                              : std::nullopt);
}

void FrameComparePanel::on_loop_toggled(bool on) {
    loop_jump_pending_ = false;
    loop_centre_ = frame_;
    refresh_loop_text();
    if (on && current_entry() != nullptr && video_view != nullptr && video_view->playback_requested()) {
        // Playing: the loop starts now, from its beginning.
        loop_jump_to(loop_start(loop_centre_, loop_before_spin->value(), current_entry()->comparison.fps));
    }
}

// Playback goes to `frame` for the loop: not a seek of the user's, so the
// loop keeps its centre.
void FrameComparePanel::loop_jump_to(long long frame) {
    const FrameComparisonEntry* entry = current_entry();
    if (entry == nullptr || video_view == nullptr || entry->comparison.fps <= 0) {
        return;
    }
    loop_jump_pending_ = true;
    video_view->set_position(static_cast<int>(std::nearbyint(static_cast<double>(frame) / entry->comparison.fps * 1000)));
}

// Playback showing `frame`: past the loop's end, back to its start. The
// positions still coming from before a jump back are not acted on twice.
void FrameComparePanel::follow_loop(long long frame) {
    if (!loop_checkbox->isChecked() || video_view == nullptr || !video_view->is_playing() ||
        current_entry() == nullptr) {
        return;
    }
    const std::optional<long long> first = loop_restart(frame, loop_centre_, loop_before_spin->value(),
                                                        loop_after_spin->value(), current_entry()->comparison.fps,
                                                        last_frame());
    if (!first) {
        loop_jump_pending_ = false;  // the jump back has landed
    } else if (!loop_jump_pending_) {
        loop_jump_to(*first);
    }
}

// Playback stopped at the last frame while looping, on its own: plays the
// loop again.
void FrameComparePanel::restart_loop_at_end() {
    // Not again from inside: the jump back, played with FFmpeg, says at once
    // that playback is stopped, which called this again, and again, until the
    // stack ran out (the frame shown is still the last until the jump lands).
    if (restarting_loop_ || !loop_checkbox->isChecked() || user_paused_ || !on_screen_ || video_view == nullptr ||
        current_entry() == nullptr) {
        return;
    }
    const long long first = loop_start(loop_centre_, loop_before_spin->value(), current_entry()->comparison.fps);
    // Stopped at the tab's last frame, or where a video shown ended short of its stated length (the loop's end
    // then past it, follow_loop never jumped back): it played once and stopped. A loop starting at or past
    // that end would only end again there.
    if (frame_ < last_frame() && !(video_view->shown_video_ended() && first < frame_)) {
        return;
    }
    restarting_loop_ = true;
    loop_jump_to(first);
    video_view->set_playing(true);
    restarting_loop_ = false;
}

// ------------------------------------------------------------ the stills

std::optional<StillSaveJob> FrameComparePanel::shown_still(StillSize size) const {
    const FrameComparisonEntry* entry = current_entry();
    if (entry == nullptr) {
        return std::nullopt;
    }
    // The list's metric and score where this frame is one of its stops.
    QString metric_score;
    if (worst_list_ && worst_list_->identity == entry->identity) {
        for (const WorstFrameList::Stop& stop : worst_list_->stops) {
            if (stop.frame == frame_ && !stop.score.isEmpty()) {
                metric_score = worst_list_->metric + " " + stop.score;
            }
        }
    }
    return StillSaveJob{.ffmpeg = host_.ffmpeg(),
                        .comparison = entry->comparison,
                        .pairs = {still_pair_of(entry->comparison, frame_)},
                        .folder = {},
                        .size = size,
                        .mode = color_mode_,
                        .metric_score = metric_score.toStdString()};
}

void FrameComparePanel::save_still(std::optional<StillSaveJob> still, const QString& folder) {
    if (!still || still_save_) {
        return;
    }
    if (folder.isEmpty()) {
        emit still_failed(app::tr("No export folder: choose one in Settings."));
        return;
    }
    still->folder = path_of(folder);
    run_still_save(std::move(*still));
}

bool FrameComparePanel::save_stills_at(const std::filesystem::path& folder, std::vector<StillPair> pairs,
                                       StillSize size) {
    const FrameComparisonEntry* entry = current_entry();
    if (entry == nullptr || still_save_ || pairs.empty()) {
        return false;
    }
    run_still_save(StillSaveJob{host_.ffmpeg(), entry->comparison, std::move(pairs), folder, size, color_mode_, {}});
    return true;
}

void FrameComparePanel::stop_saving_stills() {
    if (still_save_) {
        still_save_->cancel();
    }
}

void FrameComparePanel::run_still_save(StillSaveJob job) {
    still_save_ = tasks_.run(
        pool_, TaskPool::When::now,
        [this, job = std::move(job)](const BackgroundTasks::Post& post, const CancelToken& cancel) {
            save_stills(job, this, post, cancel);
        },
        [this] {
            still_save_.reset();
            update_enabled_state();
            emit stills_finished();
        });
    save_still_button->refresh();
}

}  // namespace vml::app
