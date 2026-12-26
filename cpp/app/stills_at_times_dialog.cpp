#include "stills_at_times_dialog.h"

#include <QComboBox>
#include <QDir>
#include <QFile>
#include <QFontMetrics>
#include <QFormLayout>
#include <QHBoxLayout>
#include <QLabel>
#include <QLineEdit>
#include <QPlainTextEdit>
#include <QPushButton>
#include <QStringList>
#include <QVBoxLayout>

#include <algorithm>
#include <optional>
#include <set>
#include <string>
#include <string_view>

#include "i18n.h"
#include "quick_save.h"
#include "theme.h"
#include "vml/still_pairs.h"
#include "vml/time_format.h"
#include "window_helpers.h"

namespace vml::app {

StillsAtTimesDialog::StillsAtTimesDialog(FrameComparePanel& panel, FrameComparePanel::Host& host)
    : AppDialog(&panel, app::tr("Frame pairs at times")), panel_(panel) {
    setObjectName(QStringLiteral("stillsAtTimesDialog"));
    auto* outer = new QVBoxLayout(body());
    const FrameComparisonEntry* entry = panel_.current_entry();
    auto* note = new QLabel(app::tr("Saves the reference's and {video}'s frame at each time, as Save stills does. "
                                    "The times are the reference's own, as its player shows them: one per line, or "
                                    "separated by commas.",
                                    {{"video", entry != nullptr ? entry->label : QString()}}));
    note->setWordWrap(true);
    theme::set_role(note, "hint");
    outer->addWidget(note);

    times_ = new QPlainTextEdit;
    times_->setObjectName(QStringLiteral("stillsTimes"));
    times_->setAccessibleName(app::tr("Times"));
    times_->setPlaceholderText(QStringLiteral("0:12:03\n1:04:10.500"));
    times_->setTabChangesFocus(true);
    times_->setMinimumSize(theme::scaled(420), theme::scaled(140));
    outer->addWidget(times_, 1);
    auto* load_row = new QHBoxLayout;
    load_ = new QPushButton(app::tr("Load from file..."));
    load_->setObjectName(QStringLiteral("stillsLoad"));
    load_->setToolTip(app::tr("Adds the times in a text file: one per line, or separated by commas."));
    connect(load_, &QPushButton::clicked, this, [this, &host] {
        const QString path = host.choose_times_file();
        if (path.isEmpty()) {
            return;
        }
        // Match CLI `stills --at-file` decoding: strip UTF-8 BOM and reject UTF-16 files cleanly.
        QFile file(path);
        const QByteArray bytes = file.open(QIODevice::ReadOnly | QIODevice::Text) ? file.readAll() : QByteArray();
        const std::optional<std::string> read =
            file.isOpen() ? times_file_text(std::string_view(bytes.constData(), static_cast<std::size_t>(bytes.size())))
                          : std::nullopt;
        // Clear a previous file-load error on the next successful load without clobbering save results.
        static constexpr const char* load_error = "vmlLoadError";
        if (!read) {
            const QString said = app::tr("Could not read {path}", {{"path", QDir::toNativeSeparators(path)}});
            status_->setText(said);
            status_->setProperty(load_error, said);
            return;
        }
        if (status_->text() == status_->property(load_error).toString()) {
            status_->clear();
        }
        status_->setProperty(load_error, QVariant());
        const QString text = QString::fromStdString(*read).trimmed();
        const QString before = times_->toPlainText().trimmed();
        times_->setPlainText(before.isEmpty() ? text : before + QStringLiteral("\n") + text);
    });
    load_row->addWidget(load_);
    load_row->addStretch(1);
    outer->addLayout(load_row);

    auto* form = new QFormLayout;
    size_ = new QComboBox;
    size_->setObjectName(QStringLiteral("stillsSize"));
    size_->addItem(app::tr("As compared"), static_cast<int>(StillSize::compared));
    size_->setItemData(0, app::tr("Both frames cropped and scaled to one size, as the metrics compare them: to flip "
                                  "between."),
                       Qt::ToolTipRole);
    size_->addItem(app::tr("Each video's own resolution"), static_cast<int>(StillSize::native));
    size_->setItemData(1, app::tr("Each frame at its video's own size, its black bars cropped as compared, not "
                                  "scaled to the other's."),
                       Qt::ToolTipRole);
    size_->setToolTip(
        app::tr("Choose whether to save frames cropped and scaled to match metric comparison, or each video at its "
                "own native resolution."));
    auto* size_label = new QLabel(app::tr("Size:"));
    size_label->setBuddy(size_);
    size_label->setToolTip(size_->toolTip());
    form->addRow(size_label, size_);
    auto* folder_row = new QHBoxLayout;
    folder_ = new QLineEdit(QDir::toNativeSeparators(host.export_folder()));
    folder_->setObjectName(QStringLiteral("stillsFolder"));
    folder_->setAccessibleName(app::tr("Folder"));
    folder_row->addWidget(folder_, 1);
    browse_ = new QPushButton(app::tr("Browse..."));
    connect(browse_, &QPushButton::clicked, this, [this, &host] {
        const QString chosen = host.choose_folder();
        if (!chosen.isEmpty()) {
            folder_->setText(QDir::toNativeSeparators(chosen));
        }
    });
    folder_row->addWidget(browse_);
    form->addRow(app::tr("Folder:"), folder_row);
    outer->addLayout(form);

    status_ = new QLabel;
    status_->setObjectName(QStringLiteral("stillsStatus"));
    status_->setWordWrap(true);
    status_->setTextInteractionFlags(Qt::TextSelectableByMouse);
    // Reserve two lines of height so wrapping status messages do not shift controls above.
    status_->setAlignment(Qt::AlignLeft | Qt::AlignTop);
    status_->setMinimumHeight(status_->fontMetrics().lineSpacing() * 2);
    outer->addWidget(status_);

    auto* buttons = new QHBoxLayout;
    buttons->addStretch(1);
    save_ = new QPushButton(app::tr("Save"));
    save_->setObjectName(QStringLiteral("stillsSave"));
    save_->setDefault(true);
    theme::set_role(save_, "primary");
    connect(save_, &QPushButton::clicked, this, [this] { save(); });
    close_ = new QPushButton(app::tr("Close"));
    close_->setObjectName(QStringLiteral("stillsClose"));
    connect(close_, &QPushButton::clicked, this, [this] { reject(); });
    // Size to the wider of "Close" and "Stop" so toggling during save doesn't shift Save.
    {
        const QFontMetrics metrics(close_->font());
        const int widest =
            std::max(metrics.horizontalAdvance(app::tr("Close")), metrics.horizontalAdvance(app::tr("Stop")));
        close_->setMinimumWidth(close_->sizeHint().width() - metrics.horizontalAdvance(close_->text()) + widest);
    }
    buttons->addWidget(save_);
    buttons->addWidget(close_);
    outer->addLayout(buttons);

    connect(&panel_, &FrameComparePanel::stills_progress, this, [this](int written, int total) {
        if (started_here_) {
            status_->setText(app::tr("Saved {written} of {total} pairs...", {{"written", written}, {"total", total}}));
        }
    });
    connect(&panel_, &FrameComparePanel::still_saved, this, [this](const QStringList& files) {
        if (started_here_) {
            told_ = true;
            status_->setText(ntr("Saved {count} file in {folder}.", "Saved {count} files in {folder}.",
                                 files.size(), {{"folder", saving_folder_}}));
        }
    });
    connect(&panel_, &FrameComparePanel::still_failed, this, [this](const QString& error) {
        if (started_here_) {
            told_ = true;
            status_->setText(error);
        }
    });
    // Always restore editable state on stills_finished, even if stopped before any pair wrote.
    connect(&panel_, &FrameComparePanel::stills_finished, this, [this] {
        if (started_here_) {
            started_here_ = false;
            set_saving(false);
            if (!told_) {
                status_->setText(app::tr("Stopped: no pair was saved."));
            }
        }
    });
}

std::optional<std::vector<StillPair>> StillsAtTimesDialog::pairs() {
    const FrameComparisonEntry* entry = panel_.current_entry();
    if (entry == nullptr) {
        status_->setText(nothing_shown_text());
        return std::nullopt;
    }
    const FrameComparison& comparison = entry->comparison;
    std::vector<StillPair> found;
    std::set<long long> frames;
    const std::vector<std::string> entries = split_time_list(times_->toPlainText().toStdString());
    if (entries.empty()) {
        status_->setText(app::tr("Type the times to save, one per line or separated by commas."));
        return std::nullopt;
    }
    for (const std::string& text : entries) {
        double seconds = 0;
        try {
            seconds = parse_timestamp(QString::fromStdString(text));  // Same parser as Video Compare's Timestamp box
        } catch (const std::invalid_argument& error) {
            status_->setText(app::tr("Not a time: {time}. {reason}", {{"time", QString::fromStdString(text)},
                                                                      {"reason", QString::fromUtf8(error.what())}}));
            return std::nullopt;
        }
        const std::optional<StillPair> pair = still_pair_at(comparison, seconds);
        if (!pair) {
            const double end = comparison.fps > 0 ? static_cast<double>(comparison.frame_count) / comparison.fps : 0;
            status_->setText(
                pair_time_problem(comparison, seconds) == PairTimeProblem::before_test
                    ? app::tr("{time} is before the test video's first frame (at {start} on the reference's clock).",
                              {{"time", QString::fromStdString(text)},
                               {"start", qt_text(format_hms(test_start_seconds(comparison), 3))}})
                    : app::tr("{time} is past the end of the frames compared ({end}).",
                              {{"time", QString::fromStdString(text)}, {"end", qt_text(format_hms(end, 3))}}));
            return std::nullopt;
        }
        if (frames.insert(pair->pair_frame).second) {  // Deduplicate identical target frames
            found.push_back(*pair);
        }
    }
    return found;
}

void StillsAtTimesDialog::save() {
    if (saving_) {
        return;
    }
    std::optional<std::vector<StillPair>> chosen = pairs();
    if (!chosen) {
        return;
    }
    const QString folder = folder_->text().trimmed();
    if (folder.isEmpty()) {
        status_->setText(app::tr("Choose a folder to save them in."));
        return;
    }
    const auto size = static_cast<StillSize>(size_->currentData().toInt());
    const int count = static_cast<int>(chosen->size());
    if (!panel_.save_stills_at(path_of(folder), std::move(*chosen), size)) {
        status_->setText(app::tr("Stills are being saved already: wait for them, then save these."));
        return;
    }
    saving_folder_ = folder_->text();
    started_here_ = true;
    told_ = false;
    set_saving(true);
    status_->setText(app::tr("Saved {written} of {total} pairs...", {{"written", 0}, {"total", count}}));
}

void StillsAtTimesDialog::reject() {
    if (saving_) {
        panel_.stop_saving_stills();  // still_saved reports any pairs already written
        return;
    }
    AppDialog::reject();
}

void StillsAtTimesDialog::set_saving(bool saving) {
    saving_ = saving;
    save_->setEnabled(!saving);
    times_->setReadOnly(saving);
    load_->setEnabled(!saving);
    size_->setEnabled(!saving);
    folder_->setReadOnly(saving);
    browse_->setEnabled(!saving);
    close_->setText(saving ? app::tr("Stop") : app::tr("Close"));
}

}  // namespace vml::app
