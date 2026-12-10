#include "relocate_dialog.h"

#include <QComboBox>
#include <QDir>
#include <QFontMetrics>
#include <QFormLayout>
#include <QHBoxLayout>
#include <QHeaderView>
#include <QLabel>
#include <QLineEdit>
#include <QPalette>
#include <QPushButton>
#include <QSignalBlocker>
#include <QTableWidget>
#include <QTimer>
#include <QVBoxLayout>
#include <QtConcurrent/QtConcurrentRun>

#include <algorithm>
#include <utility>

#include "i18n.h"
#include "theme.h"
#include "vml/platform/system.h"
#include "window_helpers.h"

namespace vml::app {

namespace {

enum Column { column_tick, column_result, column_files, column_found, column_count };

// Which of a saved result's files move.
QString files_text(const PlannedRelocation& planned) {
    return planned.reference.moves && planned.test.moves ? app::tr("Reference and test video")
           : planned.reference.moves                     ? app::tr("Reference")
                                                         : app::tr("Test video");
}

QString check_text(RelocationCheck check) {
    switch (check) {
        case RelocationCheck::same_file:
            return app::tr("the same file");
        case RelocationCheck::not_found:
            return app::tr("not found");
        case RelocationCheck::different_file:
            return app::tr("another file");
        case RelocationCheck::not_recorded:
            return app::tr("saved before its files were recorded: can't be checked");
        case RelocationCheck::written_since:
            return app::tr("modified since it was scored: can't be checked");
        case RelocationCheck::follows_reference:
            return app::tr("follows the reference (a resolution test, with no file of its own)");
    }
    return {};
}

// What was found at the new paths: "The same files", or what stops it. A
// resolution test's test video, with nothing to check, says it follows.
QString found_text(const PlannedRelocation& planned) {
    const bool follows = planned.test.moves && planned.test.check == RelocationCheck::follows_reference;
    if (planned.verified()) {
        if (follows) {
            return app::tr("The same file") + QStringLiteral("; ") +
                   app::tr("{file}: {found}",
                           {{"file", app::tr("Test video")}, {"found", check_text(planned.test.check)}});
        }
        return planned.reference.moves && planned.test.moves ? app::tr("The same files") : app::tr("The same file");
    }
    QStringList why;
    for (const auto& [side, name] : {std::pair(&planned.reference, app::tr("Reference")),
                                     std::pair(&planned.test, app::tr("Test video"))}) {
        if (side->moves && side->check != RelocationCheck::same_file &&
            side->check != RelocationCheck::follows_reference) {
            why << app::tr("{file}: {found}", {{"file", name}, {"found", check_text(side->check)}});
        }
    }
    return why.join(QStringLiteral("; "));
}

// What Rewrite paths did with the ticked results: how many it rewrote, and
// why it did not the others. `locked`: how many a run had taken since the
// preview.
QString rewritten_text(const std::vector<RelocationResult>& results, int locked) {
    const auto count = [&results](RelocationResult result) {
        return static_cast<int>(std::count(results.begin(), results.end(), result));
    };
    const int rewritten = count(RelocationResult::rewritten);
    const int failed = count(RelocationResult::not_written);
    QStringList said;
    said << (failed == 0 ? ntr("Rewrote {count} saved result.", "Rewrote {count} saved results.", rewritten)
                         : app::tr("{done} rewritten; {failed} could not be written (a file in use?).",
                                   {{"done", rewritten}, {"failed", failed}}));
    if (const int changed = count(RelocationResult::changed_since); changed > 0) {
        said << app::tr("{count} left alone: a file at the new path changed since the preview.", {{"count", changed}});
    }
    if (locked > 0) {
        said << app::tr("{count} left alone: a run saves its scores there.", {{"count", locked}});
    }
    return said.join(QStringLiteral(" "));
}

}  // namespace

RelocateDialog::RelocateDialog(QWidget* parent, std::filesystem::path base, const QStringList& suggested,
                               std::function<bool(const std::filesystem::path&)> locked,
                               std::function<QString(const QString&, const QString&)> choose_folder)
    : AppDialog(parent, app::tr("Relocate files")), base_(std::move(base)), locked_(std::move(locked)) {
    setObjectName(QStringLiteral("relocateDialog"));
    auto* outer = new QVBoxLayout(body());
    auto* note = new QLabel(app::tr("For files that moved, or are now reached another way (a drive that became a "
                                    "network share): the saved paths under one folder are rewritten to another. "
                                    "Each file at its new path is checked to be the file that was scored before "
                                    "anything is rewritten."));
    note->setWordWrap(true);
    theme::set_role(note, "hint");
    outer->addWidget(note);

    auto* form = new QFormLayout;
    from_ = new QComboBox;
    from_->setObjectName(QStringLiteral("relocateFrom"));
    from_->setEditable(true);
    from_->addItems(suggested);
    from_->setCurrentIndex(suggested.isEmpty() ? -1 : 0);
    from_->setMinimumWidth(theme::scaled(420));
    from_->setToolTip(app::tr("The folder the saved paths begin with now. Offered: the folders of references "
                              "Saved Results can't find."));
    from_->setAccessibleName(app::tr("Old folder"));
    form->addRow(app::tr("Old folder:"), from_);
    auto* to_row = new QHBoxLayout;
    to_ = new QLineEdit;
    to_->setObjectName(QStringLiteral("relocateTo"));
    to_->setAccessibleName(app::tr("New folder"));
    to_->setPlaceholderText(app::tr("Where the same files are now"));
    to_row->addWidget(to_, 1);
    auto* browse = new QPushButton(app::tr("Browse..."));
    connect(browse, &QPushButton::clicked, this, [this, choose_folder] {
        const QString chosen = choose_folder(app::tr("New folder"), to_->text());
        if (!chosen.isEmpty()) {
            to_->setText(QDir::toNativeSeparators(chosen));
        }
    });
    to_row->addWidget(browse);
    form->addRow(app::tr("New folder:"), to_row);
    outer->addLayout(form);

    auto* preview_row = new QHBoxLayout;
    preview_button_ = new QPushButton(app::tr("Preview"));
    preview_button_->setObjectName(QStringLiteral("relocatePreview"));
    connect(preview_button_, &QPushButton::clicked, this, [this] {
        if (planning_->isRunning()) {
            stop_preview();
        } else {
            preview();
        }
    });
    // As wide as Stop, the text it shows while checking: nothing beside it moves.
    {
        const QFontMetrics metrics(preview_button_->font());
        const int widest = std::max(metrics.horizontalAdvance(app::tr("Preview")),
                                    metrics.horizontalAdvance(app::tr("Stop")));
        preview_button_->setMinimumWidth(preview_button_->sizeHint().width() - metrics.horizontalAdvance(
                                             preview_button_->text()) + widest);
    }
    preview_row->addWidget(preview_button_);
    status_ = new QLabel;
    status_->setObjectName(QStringLiteral("relocateStatus"));
    status_->setWordWrap(true);
    preview_row->addWidget(status_, 1);
    outer->addLayout(preview_row);

    table_ = new QTableWidget(0, column_count);
    table_->setObjectName(QStringLiteral("relocateTable"));
    table_->setAccessibleName(app::tr("Saved results to relocate"));
    table_->setHorizontalHeaderLabels({QString(), app::tr("Result"), app::tr("Moves"), app::tr("At the new path")});
    table_->verticalHeader()->hide();
    table_->setSelectionBehavior(QAbstractItemView::SelectRows);
    table_->setEditTriggers(QAbstractItemView::NoEditTriggers);
    table_->horizontalHeader()->setSectionResizeMode(column_tick, QHeaderView::ResizeToContents);
    table_->horizontalHeader()->setSectionResizeMode(column_result, QHeaderView::Stretch);
    table_->horizontalHeader()->setSectionResizeMode(column_files, QHeaderView::ResizeToContents);
    table_->horizontalHeader()->setSectionResizeMode(column_found, QHeaderView::Stretch);
    table_->setMinimumSize(theme::scaled(720), theme::scaled(280));
    connect(table_, &QTableWidget::itemChanged, this, [this] { update_buttons(); });
    outer->addWidget(table_, 1);

    auto* buttons = new QHBoxLayout;
    buttons->addStretch(1);
    rewrite_button_ = new QPushButton(app::tr("Rewrite paths"));
    rewrite_button_->setObjectName(QStringLiteral("relocateRewrite"));
    theme::set_role(rewrite_button_, "primary");
    connect(rewrite_button_, &QPushButton::clicked, this, [this] { rewrite(); });
    buttons->addWidget(rewrite_button_);
    close_button_ = new QPushButton(app::tr("Close"));
    connect(close_button_, &QPushButton::clicked, this, &QDialog::reject);
    buttons->addWidget(close_button_);
    outer->addLayout(buttons);

    planning_ = new QFutureWatcher<std::vector<PlannedRelocation>>(this);
    connect(planning_, &QFutureWatcher<std::vector<PlannedRelocation>>::finished, this, [this] {
        plan_ = planning_->result();
        show_plan();
    });
    writing_ = new QFutureWatcher<std::vector<RelocationResult>>(this);
    connect(writing_, &QFutureWatcher<std::vector<RelocationResult>>::finished, this, [this] {
        const std::vector<RelocationResult> done = writing_->result();
        rewritten_ += static_cast<int>(std::count(done.begin(), done.end(), RelocationResult::rewritten));
        plan_.clear();
        table_->setRowCount(0);
        status_->setText(rewritten_text(done, locked_out_));
        update_buttons();
    });
    auto* ticker = new QTimer(this);
    ticker->setInterval(100);
    connect(ticker, &QTimer::timeout, this, [this] {
        const int count = total_->load();
        const int now = std::min(done_->load() + 1, count);  // the one being done
        if (planning_->isRunning() && count > 0) {
            status_->setText(app::tr("Checking file {done} of {count}...", {{"done", now}, {"count", count}}));
        } else if (writing_->isRunning() && count > 0) {
            status_->setText(QStringLiteral("%1 %2 / %3").arg(app::tr("Rewriting...")).arg(now).arg(count));
        }
    });
    ticker->start();
    connect(from_, &QComboBox::editTextChanged, this, [this] { update_buttons(); });
    connect(to_, &QLineEdit::textChanged, this, [this] { update_buttons(); });
    update_buttons();
}

RelocateDialog::~RelocateDialog() {
    stop_preview();
    planning_->waitForFinished();
    writing_->waitForFinished();
}

void RelocateDialog::reject() {
    if (writing_->isRunning()) {
        return;  // closed when the rewrite has finished and said what it did
    }
    AppDialog::reject();
}

void RelocateDialog::stop_preview() { preview_cancel_.cancel(); }

void RelocateDialog::preview() {
    stop_preview();
    preview_cancel_ = CancelToken();
    *done_ = 0;
    *total_ = 0;
    plan_.clear();
    table_->setRowCount(0);
    status_->setText(app::tr("Reading the saved results..."));
    const std::filesystem::path from = platform::path_from_text(from_->currentText().trimmed().toStdString());
    const std::filesystem::path to = platform::path_from_text(to_->text().trimmed().toStdString());
    planning_->setFuture(QtConcurrent::run([base = base_, from, to, checked = done_, to_check = total_,
                                            cancel = preview_cancel_] {
        const auto stop = [&cancel] { return cancel.cancelled(); };
        const std::vector<SavedComparison> saved = list_saved_comparisons(base, stop, ReferenceCheck::later);
        return plan_relocation(
            saved, from, to,
            [&](int done, int total) {
                *checked = done;
                *to_check = total;
            },
            cancel);
    }));
    update_buttons();
}

void RelocateDialog::show_plan() {
    const QSignalBlocker quiet(table_);
    table_->setRowCount(static_cast<int>(plan_.size()));
    int can = 0;
    for (int row = 0; row < static_cast<int>(plan_.size()); ++row) {
        const PlannedRelocation& planned = plan_[static_cast<std::size_t>(row)];
        const bool locked = locked_ && locked_(planned.folder);
        const bool usable = planned.verified() && !locked;
        can += usable ? 1 : 0;
        auto* tick = new QTableWidgetItem;
        tick->setFlags(usable ? Qt::ItemIsUserCheckable | Qt::ItemIsEnabled | Qt::ItemIsSelectable
                              : Qt::ItemIsSelectable);
        tick->setCheckState(usable ? Qt::Checked : Qt::Unchecked);
        table_->setItem(row, column_tick, tick);
        QStringList tip;
        for (const auto& [side, name] : {std::pair(&planned.reference, app::tr("Reference")),
                                         std::pair(&planned.test, app::tr("Test video"))}) {
            if (side->moves) {
                tip << app::tr("{file}: {from}\n  -> {to} ({found})", {{"file", name},
                                                                       {"from", text_of(side->from)},
                                                                       {"to", text_of(side->to)},
                                                                       {"found", check_text(side->check)}});
            }
        }
        const QString tooltip = tip.join(QStringLiteral("\n"));
        const QString found = locked ? app::tr("Locked while metrics are calculated: the run saves its scores there.")
                                     : found_text(planned);
        const QString texts[] = {QString::fromStdString(planned.label), files_text(planned), found};
        for (int column = column_result; column < column_count; ++column) {
            auto* item = new QTableWidgetItem(texts[column - column_result]);
            item->setToolTip(tooltip);
            if (!usable) {
                item->setForeground(palette().color(QPalette::Disabled, QPalette::Text));
            }
            table_->setItem(row, column, item);
        }
    }
    const auto total = static_cast<long long>(plan_.size());
    if (preview_cancel_.cancelled()) {
        status_->setText(app::tr("Stopped."));
    } else if (total == 0) {
        status_->setText(app::tr("No saved result has a file in that folder."));
    } else {
        status_->setText(ntr("{count} saved result has a file there: {can} can be rewritten.",
                             "{count} saved results have a file there: {can} can be rewritten.", total,
                             {{"can", can}}));
    }
    update_buttons();
}

std::vector<bool> RelocateDialog::ticked() const {
    std::vector<bool> chosen(plan_.size(), false);
    for (int row = 0; row < table_->rowCount() && row < static_cast<int>(plan_.size()); ++row) {
        const QTableWidgetItem* tick = table_->item(row, column_tick);
        chosen[static_cast<std::size_t>(row)] = tick && tick->checkState() == Qt::Checked;
    }
    return chosen;
}

void RelocateDialog::rewrite() {
    std::vector<PlannedRelocation> chosen;
    locked_out_ = 0;
    const std::vector<bool> ticks = ticked();
    for (std::size_t i = 0; i < plan_.size(); ++i) {
        PlannedRelocation planned = plan_[i];
        // Asked again: a run waiting for its videos can start by itself while the dialog is open.
        const bool locked = ticks[i] && locked_ && locked_(planned.folder);
        locked_out_ += locked ? 1 : 0;
        if (!ticks[i] || locked) {
            planned.reference.moves = false;  // not verified(): left as it is
            planned.test.moves = false;
        }
        chosen.push_back(std::move(planned));
    }
    status_->setText(app::tr("Rewriting..."));
    *done_ = 0;
    *total_ = 0;
    writing_->setFuture(QtConcurrent::run([chosen = std::move(chosen), done = done_, total = total_] {
        return relocate_saved(chosen, [&](int tried, int count) {
            *done = tried;
            *total = count;
        });
    }));
    update_buttons();
}

void RelocateDialog::update_buttons() {
    const bool planning = planning_ && planning_->isRunning();
    const bool writing = writing_ && writing_->isRunning();
    preview_button_->setText(planning ? app::tr("Stop") : app::tr("Preview"));
    preview_button_->setEnabled(!writing && (planning || (!from_->currentText().trimmed().isEmpty() &&
                                                          !to_->text().trimmed().isEmpty())));
    const std::vector<bool> ticks = ticked();
    rewrite_button_->setEnabled(!planning && !writing && std::find(ticks.begin(), ticks.end(), true) != ticks.end());
    // While rewriting: no closing (reject), and no ticks changed under the
    // count of those that failed.
    close_button_->setEnabled(!writing);
    table_->setEnabled(!writing);
}

}  // namespace vml::app
