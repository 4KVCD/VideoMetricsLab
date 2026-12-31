// Cross-tab live search bar and results list for SettingsPanel.
#include "settings_search.h"

#include <QAbstractButton>
#include <QAbstractItemView>
#include <QAbstractSpinBox>
#include <QCheckBox>
#include <QComboBox>
#include <QFormLayout>
#include <QGridLayout>
#include <QGroupBox>
#include <QHBoxLayout>
#include <QKeyEvent>
#include <QLabel>
#include <QLayout>
#include <QLineEdit>
#include <QListWidget>
#include <QPlainTextEdit>
#include <QPushButton>
#include <QRadioButton>
#include <QScrollArea>
#include <QSet>
#include <QStackedWidget>
#include <QTabWidget>
#include <QTableWidget>
#include <QTextDocument>
#include <QTimer>
#include <QVBoxLayout>

#include <algorithm>
#include <set>

#include "i18n.h"
#include "metric_list.h"
#include "shortcuts_page.h"
#include "theme.h"

namespace vml::app {

namespace {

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

SettingsSearch::SettingsSearch(QWidget* parent) : QWidget(parent) {
    auto* layout = new QVBoxLayout(this);
    layout->setContentsMargins(0, 0, 0, 0);

    auto* search_row = new QHBoxLayout;
    search_row->setContentsMargins(0, 0, 0, 0);
    search_edit = new QLineEdit;
    search_edit->setObjectName(QStringLiteral("settingsSearch"));
    search_edit->setPlaceholderText(app::tr("Search settings..."));
    search_edit->setAccessibleName(search_edit->placeholderText());
    search_edit->setClearButtonEnabled(true);
    search_edit->setMaximumWidth(search_edit->fontMetrics().averageCharWidth() * 44);
    search_edit->installEventFilter(this);
    connect(search_edit, &QLineEdit::textChanged, this, &SettingsSearch::update_results);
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
            activate_result(item->data(Qt::UserRole).toInt());
        }
    });
    connect(search_results, &QListWidget::itemClicked, this, [this](QListWidgetItem* item) {
        if (item != nullptr) {
            activate_result(item->data(Qt::UserRole).toInt());
        }
    });
    layout->addWidget(search_results);

    search_empty_ = new QLabel(app::tr("No matching settings."));
    theme::style(search_empty_, "color: {muted};");
    search_empty_->setWordWrap(true);
    search_empty_->hide();
    layout->addWidget(search_empty_);
}

void SettingsSearch::build_index(QTabWidget* sections, QCheckBox* keyboard_shortcuts, QListWidget* notify_services,
                                 QStackedWidget* service_pages) {
    sections_ = sections;
    notify_services_ = notify_services;
    service_pages_ = service_pages;
    index_.clear();
    if (sections_ == nullptr) {
        return;
    }

    const auto service_row_for = [this](const QWidget* widget) -> int {
        if (service_pages_ == nullptr || widget == nullptr) {
            return -1;
        }
        for (int r = 0; r < service_pages_->count(); ++r) {
            const QWidget* svc = service_pages_->widget(r);
            if (svc != nullptr && (svc == widget || svc->isAncestorOf(widget))) {
                return r;
            }
        }
        return -1;
    };
    const auto service_group = [this, &service_row_for](const QWidget* widget, const QWidget* page) -> QString {
        const int row = service_row_for(widget);
        if (row >= 0 && notify_services_ != nullptr && row < notify_services_->count()) {
            if (const QListWidgetItem* item = notify_services_->item(row); item != nullptr) {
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
        index_.push_back(Entry{tab_index, tab_name, group_title, label, searchable, target, table, table_row,
                               service_row});
    };

    const QSet<QString> generic_buttons = {
        clean_setting_label(app::tr("Browse...")), clean_setting_label(app::tr("Browse")),
        clean_setting_label(app::tr("Open")),      clean_setting_label(app::tr("Test")),
        clean_setting_label(app::tr("New")),       clean_setting_label(app::tr("Rename")),
        clean_setting_label(app::tr("Delete")),    clean_setting_label(app::tr("Delete...")),
        clean_setting_label(app::tr("Cancel")),    clean_setting_label(app::tr("Add")),
        clean_setting_label(app::tr("Remove")),
    };

    for (int tab = 0; tab < sections_->count(); ++tab) {
        QWidget* page = sections_->widget(tab);
        const QString tab_name = sections_->tabText(tab);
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
        if (notify_services_ != nullptr && page->isAncestorOf(notify_services_)) {
            const QString group = enclosing_group_title(notify_services_, page);
            for (int r = 0; r < notify_services_->count(); ++r) {
                if (const QListWidgetItem* item = notify_services_->item(r); item != nullptr) {
                    add_entry(tab, tab_name, group, clean_setting_label(item->text()), item->toolTip(),
                              notify_services_, nullptr, -1, r);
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

void SettingsSearch::update_results(const QString& query) {
    const QStringList tokens = query.trimmed().split(QLatin1Char(' '), Qt::SkipEmptyParts);
    if (tokens.isEmpty()) {
        search_results->clear();
        search_results->hide();
        search_empty_->hide();
        search_status->hide();
        if (sections_ != nullptr) {
            sections_->show();
        }
        return;
    }

    if (sections_ != nullptr) {
        sections_->hide();
    }
    search_results->clear();
    for (int i = 0; i < static_cast<int>(index_.size()); ++i) {
        const Entry& entry = index_[static_cast<std::size_t>(i)];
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

void SettingsSearch::activate_result(int index) {
    if (index < 0 || index >= static_cast<int>(index_.size())) {
        return;
    }
    const Entry entry = index_[static_cast<std::size_t>(index)];
    clear();
    if (sections_ != nullptr) {
        sections_->setCurrentIndex(entry.tab_index);
    }
    if (entry.service_row >= 0 && notify_services_ != nullptr && entry.service_row < notify_services_->count()) {
        notify_services_->setCurrentRow(entry.service_row);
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

void SettingsSearch::clear() {
    if (search_edit != nullptr && !search_edit->text().isEmpty()) {
        search_edit->clear();
    }
}

bool SettingsSearch::eventFilter(QObject* watched, QEvent* event) {
    if (event->type() == QEvent::KeyPress) {
        const auto* key = static_cast<QKeyEvent*>(event);
        if (watched == search_edit) {
            if (key->key() == Qt::Key_Escape && !search_edit->text().isEmpty()) {
                clear();
                return true;
            }
            if ((key->key() == Qt::Key_Return || key->key() == Qt::Key_Enter) && search_results->isVisible() &&
                search_results->count() > 0) {
                const int row = std::max(0, search_results->currentRow());
                activate_result(search_results->item(row)->data(Qt::UserRole).toInt());
                return true;
            }
            if (key->key() == Qt::Key_Down && search_results->isVisible() && search_results->count() > 0) {
                search_results->setFocus(Qt::OtherFocusReason);
                return true;
            }
        } else if (watched == search_results && key->key() == Qt::Key_Escape) {
            clear();
            search_edit->setFocus(Qt::OtherFocusReason);
            return true;
        }
    }
    return QWidget::eventFilter(watched, event);
}

}  // namespace vml::app
