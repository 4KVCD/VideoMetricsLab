#include "series_colors.h"

#include <QAbstractButton>
#include <QAction>
#include <QActionGroup>
#include <QCursor>
#include <QMenu>
#include <QMouseEvent>
#include <QPainter>
#include <QPen>
#include <QPushButton>
#include <QStyle>
#include <QStyleOptionViewItem>

#include <algorithm>
#include <nlohmann/json.hpp>

#include "app_dialog.h"
#include "i18n.h"
#include "resolved_paths.h"
#include "vml/platform/system.h"

namespace vml::app {

const char* dash_name(LineDash dash) {
    switch (dash) {
        case LineDash::solid:
            return "solid";
        case LineDash::dashed:
            return "dashed";
        case LineDash::dotted:
            return "dotted";
        case LineDash::dash_dot:
            return "dash_dot";
        case LineDash::long_dash:
            return "long_dash";
    }
    return "solid";
}

std::optional<LineDash> dash_named(const std::string& name) {
    for (const LineDash dash : line_dashes) {
        if (name == dash_name(dash)) {
            return dash;
        }
    }
    return std::nullopt;
}

std::vector<double> dash_pattern(LineDash dash) {
    // On and off in widths of the line, at least a few pixels of the mouse
    // each, so that a thin line's dashes still read as dashes.
    switch (dash) {
        case LineDash::solid:
            return {};
        case LineDash::dashed:
            return {6, 4};
        case LineDash::dotted:
            return {1.5, 3};
        case LineDash::dash_dot:
            return {6, 3, 1.5, 3};
        case LineDash::long_dash:
            return {12, 5};
    }
    return {};
}

GraphPalette graph_palette_named(const std::string& name) {
    return name == "colorblind" ? GraphPalette::colorblind : GraphPalette::standard;
}

VideoLook slot_look(GraphPalette palette, std::size_t slot) {
    const std::size_t count = palette == GraphPalette::colorblind ? colorblind_palette.size() : series_palette.size();
    const char* color =
        palette == GraphPalette::colorblind ? colorblind_palette[slot % count] : series_palette[slot % count];
    // Solid, then the same colours dashed, dotted and dash-dotted.
    constexpr std::array<LineDash, 4> turns{LineDash::solid, LineDash::dashed, LineDash::dotted, LineDash::dash_dot};
    return {.color = QColor(color), .dash = turns[(slot / count) % turns.size()]};
}

void paint_look_swatch(QPainter& painter, const QRectF& square, const VideoLook& look) {
    painter.save();
    if (look.dash == LineDash::solid) {
        painter.fillRect(square, look.color);
    } else {
        // The line's own dashes, in a band across the square's middle: as
        // wide as a third of it, so that a dot reads as one.
        const double band = std::max(2.0, square.height() / 3.0);
        const double y = square.center().y() - band / 2.0;
        const std::vector<double> pattern = dash_pattern(look.dash);
        // The pattern scaled so that a period and a bit fit across: each
        // style's dashes and gaps in proportion, a gap always shown.
        double period = 0;
        for (const double length : pattern) {
            period += length;
        }
        const double unit = square.width() / (period * 1.2);
        double x = square.left();
        std::size_t at = 0;
        while (x < square.right() - 0.01) {
            const double length = std::max(1.0, pattern[at] * unit);
            if (at % 2 == 0) {
                painter.fillRect(QRectF(x, y, std::min(length, square.right() - x), band), look.color);
            }
            x += length;
            at = (at + 1) % pattern.size();
        }
    }
    painter.restore();
}

QPixmap look_swatch(const VideoLook& look, int size, qreal ratio) {
    QPixmap swatch(QSize(size, size) * ratio);
    swatch.setDevicePixelRatio(ratio);
    swatch.fill(Qt::transparent);
    QPainter painter(&swatch);
    paint_look_swatch(painter, QRectF(0, 0, size, size), look);
    return swatch;
}

VideoColors::VideoColors(QObject* parent) : QObject(parent) {}

QString VideoColors::path_key(const std::filesystem::path& path) {
    // Resolved once per path (resolved_paths.h): asked on the window's thread
    // as each metric's scores arrive.
    QString key = QString::fromStdString(platform::path_text(resolved_path(path)));
#ifdef _WIN32
    // As os.path.normcase: one case and one kind of slash.
    key = key.replace('/', '\\').toLower();
#endif
    return key;
}

std::size_t VideoColors::free_slot(bool listed_only) const {
    std::set<std::size_t> taken;
    for (const auto& [key, slot] : slots_) {
        if (!listed_only || listed_.contains(key)) {
            taken.insert(slot);
        }
    }
    std::size_t slot = 0;
    while (taken.contains(slot)) {
        ++slot;
    }
    return slot;
}

VideoLook VideoColors::look_for(const std::filesystem::path& path) {
    const QString key = path_key(path);
    VideoLook look;
    if (!reference_.isEmpty() && key == reference_) {
        look = {.color = QColor(reference_color), .dash = LineDash::solid};
    } else {
        auto slot = slots_.find(key);
        if (slot == slots_.end()) {
            slot = slots_.emplace(key, free_slot()).first;
        }
        look = slot_look(palette_, slot->second);
    }
    if (const auto found = picked_.find(key); found != picked_.end()) {
        look.color = found->second.color.value_or(look.color);
        look.dash = found->second.dash.value_or(look.dash);
    }
    return look;
}

void VideoColors::set_list(const std::optional<std::filesystem::path>& reference,
                           const std::vector<std::filesystem::path>& tests) {
    const QString reference_key = reference ? path_key(*reference) : QString();
    std::vector<QString> keys;  // in the list's order
    std::set<QString> in_list;  // the same, to look up: the list is handed over at every change to its rows
    for (const std::filesystem::path& test : tests) {
        const QString key = path_key(test);
        if (key != reference_key && in_list.insert(key).second) {
            keys.push_back(key);  // a pair's two directions: one video, one look
        }
    }
    bool changed = reference_key != reference_;
    reference_ = reference_key;
    slots_.erase(reference_key);  // the reference is gray, not a slot's
    // The list's videos gone from it free their slots.
    for (auto listed = listed_.begin(); listed != listed_.end();) {
        if (!in_list.contains(*listed)) {
            changed = slots_.erase(*listed) > 0 || changed;
            listed = listed_.erase(listed);
        } else {
            ++listed;
        }
    }
    // Those new to it take the lowest slots no listed video holds, in its
    // order: one met before elsewhere (asked for before the list had it, or
    // an outsider's) is given one as the list's, so that who asked first
    // decides nothing.
    for (const QString& key : keys) {
        if (listed_.insert(key).second) {
            slots_.erase(key);
            slots_.emplace(key, free_slot(true));
            changed = true;
        }
    }
    // Outsiders on a slot a listed video now holds give it up (they take
    // another when next asked): a bundle's or an import's videos never push
    // the list's off its first colours.
    std::set<std::size_t> listed_slots;
    for (const QString& key : listed_) {
        listed_slots.insert(slots_.at(key));
    }
    for (auto slot = slots_.begin(); slot != slots_.end();) {
        if (!listed_.contains(slot->first) && listed_slots.contains(slot->second)) {
            slot = slots_.erase(slot);
            changed = true;
        } else {
            ++slot;
        }
    }
    if (changed) {
        emit looks_changed();
    }
}

void VideoColors::set_palette(GraphPalette palette) {
    if (palette != palette_) {
        palette_ = palette;
        emit looks_changed();
    }
}

void VideoColors::load_picked(const std::string& json) {
    picked_.clear();
    next_order_ = 0;
    const nlohmann::json list = nlohmann::json::parse(json, nullptr, false);
    if (list.is_array()) {
        for (const nlohmann::json& item : list) {
            if (!item.is_object() || !item.contains("path") || !item["path"].is_string()) {
                continue;
            }
            Picked picked;
            if (item.contains("color") && item["color"].is_string()) {
                const QColor color(QString::fromStdString(item["color"].get<std::string>()));
                if (color.isValid()) {
                    picked.color = color;
                }
            }
            if (item.contains("dash") && item["dash"].is_string()) {
                picked.dash = dash_named(item["dash"].get<std::string>());
            }
            if (picked.color || picked.dash) {
                picked.order = next_order_++;
                // Kept as written: the key it was saved under (path_key).
                picked_[QString::fromStdString(item["path"].get<std::string>())] = picked;
            }
        }
    }
    trim_picked();
    emit looks_changed();
}

void VideoColors::trim_picked() {
    // The oldest picks go past the most kept.
    while (picked_.size() > most_picked) {
        const auto oldest = std::min_element(picked_.begin(), picked_.end(), [](const auto& a, const auto& b) {
            return a.second.order < b.second.order;
        });
        picked_.erase(oldest);
    }
}

std::string VideoColors::picked_json() const {
    std::vector<std::pair<QString, Picked>> ordered(picked_.begin(), picked_.end());
    std::sort(ordered.begin(), ordered.end(),
              [](const auto& a, const auto& b) { return a.second.order < b.second.order; });
    nlohmann::json list = nlohmann::json::array();
    for (const auto& [key, picked] : ordered) {
        nlohmann::json item{{"path", key.toStdString()}};
        if (picked.color) {
            item["color"] = picked.color->name().toStdString();
        }
        if (picked.dash) {
            item["dash"] = dash_name(*picked.dash);
        }
        list.push_back(std::move(item));
    }
    return list.dump();
}

void VideoColors::pick(const std::filesystem::path& path, std::optional<QColor> color, std::optional<LineDash> dash) {
    const QString key = path_key(path);
    Picked& picked = picked_[key];
    if (color && color->isValid()) {
        picked.color = QColor(color->name());  // opaque, as the name has it
    }
    if (dash) {
        picked.dash = dash;
    }
    picked.order = next_order_++;
    if (!picked.color && !picked.dash) {
        picked_.erase(key);
    }
    trim_picked();
    emit looks_changed();
    emit picks_changed();
}

void VideoColors::forget_pick(const std::filesystem::path& path) {
    if (picked_.erase(path_key(path)) > 0) {
        emit looks_changed();
        emit picks_changed();
    }
}

void VideoColors::fill_menu(QMenu& menu, const std::filesystem::path& path, QWidget* parent) {
    menu.setToolTipsVisible(true);  // Back to its own says what its own is
    const VideoLook look = look_for(path);
    const qreal ratio = parent != nullptr ? parent->devicePixelRatioF() : 1.0;
    QAction* color = menu.addAction(QIcon(look_swatch({.color = look.color, .dash = LineDash::solid}, 12, ratio)),
                                    app::tr("Color..."));
    color->setObjectName("lookColor");
    connect(color, &QAction::triggered, this, [this, path, parent] {
        const ColorChoice choice =
            choose_color(parent, app::tr("Choose video color"), look_for(path).color, app::tr("Reset color"));
        if (choice.outcome == ColorChoice::Outcome::chosen) {
            if (choice.color.name() != look_for(path).color.name()) {  // the same: nothing to keep
                pick(path, choice.color, std::nullopt);
            }
        } else if (choice.outcome == ColorChoice::Outcome::reset) {
            // Its own colour again, any line picked kept.
            const QString key = path_key(path);
            if (const auto found = picked_.find(key); found != picked_.end() && found->second.color) {
                const std::optional<LineDash> dash = found->second.dash;
                picked_.erase(found);
                if (dash) {
                    pick(path, std::nullopt, dash);
                } else {
                    emit looks_changed();
                    emit picks_changed();
                }
            }
        }
    });
    menu.addSeparator();
    auto* lines = new QActionGroup(&menu);
    const std::array<QString, 5> names{app::tr("Solid line"), app::tr("Dashed line"), app::tr("Dotted line"),
                                       app::tr("Dash-dot line"), app::tr("Long-dash line")};
    for (std::size_t index = 0; index < line_dashes.size(); ++index) {
        const LineDash dash = line_dashes[index];
        QAction* action = menu.addAction(QIcon(look_swatch({.color = look.color, .dash = dash}, 12, ratio)),
                                         names[index]);
        action->setCheckable(true);
        action->setChecked(dash == look.dash);
        if (dash == look.dash) {
            // In bold too: a style draws an action's icon, not its tick,
            // where it has one.
            QFont bold = action->font();
            bold.setBold(true);
            action->setFont(bold);
        }
        action->setObjectName(QString::fromLatin1(dash_name(dash)));
        lines->addAction(action);
        connect(action, &QAction::triggered, this, [this, path, dash] {
            if (dash != look_for(path).dash) {  // its own already: nothing to keep
                pick(path, std::nullopt, dash);
            }
        });
    }
    menu.addSeparator();
    QAction* back = menu.addAction(app::tr("Back to its own"));
    back->setObjectName("lookBack");
    back->setToolTip(app::tr("The color and line its place in the Videos list gives it."));
    back->setEnabled(picked(path));
    connect(back, &QAction::triggered, this, [this, path] { forget_pick(path); });
}

void VideoColors::choose(const std::filesystem::path& path, QWidget* parent) {
    QMenu menu(parent);
    fill_menu(menu, path, parent);
    menu.exec(QCursor::pos());
}

bool ColorSwatchDelegate::editorEvent(QEvent* event, QAbstractItemModel* model, const QStyleOptionViewItem& option,
                                      const QModelIndex& index) {
    const QEvent::Type type = event->type();
    if (type == QEvent::MouseButtonPress || type == QEvent::MouseButtonRelease ||
        type == QEvent::MouseButtonDblClick) {
        const auto* mouse = static_cast<QMouseEvent*>(event);
        QStyleOptionViewItem styled(option);
        initStyleOption(&styled, index);
        const QStyle* style = styled.widget != nullptr ? styled.widget->style() : nullptr;
        if (mouse->button() == Qt::LeftButton && style != nullptr &&
            style->subElementRect(QStyle::SE_ItemViewItemDecoration, &styled, styled.widget)
                .contains(mouse->position().toPoint())) {
            if (type == QEvent::MouseButtonRelease) {
                emit clicked(index.row());
            }
            return true;
        }
    }
    return QStyledItemDelegate::editorEvent(event, model, option, index);
}

}  // namespace vml::app
