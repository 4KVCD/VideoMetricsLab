#include "key_bindings.h"

#include <QKeyEvent>
#include <QPointer>
#include <QTabWidget>

#include <algorithm>
#include <string>
#include <utility>

#include <nlohmann/json.hpp>

#include "dev_tools.h"
#include "i18n.h"
#include "vml/app_log.h"
#include "vml/settings.h"
#include "zoom.h"

namespace vml::app {

namespace {

const app_log::Logger logger("vml.keys");

QKeySequence key(QKeyCombination combination) { return QKeySequence(combination); }

KeyBindings& keys_in_use() {
    static KeyBindings bindings;
    return bindings;
}

QPointer<QTabWidget>& named_tabs() {
    static QPointer<QTabWidget> tabs;
    return tabs;
}

MouseBindings& mouse_in_use() {
    static MouseBindings bindings;
    return bindings;
}

bool window_wide(KeyGroup group) { return group == KeyGroup::window || group == KeyGroup::tabs; }

// Whether keys of the two groups would work in one place.
bool same_place(KeyGroup one, KeyGroup other) { return one == other || window_wide(one) || window_wide(other); }

// `bindings` without a key two actions would share where both work, or one
// refused: a default a later version gave a key the user bound elsewhere, or
// a settings file edited by hand. Two actions with one key would have Qt fire
// neither. The user's own keys are kept first, in the table's order; then
// the others' defaults, less a key taken, which leaves that action changed.
// Each key left out is logged.
KeyBindings without_clashes(KeyBindings bindings) {
    std::vector<std::pair<KeyGroup, QKeySequence>> kept;
    const auto taken = [&kept](KeyGroup group, const QKeySequence& keys) {
        return std::any_of(kept.begin(), kept.end(), [&](const auto& one) {
            return one.second == keys && same_place(one.first, group);
        });
    };
    const auto keep = [&](const KeyAction& action, const std::vector<QKeySequence>& keys) {
        std::vector<QKeySequence> left;
        for (const QKeySequence& one : keys) {
            const std::string named = one.toString(QKeySequence::PortableText).toStdString();
            if (!refused_key(one, action.group).isEmpty()) {
                logger.warning("Key bindings: " + named + " left out of " + action.id + ": kept for the window");
            } else if (taken(action.group, one)) {
                logger.warning("Key bindings: " + named + " left out of " + action.id + ": another action has it");
            } else {
                kept.emplace_back(action.group, one);
                left.push_back(one);
            }
        }
        return left;
    };
    for (const KeyAction& action : key_actions()) {
        if (const auto changed = bindings.find(action.id); changed != bindings.end()) {
            changed->second = keep(action, changed->second);
        }
    }
    for (const KeyAction& action : key_actions()) {
        if (!bindings.contains(action.id)) {
            if (std::vector<QKeySequence> left = keep(action, action.defaults); left.size() != action.defaults.size()) {
                bindings[action.id] = std::move(left);
            }
        }
    }
    return bindings;
}

}  // namespace

const std::vector<KeyAction>& key_actions() {
    // Windows' usual keys where there is one (Ctrl+O to open, F1 for help,
    // Ctrl+, for settings), F5 to start as Visual Studio and many encoders
    // do, with Shift+F5 to stop it and F6 beside it to pause. Video Compare:
    // a player's (Space, the arrows); frame steps on , and . as mpv's; the
    // worst frames on Page Up and Page Down, as a player's chapters.
    static const std::vector<KeyAction> all{
        {"add_videos", KeyGroup::window, {key(Qt::CTRL | Qt::Key_O)}},
        {"choose_reference", KeyGroup::window, {key(Qt::CTRL | Qt::SHIFT | Qt::Key_O)}},
        {"import_run", KeyGroup::window, {key(Qt::CTRL | Qt::Key_I)}},
        {"calculate", KeyGroup::window, {key(Qt::Key_F5)}},
        {"pause", KeyGroup::window, {key(Qt::Key_F6)}},
        {"cancel", KeyGroup::window, {key(Qt::SHIFT | Qt::Key_F5)}},
        {"export_all", KeyGroup::window, {key(Qt::CTRL | Qt::Key_E)}},
        {"settings", KeyGroup::window, {key(Qt::CTRL | Qt::Key_Comma)}},
        {"shortcuts", KeyGroup::window, {key(Qt::Key_F1)}},
        {"tab_1", KeyGroup::tabs, {key(Qt::CTRL | Qt::Key_1)}},
        {"tab_2", KeyGroup::tabs, {key(Qt::CTRL | Qt::Key_2)}},
        {"tab_3", KeyGroup::tabs, {key(Qt::CTRL | Qt::Key_3)}},
        {"tab_4", KeyGroup::tabs, {key(Qt::CTRL | Qt::Key_4)}},
        {"tab_5", KeyGroup::tabs, {key(Qt::CTRL | Qt::Key_5)}},
        {"tab_6", KeyGroup::tabs, {key(Qt::CTRL | Qt::Key_6)}},
        {"tab_7", KeyGroup::tabs, {key(Qt::CTRL | Qt::Key_7)}},
        {"tab_8", KeyGroup::tabs, {key(Qt::CTRL | Qt::Key_8)}},
        {"remove_selected", KeyGroup::videos, {QKeySequence(QKeySequence::Delete)}},
        {"graph_previous_frame", KeyGroup::graphs, {key(Qt::Key_Left)}},
        {"graph_next_frame", KeyGroup::graphs, {key(Qt::Key_Right)}},
        {"graph_back_ten", KeyGroup::graphs, {key(Qt::SHIFT | Qt::Key_Left)}},
        {"graph_forward_ten", KeyGroup::graphs, {key(Qt::SHIFT | Qt::Key_Right)}},
        {"graph_first_frame", KeyGroup::graphs, {key(Qt::Key_Home)}},
        {"graph_last_frame", KeyGroup::graphs, {key(Qt::Key_End)}},
        {"graph_page_back", KeyGroup::graphs, {key(Qt::Key_PageUp)}},
        {"graph_page_forward", KeyGroup::graphs, {key(Qt::Key_PageDown)}},
        {"graph_zoom_in", KeyGroup::graphs, {key(Qt::Key_Plus), key(Qt::Key_Equal)}},
        {"graph_zoom_out", KeyGroup::graphs, {key(Qt::Key_Minus)}},
        {"graph_whole", KeyGroup::graphs, {key(Qt::Key_0)}},
        {"play_pause", KeyGroup::video_compare, {key(Qt::Key_Space)}},
        {"show_source", KeyGroup::video_compare, {key(Qt::Key_S)}},
        {"previous_video", KeyGroup::video_compare, {key(Qt::Key_Left)}},
        {"next_video", KeyGroup::video_compare, {key(Qt::Key_Right)}},
        {"previous_frame", KeyGroup::video_compare, {key(Qt::Key_Comma)}},
        {"next_frame", KeyGroup::video_compare, {key(Qt::Key_Period)}},
        {"previous_worst", KeyGroup::video_compare, {key(Qt::Key_PageUp)}},
        {"next_worst", KeyGroup::video_compare, {key(Qt::Key_PageDown)}},
        {"worst_or_segments", KeyGroup::video_compare, {key(Qt::Key_W)}},
        {"zoom_fit", KeyGroup::video_compare, {key(Qt::CTRL | Qt::Key_0)}},
        {"zoom_100", KeyGroup::video_compare, {}},
        {"zoom_toggle", KeyGroup::video_compare, {}},
        {"zoom_in", KeyGroup::video_compare, {}},
        {"zoom_out", KeyGroup::video_compare, {}},
    };
    return all;
}

const KeyAction* key_action(std::string_view id) {
    const auto& all = key_actions();
    const auto found = std::find_if(all.begin(), all.end(), [id](const KeyAction& action) { return action.id == id; });
    return found != all.end() ? &*found : nullptr;
}

QString action_text(std::string_view id) {
    static const std::map<std::string_view, const char*> texts{
        {"add_videos", N_("Add files")},
        {"choose_reference", N_("Choose the reference")},
        {"import_run", N_("Import run file...")},
        {"calculate", N_("Calculate metrics")},
        {"pause", N_("Pause / resume")},
        {"cancel", N_("Cancel")},
        {"export_all", N_("Export")},
        {"settings", N_("Settings")},
        {"shortcuts", N_("Keyboard shortcuts")},
        {"remove_selected", N_("Remove selected")},
        {"graph_previous_frame", N_("Previous frame")},  // as Video Compare's
        {"graph_next_frame", N_("Next frame")},
        {"graph_back_ten", N_("Ten frames back")},
        {"graph_forward_ten", N_("Ten frames forward")},
        {"graph_first_frame", N_("The first frame")},
        {"graph_last_frame", N_("The last frame")},
        {"graph_page_back", N_("Back the graph's width")},
        {"graph_page_forward", N_("Forward the graph's width")},
        {"graph_zoom_in", N_("Zoom in")},
        {"graph_zoom_out", N_("Zoom out")},
        {"graph_whole", N_("The whole graph")},
        {"play_pause", N_("Play / pause")},
        {"show_source", N_("Hold to see the source")},
        {"previous_video", N_("Previous test video")},
        {"next_video", N_("Next test video")},
        {"previous_frame", N_("Previous frame")},
        {"next_frame", N_("Next frame")},
        {"previous_worst", N_("Previous worst")},  // the buttons' text
        {"next_worst", N_("Next worst")},
        {"worst_or_segments", N_("Worst frames or weak segments")},
        {"zoom_fit", N_("Fit to window")},
        {"zoom_toggle", N_("Fit to window or 100%")},
        {"zoom_in", N_("Zoom in")},
        {"zoom_out", N_("Zoom out")},
    };
    if (id == "zoom_100") {
        return percent_text(1.0);
    }
    if (id.starts_with("tab_") && named_tabs() != nullptr) {  // tab_1 the first
        const int index = std::stoi(std::string(id.substr(4))) - 1;
        return named_tabs()->tabText(index).remove(QLatin1Char('&'));
    }
    if (id.empty()) {
        return app::tr("Nothing");
    }
    const auto found = texts.find(id);
    return found != texts.end() ? app::tr(found->second) : QString::fromUtf8(id.data(), static_cast<qsizetype>(id.size()));
}

void name_tabs_by(QTabWidget* tabs) { named_tabs() = tabs; }

const std::vector<KeyGroup>& key_groups() {
    static const std::vector<KeyGroup> all{KeyGroup::window, KeyGroup::tabs,         KeyGroup::videos,
                                           KeyGroup::graphs, KeyGroup::worst_frames, KeyGroup::video_compare};
    return all;
}

QString group_text(KeyGroup group) {
    switch (group) {
    case KeyGroup::window:
        return app::tr("Anywhere in the window");
    case KeyGroup::tabs:
        return app::tr("Go to a tab");
    case KeyGroup::videos:
        return app::tr("Videos");
    case KeyGroup::graphs:
        return app::tr("Graphs");
    case KeyGroup::video_compare:
        return app::tr("Video Compare");
    case KeyGroup::worst_frames:
        return app::tr("Worst Frames");
    }
    return {};
}

QString group_where(KeyGroup group) {
    // The graphs' keys work once a graph has the focus, on three tabs; the
    // other headings say where theirs work.
    return group == KeyGroup::graphs
               ? app::tr("Metric Graphs, Worst Frames and the Bitrate Viewer, once a graph is clicked or reached "
                         "with Tab")
               : QString();
}

std::vector<FixedKey> fixed_keys() {
    const auto text = [](std::initializer_list<QKeySequence> keys) { return keys_text(std::vector(keys)); };
    // Worst Frames' lists take both Return and the keypad's Enter: named as
    // the Shortcuts page's own text names the key in each language ("press
    // Enter or F2"), which Qt's key names don't always match (German's
    // "Enter" against the page's "Eingabe").
    const QString enter = app::tr("Enter");
    return {
        {KeyGroup::window, text({next_tab_keys(false), next_tab_keys(true)}), app::tr("Next or previous tab")},
        {KeyGroup::window, text({QKeySequence(Qt::CTRL | Qt::Key_PageDown), QKeySequence(Qt::CTRL | Qt::Key_PageUp)}),
         app::tr("Next or previous section of Settings, or metric of Metric Graphs, Worst Frames or Video Compare")},
        {KeyGroup::window,
         text({QKeySequence(Qt::Key_Left), QKeySequence(Qt::Key_Right), QKeySequence(Qt::Key_Home),
               QKeySequence(Qt::Key_End)}),
         app::tr("Previous, next, first or last metric, once Tab reaches the metric pills")},
        {KeyGroup::worst_frames, enter, app::tr("Open the selected row of Worst Frames' lists in Video Compare")},
        {KeyGroup::graphs, text({QKeySequence(Qt::Key_Menu), QKeySequence(Qt::SHIFT | Qt::Key_F10)}),
         app::tr("The graph's menu, with Show frame in Video Compare")},
        {KeyGroup::graphs, text({QKeySequence(Qt::Key_Escape)}), app::tr("Hide the cursor")},
    };
}

std::vector<QKeySequence> keys_with(std::string_view id, const KeyBindings& bindings) {
    if (const auto changed = bindings.find(std::string(id)); changed != bindings.end()) {
        return changed->second;
    }
    const KeyAction* action = key_action(id);
    return action != nullptr ? action->defaults : std::vector<QKeySequence>{};
}

std::vector<QKeySequence> keys_for(std::string_view id) { return keys_with(id, keys_in_use()); }

bool matches(const QKeyEvent& event, std::string_view id) {
    const Qt::KeyboardModifiers modifiers = event.modifiers() & ~Qt::KeypadModifier;
    const auto code = Qt::Key(event.key());
    const std::vector<QKeySequence> keys = keys_for(id);
    const auto has = [&keys](Qt::KeyboardModifiers held, Qt::Key key) {
        return std::find(keys.begin(), keys.end(), QKeySequence(QKeyCombination(held, key))) != keys.end();
    };
    // A symbol Shift types (+ on many layouts) as the symbol alone too.
    const bool symbol = code > Qt::Key_Space && code <= Qt::Key_AsciiTilde && !(code >= Qt::Key_A && code <= Qt::Key_Z) &&
                        !(code >= Qt::Key_0 && code <= Qt::Key_9);
    return has(modifiers, code) || (symbol && modifiers.testFlag(Qt::ShiftModifier) &&
                                    has(modifiers & ~Qt::ShiftModifier, code));
}

KeyBindings parse_key_bindings(const std::string& json) {
    KeyBindings bindings;
    const nlohmann::json data = nlohmann::json::parse(json, nullptr, false);
    if (!data.is_object()) {
        return bindings;
    }
    for (auto item = data.begin(); item != data.end(); ++item) {
        if (key_action(item.key()) == nullptr || !item.value().is_array()) {
            logger.warning("Key bindings: left out " + item.key());
            continue;
        }
        std::vector<QKeySequence> keys;
        for (const nlohmann::json& text : item.value()) {
            const QKeySequence keys_read =
                text.is_string() ? QKeySequence::fromString(QString::fromStdString(text.get<std::string>()),
                                                            QKeySequence::PortableText)
                                 : QKeySequence();
            // One combination of a key Qt knows (it reads nonsense as
            // Key_unknown, or as several).
            if (keys_read.count() != 1 || keys_read[0].key() == Qt::Key_unknown || keys.size() == 2) {
                logger.warning("Key bindings: a key of " + item.key() + " left out");
                continue;
            }
            keys.push_back(keys_read);
        }
        bindings[item.key()] = std::move(keys);
    }
    return without_clashes(std::move(bindings));
}

std::string key_bindings_json(const KeyBindings& bindings) {
    nlohmann::json data = nlohmann::json::object();
    for (const auto& [id, keys] : bindings) {
        nlohmann::json list = nlohmann::json::array();
        for (const QKeySequence& one : keys) {
            list.push_back(one.toString(QKeySequence::PortableText).toStdString());
        }
        data[id] = std::move(list);
    }
    return data.dump();
}

const std::vector<MouseGesture>& mouse_gestures() {
    // A player's: the wheel steps; Ctrl and the wheel zoom. A click does
    // nothing unless given something.
    static const std::vector<MouseGesture> all{
        {"click", ""},                     {"double_click", "zoom_toggle"},  {"middle", "show_source"},
        {"wheel_up", "previous_frame"},    {"wheel_down", "next_frame"},     {"ctrl_wheel_up", "zoom_in"},
        {"ctrl_wheel_down", "zoom_out"},   {"back", "previous_video"},       {"forward", "next_video"},
    };
    return all;
}

QString gesture_text(std::string_view id) {
    static const std::map<std::string_view, const char*> texts{
        {"click", N_("Click")},
        {"double_click", N_("Double-click")},
        {"middle", N_("Middle button (held)")},
        {"wheel_up", N_("Wheel up")},
        {"wheel_down", N_("Wheel down")},
        {"ctrl_wheel_up", N_("Ctrl+wheel up")},
        {"ctrl_wheel_down", N_("Ctrl+wheel down")},
        {"back", N_("Back button")},
        {"forward", N_("Forward button")},
    };
    const auto found = texts.find(id);
    return found != texts.end() ? app::tr(found->second) : QString();
}

const std::vector<std::string>& mouse_actions() {
    // The worst frames' are given to no gesture by default, nor is
    // Play/Pause: a click on it can't go with an action on the double-click
    // (mouse_bindings_without_clash), and the double-click zooms.
    static const std::vector<std::string> all{"",           "play_pause",     "show_source",    "previous_video",
                                              "next_video", "previous_frame", "next_frame",     "previous_worst",
                                              "next_worst", "worst_or_segments", "zoom_fit",   "zoom_100",
                                              "zoom_toggle", "zoom_in",       "zoom_out"};
    return all;
}

MouseBindings parse_mouse_bindings(const std::string& json) {
    MouseBindings bindings;
    const nlohmann::json data = nlohmann::json::parse(mouse_bindings_without_clash(json), nullptr, false);
    if (!data.is_object()) {
        return bindings;
    }
    const auto& gestures = mouse_gestures();
    const auto& actions = mouse_actions();
    for (auto item = data.begin(); item != data.end(); ++item) {
        const bool known_gesture = std::any_of(gestures.begin(), gestures.end(),
                                               [&](const MouseGesture& gesture) { return gesture.id == item.key(); });
        if (!known_gesture || !item.value().is_string() ||
            std::find(actions.begin(), actions.end(), item.value().get<std::string>()) == actions.end()) {
            logger.warning("Mouse bindings: left out " + item.key());
            continue;
        }
        bindings[item.key()] = item.value().get<std::string>();
    }
    return bindings;
}

std::string mouse_bindings_json(const MouseBindings& bindings) {
    nlohmann::json data = nlohmann::json::object();
    for (const auto& [gesture, action] : bindings) {
        data[gesture] = action;
    }
    return data.dump();
}

std::string action_for_gesture(std::string_view gesture) {
    const auto changed = mouse_in_use().find(std::string(gesture));
    if (changed != mouse_in_use().end()) {
        return changed->second;
    }
    for (const MouseGesture& known : mouse_gestures()) {
        if (known.id == gesture) {
            return known.default_action;
        }
    }
    return {};
}

void use_bindings(KeyBindings keys, MouseBindings mouse) {
    keys_in_use() = std::move(keys);
    mouse_in_use() = std::move(mouse);
    emit key_bindings_signal()->changed();
}

const KeyBindings& key_bindings() { return keys_in_use(); }
const MouseBindings& mouse_bindings() { return mouse_in_use(); }

KeyBindingsSignal* key_bindings_signal() {
    static KeyBindingsSignal signal;
    return &signal;
}

QString refused_key(const QKeySequence& keys, KeyGroup group) {
    if (keys.isEmpty()) {
        return {};
    }
    const QKeyCombination combination = keys[0];
    const Qt::KeyboardModifiers modifiers = combination.keyboardModifiers();
    const int code = combination.key();
    const QString named = keys.toString(QKeySequence::NativeText);
    // The window's own: moving the focus and between tabs, closing,
    // pressing, the menus' keys (the graphs', the tables' and the Save
    // buttons' context menus; Alt+Down opens a Save button's or a drop-down's
    // list), the system's window keys, the text boxes' editing keys, and the
    // developers' keys (dev_tools.h, a branch of their own).
#ifdef Q_OS_MACOS
    // Command (Qt's Control there) with Q quits, W closes, H hides, M minimizes.
    const bool system_key = modifiers == Qt::ControlModifier &&
                            (code == Qt::Key_Q || code == Qt::Key_W || code == Qt::Key_H || code == Qt::Key_M);
#else
    // Alt+F4 closes the window, Alt+Space opens its window menu.
    const bool system_key = modifiers == Qt::AltModifier && (code == Qt::Key_F4 || code == Qt::Key_Space);
#endif
    const bool own_key = code == Qt::Key_Tab || code == Qt::Key_Backtab || code == Qt::Key_Escape ||
                         code == Qt::Key_Return || code == Qt::Key_Enter || code == Qt::Key_Menu || system_key ||
                         (modifiers == Qt::ShiftModifier && code == Qt::Key_F10) ||
                         (modifiers == Qt::AltModifier && code == Qt::Key_Down) ||
                         // Settings' sections, Metric Graphs' metrics (pass_ctrl_tab_up)
                         (modifiers == Qt::ControlModifier && (code == Qt::Key_PageDown || code == Qt::Key_PageUp)) ||
                         std::any_of(dev::keys().begin(), dev::keys().end(),
                                     [&keys](const dev::Key& key) { return key.keys == keys; });
    bool editing_key = false;
    for (const QKeySequence::StandardKey standard :
         {QKeySequence::Copy, QKeySequence::Cut, QKeySequence::Paste, QKeySequence::Undo, QKeySequence::Redo,
          QKeySequence::SelectAll}) {
        const QList<QKeySequence> bound = QKeySequence::keyBindings(standard);
        editing_key = editing_key || bound.contains(keys);
    }
    if (own_key || editing_key) {
        return app::tr("{keys} is kept for the window itself.", {{"keys", named}});
    }
    // A plain key everywhere in the window would be taken from the text
    // boxes; Video Compare's keys give way to a text box with the focus, and
    // the graphs' work only while a graph has it.
    const bool plain = (modifiers & (Qt::ControlModifier | Qt::AltModifier | Qt::MetaModifier)) == 0;
    const bool function_key = (code >= Qt::Key_F1 && code <= Qt::Key_F35) || code == Qt::Key_Delete ||
                              code == Qt::Key_Insert || code == Qt::Key_Pause;
    if (group != KeyGroup::video_compare && group != KeyGroup::graphs && plain && !function_key) {
        return app::tr("{keys} would stop typing in text boxes: add Ctrl or Alt.", {{"keys", named}});
    }
    return {};
}

std::optional<std::string> clashing_action(std::string_view id, const QKeySequence& keys,
                                           const KeyBindings& bindings) {
    const KeyAction* action = key_action(id);
    if (action == nullptr || keys.isEmpty()) {
        return std::nullopt;
    }
    for (const KeyAction& other : key_actions()) {
        if (other.id == id) {
            continue;
        }
        if (!same_place(other.group, action->group)) {
            continue;
        }
        const std::vector<QKeySequence> theirs = keys_with(other.id, bindings);
        if (std::find(theirs.begin(), theirs.end(), keys) != theirs.end()) {
            return std::string(other.id);
        }
    }
    return std::nullopt;
}

QString key_cap_text(const QKeySequence& keys) {
    switch (keys[0].toCombined()) {
    case Qt::Key_Left: return QString::fromUtf8("\xE2\x86\x90");   // ←
    case Qt::Key_Right: return QString::fromUtf8("\xE2\x86\x92");  // →
    case Qt::Key_Space: return app::tr("Space");
    default: return keys.toString(QKeySequence::NativeText);
    }
}

QString video_compare_hint() {
    QStringList parts;
    const auto part = [&parts](const QString& keys, const QString& action) {
        parts.append(app::tr("{keys}: {action}", {{"keys", keys}, {"action", action}}));
    };
    if (const std::vector<QKeySequence> source = keys_for("show_source"); !source.empty()) {
        part(key_cap_text(source.front()), action_text("show_source"));
    }
    const std::vector<QKeySequence> previous = keys_for("previous_video");
    const std::vector<QKeySequence> next = keys_for("next_video");
    if (!previous.empty() && !next.empty()) {
        part(key_cap_text(previous.front()) + QStringLiteral("/") + key_cap_text(next.front()),
             app::tr("Switch test video"));
    }
    if (const std::vector<QKeySequence> play = keys_for("play_pause"); !play.empty()) {
        part(key_cap_text(play.front()), action_text("play_pause"));
    }
    return parts.join(QString::fromUtf8("   \xC2\xB7   "));  // ·
}

QString keys_text(const std::vector<QKeySequence>& keys) {
    QStringList names;
    for (const QKeySequence& one : keys) {
        names.append(one.toString(QKeySequence::NativeText));
    }
    return names.join(QStringLiteral(", "));
}

}  // namespace vml::app
