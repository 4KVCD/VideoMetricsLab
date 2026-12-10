// The window's key and mouse bindings: one table of every action that has a
// key (its id, where it works, its default keys), and the user's changes to
// them from Settings > Shortcuts (Settings.key_bindings_json and
// mouse_bindings_json). The window's shortcuts, the buttons' tooltips, the
// list of keys (F1), Video Compare's keys and mouse, its key guide and the
// Settings page all read them here, so none can say a key another doesn't
// have.
#pragma once

#include <QKeySequence>
#include <QObject>
#include <QString>

#include <map>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

class QKeyEvent;
class QTabWidget;

namespace vml::app {

class KeyBindingsSignal : public QObject {
    Q_OBJECT

signals:
    void changed();
};

// Where an action's keys work.
enum class KeyGroup {
    window,         // anywhere in the window (its shortcuts)
    tabs,           // anywhere: go to a tab
    videos,         // the Videos table
    graphs,         // the graphs of Metric Graphs, Worst Frames and the Bitrate Viewer, once one has the focus
    video_compare,  // the Video Compare tab, unless a text box has the focus
    // Worst Frames' lists: a key the tab keeps (fixed_keys), no action of the
    // table's. Last, so the others' numbers (the Settings cards' object
    // names) stay as they were; listed in key_groups()' order.
    worst_frames,
};

// Every group, in the order F1's list and Settings > Shortcuts show them:
// the key table's, with Worst Frames after the graphs.
const std::vector<KeyGroup>& key_groups();

struct KeyAction {
    const char* id;  // stable: what settings.json names it by
    KeyGroup group;
    const char* text;  // what it does (N_); none for a tab and 100%, which action_text names
    std::vector<QKeySequence> defaults;  // at most two
};

// Every action that has a key, in the list's order. Video Compare's are also
// the ones a mouse gesture can be given (mouse_actions).
const std::vector<KeyAction>& key_actions();
const KeyAction* key_action(std::string_view id);

// What an action does, as the list says it (translated).
QString action_text(std::string_view id);
// The window's tabs, whose titles name the Go to a tab actions (tab_1 is
// the first). Without, those are named by their ids.
void name_tabs_by(QTabWidget* tabs);
// A group's heading (translated).
QString group_text(KeyGroup group);
// Where a group's keys work, where its heading alone doesn't say
// (translated); empty where it does.
QString group_where(KeyGroup group);

// A key the window keeps for itself, which can't be changed: Qt's own tab
// keys, the keys that step the tabs inside a tab, the metric pills' arrows,
// the graphs' menu keys, Worst Frames' Enter. F1's list and Settings > Shortcuts show them under
// their group, after the actions.
struct FixedKey {
    KeyGroup group;
    QString keys;    // as the system names them ("Ctrl+PgDown, Ctrl+PgUp")
    QString action;  // translated
};
std::vector<FixedKey> fixed_keys();

// The keys an action has with `bindings`: the user's there, else its
// defaults. Empty when unbound there.
using KeyBindings = std::map<std::string, std::vector<QKeySequence>>;
std::vector<QKeySequence> keys_with(std::string_view id, const KeyBindings& bindings);
// The keys an action has now (keys_with the bindings in use).
std::vector<QKeySequence> keys_for(std::string_view id);
// Whether a key press is one of an action's keys (modifiers as pressed; the
// keypad's left out; a symbol typed with Shift, as + is on many layouts, also
// as the symbol alone).
bool matches(const QKeyEvent& event, std::string_view id);

// The user's changes (KeyBindings): changed actions only, each with its
// keys (empty: unbound).
// From and to settings.json's text. Unknown actions and keys Qt can't read
// are left out, and so are keys refused and keys two actions would share
// where both work: the user's are kept first, and a default an action loses
// so leaves it changed. Each is logged.
KeyBindings parse_key_bindings(const std::string& json);
std::string key_bindings_json(const KeyBindings& bindings);

// The mouse in Video Compare: what each gesture does. Gestures by id, each to
// an action id ("" for nothing).
struct MouseGesture {
    const char* id;
    const char* default_action;
};
const std::vector<MouseGesture>& mouse_gestures();
QString gesture_text(std::string_view id);
// The actions a gesture can be given, "" (nothing) first.
const std::vector<std::string>& mouse_actions();
using MouseBindings = std::map<std::string, std::string>;  // changed gestures only
MouseBindings parse_mouse_bindings(const std::string& json);
std::string mouse_bindings_json(const MouseBindings& bindings);
// The action a gesture does now ("" for nothing).
std::string action_for_gesture(std::string_view gesture);

// The bindings in use from now on; key_bindings_signal() says so.
void use_bindings(KeyBindings keys, MouseBindings mouse);
const KeyBindings& key_bindings();
const MouseBindings& mouse_bindings();
KeyBindingsSignal* key_bindings_signal();  // emits changed()

// Why `keys` can't be given to an action of `group` ("" when it can): a key
// the window keeps for itself (Tab, Esc, Copy and Paste, the developers'
// keys), or, outside Video Compare, one that would stop typing in text boxes.
QString refused_key(const QKeySequence& keys, KeyGroup group);
// The other action that has `keys` where `id`'s would work too: the same
// group, or any group against a window-wide one. Nothing if none.
std::optional<std::string> clashing_action(std::string_view id, const QKeySequence& keys,
                                           const KeyBindings& bindings);

// The window's next-tab key, Ctrl+Tab (Control+Tab on macOS, where Command+Tab
// is the system's app switcher: QuietTabWidget); `back`: with Shift.
inline QKeySequence next_tab_keys(bool back) {
#ifdef Q_OS_MACOS
    const Qt::KeyboardModifiers held = back ? Qt::MetaModifier | Qt::ShiftModifier : Qt::MetaModifier;
#else
    const Qt::KeyboardModifiers held = back ? Qt::ControlModifier | Qt::ShiftModifier : Qt::ControlModifier;
#endif
    return QKeySequence(QKeyCombination(held, Qt::Key_Tab));
}

// Keys as the system names them ("Ctrl+O, Ctrl+P", in the window's language).
QString keys_text(const std::vector<QKeySequence>& keys);
// A key as Video Compare shows it on screen: the arrows as arrows, Space by
// its name (translated), any other as the system names it.
QString key_cap_text(const QKeySequence& keys);
// Video Compare's line of its main keys ("S: Hold to see the source · ←/→:
// Switch test video · Space: Play / pause"), from the keys in use.
QString video_compare_hint();

}  // namespace vml::app
