// Central registry of keyboard shortcuts and Video Compare mouse bindings
// (persisted in Settings.key_bindings_json / mouse_bindings_json). Shared by
// window shortcuts, tooltips, F1 help, Video Compare, KeyGuide, and Settings >
// Shortcuts so all UI surfaces stay consistent.
#pragma once

#include <QKeySequence>
#include <QObject>
#include <QString>

#include <functional>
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

// Scope where an action's shortcuts are active.
enum class KeyGroup {
    window,         // Global across the main window.
    tabs,           // Global tab switching (Ctrl+1..8).
    videos,         // Videos table.
    graphs,         // Metric Graphs, Worst Frames, and Bitrate charts when focused.
    video_compare,  // Video Compare tab (yields to focused text inputs).
    // Worst Frames lists (fixed keys only, no customizable actions). Kept last
    // to preserve existing Settings card object-name numbering; display order is
    // defined by key_groups().
    worst_frames,
};

// Display order of groups in the F1 shortcut list and Settings > Shortcuts.
const std::vector<KeyGroup>& key_groups();

struct KeyAction {
    const char* id;                      // Stable settings.json key.
    KeyGroup group;
    const char* text;                    // Translatable label (N_), or nullptr when synthesized by action_text().
    std::vector<QKeySequence> defaults;  // At most two default bindings.
};

// All customizable key actions in display order (Video Compare actions are also assignable to mouse gestures).
const std::vector<KeyAction>& key_actions();
const KeyAction* key_action(std::string_view id);

// Localized label for `id`.
QString action_text(std::string_view id);
// Registers the main QTabWidget so `tab_1`..`tab_8` derive their labels from live tab titles.
void name_tabs_by(QTabWidget* tabs);
// Localized group heading.
QString group_text(KeyGroup group);
// Optional localized scope subtitle for groups whose heading is not self-explanatory.
QString group_where(KeyGroup group);

// Non-rebindable built-in shortcuts displayed alongside customizable actions
// in F1 help and Settings > Shortcuts.
struct FixedKey {
    KeyGroup group;
    QString keys;    // Platform-formatted key text (e.g. "Ctrl+PgDown, Ctrl+PgUp").
    QString action;  // Localized description.
};
std::vector<FixedKey> fixed_keys();

using KeyBindings = std::map<std::string, std::vector<QKeySequence>, std::less<>>;
// Borrow until the bindings change. An empty override explicitly unbinds an action.
const std::vector<QKeySequence>& keys_with(std::string_view id, const KeyBindings& bindings);
const std::vector<QKeySequence>& keys_for(std::string_view id);
// Returns true if `event` matches any active binding for `id` (ignores KeypadModifier;
// treats Shift+symbol like '+' as matching the bare symbol too).
bool matches(const QKeyEvent& event, std::string_view id);
bool matches(const QKeyEvent& event, const KeyAction& action);

// Serializes/deserializes user overrides (changed actions only; empty vector = unbound).
// parse_key_bindings() drops unknown/invalid/refused/clashing keys (user overrides
// take precedence over defaults) and logs each dropped entry.
KeyBindings parse_key_bindings(const std::string& json);
std::string key_bindings_json(const KeyBindings& bindings);

// Video Compare mouse gesture definitions (gesture ID -> default action ID, "" = none).
struct MouseGesture {
    const char* id;
    const char* default_action;
};
const std::vector<MouseGesture>& mouse_gestures();
QString gesture_text(std::string_view id);
// Action IDs assignable to mouse gestures, starting with "" (Nothing).
const std::vector<std::string>& mouse_actions();
using MouseBindings = std::map<std::string, std::string>;  // Changed gestures only.
MouseBindings parse_mouse_bindings(const std::string& json);
std::string mouse_bindings_json(const MouseBindings& bindings);
// Returns the active action ID for `gesture` ("" if unbound).
std::string action_for_gesture(std::string_view gesture);

// Activates new key/mouse bindings and emits key_bindings_signal()->changed().
void use_bindings(KeyBindings keys, MouseBindings mouse);
const KeyBindings& key_bindings();
const MouseBindings& mouse_bindings();
KeyBindingsSignal* key_bindings_signal();  // Emits changed().

// Returns a localized reason why `keys` cannot be bound in `group`, or empty if allowed
// (rejects reserved window/system/editing/dev keys and plain typing keys outside Video Compare/Graphs).
QString refused_key(const QKeySequence& keys, KeyGroup group);
// Returns the ID of another action whose active binding in an overlapping scope
// already uses `keys`, or nullopt if there is no clash.
std::optional<std::string> clashing_action(std::string_view id, const QKeySequence& keys,
                                           const KeyBindings& bindings);

// Tab-cycling shortcut: Ctrl+Tab (Control+Tab via MetaModifier on macOS to avoid Command+Tab).
inline QKeySequence next_tab_keys(bool back) {
#ifdef Q_OS_MACOS
    const Qt::KeyboardModifiers held = back ? Qt::MetaModifier | Qt::ShiftModifier : Qt::MetaModifier;
#else
    const Qt::KeyboardModifiers held = back ? Qt::ControlModifier | Qt::ShiftModifier : Qt::ControlModifier;
#endif
    return QKeySequence(QKeyCombination(held, Qt::Key_Tab));
}

// Formats key sequences in native text joined by ", ".
QString keys_text(const std::vector<QKeySequence>& keys);
// Formats a single key for Video Compare keycaps (arrow glyphs, localized "Space", else native text).
QString key_cap_text(const QKeySequence& keys);
// One-line summary of primary Video Compare shortcuts for the bottom hint label.
QString video_compare_hint();

}  // namespace vml::app
