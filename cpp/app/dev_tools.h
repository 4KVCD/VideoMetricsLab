// Developer-only inspection and test utilities, gated behind VML_DEV=1 at startup.
// Provides shortcuts to dump UI state JSON, capture window PNGs, cycle themes/languages, overlay
// tab order or widget object names, and simulate run states. See tools/vm/README.md.
#pragma once

#include <QKeySequence>
#include <QString>
#include <QTimer>
#include <QWidget>

#include <filesystem>
#include <functional>
#include <vector>

#include <nlohmann/json.hpp>

namespace vml::app::dev {

// True when VML_DEV=1.
bool enabled();

enum class Command {
    dump_state,      // Write visible UI tree JSON to ui-state.json
    save_picture,    // Save main window screenshot to window.png
    next_look,       // Cycle through themes (light and dark)
    tab_order,       // Toggle numbered Tab-order overlay
    names,           // Toggle widget object-name outline overlay
    next_language,   // Cycle languages including pseudo-long-text (restarts)
    forced_state,    // Cycle simulated run states
};

struct Key {
    Command command;
    QKeySequence keys;
    const char* what;  // Untranslated description for logs and docs
};

// Ctrl+Alt+Shift+F1..F7 (disjoint from user shortcuts and text inputs).
const std::vector<Key>& keys();

// Resolves startup language: honours VML_DEV_LANGUAGE=long_text only when `enabled`,
// and strips `long_text` if persisted in settings when dev tools are off.
QString startup_language(const QString& saved, const QString& asked, bool enabled);

// Output directory for developer dumps (the profile's log directory).
std::filesystem::path output_folder();

// Serializes all visible windows (main first, then dialogs/popups) and their visible widget trees,
// plus theme, language, focus path, and device pixel ratio, to JSON.
nlohmann::json describe(QWidget* main_window);

nlohmann::json describe_widget(const QWidget* widget, const QWidget* window);

// Returns visible, enabled Tab-focusable widgets in `window` in Qt's focus-chain order.
std::vector<QWidget*> tab_stops(QWidget* window);

// Click-through overlay painting either numbered Tab stops or widget object-name outlines.
class Overlay : public QWidget {
    Q_OBJECT

public:
    enum class Mode { none, tab_order, names };
    explicit Overlay(QWidget* window);
    Mode mode() const { return mode_; }
    void set_mode(Mode mode);

protected:
    void paintEvent(QPaintEvent* event) override;

private:
    void follow_window();
    Mode mode_ = Mode::none;
    QTimer refresh_;
};

// Installs the global dev-shortcut event filter once when enabled(). Invokes `run` asynchronously.
void install(QObject* owner, std::function<void(Command)> run);

}  // namespace vml::app::dev
