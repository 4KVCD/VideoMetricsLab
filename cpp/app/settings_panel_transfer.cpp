// Settings > General > Settings file and Weak segments Export/Import handlers
// (wraps settings_transfer.h for transferring settings and profiles between PCs).
#include <QDir>
#include <QGroupBox>
#include <QHBoxLayout>
#include <QLabel>
#include <QMenu>
#include <QPushButton>
#include <QVBoxLayout>

#include <exception>
#include <optional>
#include <string>
#include <utility>

#include "app_dialog.h"
#include "dialogs.h"
#include "i18n.h"
#include "label_widgets.h"
#include "settings_panel.h"
#include "window_helpers.h"
#include "vml/python_json.h"
#include "vml/settings_transfer.h"
#include "vml/temp_files.h"

namespace vml::app {

namespace {

QString json_filter() { return app::tr("JSON files (*.json)"); }

void transfer_failed(const Dialogs& dialogs, const QString& title, const QString& headline, const QString& text) {
    Message message;
    message.kind = MessageKind::failure;
    message.title = title;
    message.headline = headline;
    message.text = text;
    dialogs.message(message);
}

// Localized display label for a folder setting key.
QString folder_name(const std::string& key) {
    return key == "ffmpeg_dir"  ? app::tr("FFmpeg folder")
           : key == "cache_dir" ? app::tr("Saved results folder")
                                : app::tr("Export folder");
}

}  // namespace

QGroupBox* SettingsPanel::build_transfer_box() {
    auto* box = new QGroupBox(app::tr("Settings file"));
    auto* layout = new QVBoxLayout(box);
    layout->addWidget(muted_note(app::tr("Export or import settings between PCs or profiles. Portable omits PC-specific "
                                         "paths, GPU selection, and window geometry. Full includes them for PCs with "
                                         "matching folder layouts. Notification keys, webhooks, and tokens are never "
                                         "exported.")));
    auto* row = new QHBoxLayout;
    auto* export_button = new QPushButton(app::tr("Export settings"));
    export_button->setObjectName(QStringLiteral("exportSettingsButton"));
    auto* menu = new QMenu(export_button);
    menu->setToolTipsVisible(true);
    QAction* scrubbed = menu->addAction(app::tr("Portable (omit PC paths)..."));
    scrubbed->setToolTip(app::tr("Omits PC-specific folders, FFmpeg path, GPU selection, and window geometry."));
    connect(scrubbed, &QAction::triggered, this, [this] { export_settings_file(SettingsExport::scrubbed); });
    QAction* complete = menu->addAction(app::tr("Full (include PC paths)..."));
    complete->setToolTip(app::tr("Includes all settings except notification keys, webhooks, and tokens."));
    connect(complete, &QAction::triggered, this, [this] { export_settings_file(SettingsExport::complete); });
    export_button->setMenu(menu);
    row->addWidget(export_button);
    auto* import_button = new QPushButton(app::tr("Import settings..."));
    import_button->setObjectName(QStringLiteral("importSettingsButton"));
    import_button->setToolTip(app::tr("Applies settings from a settings file and merges its weak segment profiles. "
                                      "VideoMetricsLab will restart to apply them."));
    connect(import_button, &QPushButton::clicked, this, [this] { import_file(false); });
    row->addWidget(import_button);
    row->addStretch(1);
    layout->addLayout(row);
    // Disable import during an active run since a full import triggers an app restart.
    run_locked_.push_back(import_button);
    return box;
}

QPushButton* SettingsPanel::build_profile_transfer_button() {
    auto* button = new QPushButton(app::tr("Export/Import"));
    button->setObjectName(QStringLiteral("weakProfileTransfer"));
    auto* menu = new QMenu(button);
    menu->setToolTipsVisible(true);
    connect(menu->addAction(app::tr("Export this profile...")), &QAction::triggered, this,
            [this] { export_profiles_file(false); });
    connect(menu->addAction(app::tr("Export every profile...")), &QAction::triggered, this,
            [this] { export_profiles_file(true); });
    QAction* import = menu->addAction(app::tr("Import profiles..."));
    import->setToolTip(app::tr("Imports profiles from a profiles file or settings file (ignoring other settings). "
                               "Prompts if a profile name already exists."));
    connect(import, &QAction::triggered, this, [this] { import_file(true); });
    button->setMenu(menu);
    return button;
}

bool SettingsPanel::write_transfer_file(const QString& file, const nlohmann::ordered_json& document) {
    try {
        write_file_whole(path_of(file), python_json_dumps(document) + "\n");
        return true;
    } catch (const std::exception& error) {
        transfer_failed(dialogs_, app::tr("Export"), app::tr("The file could not be written."),
                        QString::fromStdString(error.what()));
        return false;
    }
}

void SettingsPanel::export_settings_file(SettingsExport kind) {
    const QString suggested = kind == SettingsExport::scrubbed
                                  ? QStringLiteral("VideoMetricsLab settings.json")
                                  : QStringLiteral("VideoMetricsLab settings (complete).json");
    const QString file = dialogs_.save_file(app::tr("Export settings"), suggested, json_filter());
    if (file.isEmpty()) {
        return;
    }
    read_typed_text();  // Include any uncommitted text-field edits in the export
    if (write_transfer_file(file, export_settings(settings_, kind))) {
        say(app::tr("Settings exported to {file}.", {{"file", QDir::toNativeSeparators(file)}}));
    }
}

void SettingsPanel::export_profiles_file(bool all) {
    read_typed_text();
    const auto profile = selected_weak_profile();
    const QString name = profile.empty() ? app::tr("Default") : text_of(profile);
    const QString file = dialogs_.save_file(
        all ? app::tr("Export every profile") : app::tr("Export this profile"),
        all ? app::tr("Weak segment profiles") + QStringLiteral(".json") : name + QStringLiteral(".json"),
        json_filter());
    if (file.isEmpty()) {
        return;
    }
    const std::vector<std::string> names =
        all ? std::vector<std::string>{} : std::vector<std::string>{profile};
    if (write_transfer_file(file, export_segment_profiles(settings_, names))) {
        say(app::tr("Profiles exported to {file}.", {{"file", QDir::toNativeSeparators(file)}}));
    }
}

void SettingsPanel::import_file(bool profiles_only) {
    const QString title = profiles_only ? app::tr("Import profiles") : app::tr("Import settings");
    if (!settings_.unopened.empty()) {
        // Refuse import if settings.json failed to load at startup: Settings::save_to
        // blocks writes to avoid overwriting a corrupted file with defaults.
        transfer_failed(dialogs_, title,
                        profiles_only ? app::tr("Profiles can't be imported now.") : app::tr("Settings can't be imported now."),
                        tr_message(QString::fromStdString(settings_.unopened)));
        return;
    }
    const QString file = dialogs_.open_file(title, json_filter());
    if (file.isEmpty()) {
        return;
    }
    SettingsImport incoming;
    try {
        incoming = read_settings_import(path_of(file));
    } catch (const std::exception& error) {
        transfer_failed(dialogs_, title, app::tr("This file can't be imported."), QString::fromStdString(error.what()));
        return;
    }
    const bool whole = !profiles_only && incoming.kind.has_value();
    if (!whole) {
        incoming.settings = nlohmann::ordered_json::object();  // Profiles-only import
        incoming.kind.reset();
    }
    read_typed_text();
    if (whole) {
        Message confirm;
        confirm.kind = MessageKind::question;
        confirm.title = title;
        confirm.headline = app::tr("Replace these settings with the file's?");
        confirm.text =
            (*incoming.kind == SettingsExport::complete
                 ? app::tr("A full export: its folders, FFmpeg's folder, GPU and window replace this PC's too.")
                 : app::tr("A portable export: this PC's folders, FFmpeg's folder, GPU and window stay as they "
                           "are.")) +
            QStringLiteral("\n\n") +
            app::tr("Its weak segment profiles are added to these. Notification keys, webhooks and tokens stay "
                    "as they are here. VideoMetricsLab restarts to apply the settings.");
        confirm.buttons = {{app::tr("Import and restart"), MessageButton::Role::primary},
                           {app::tr("Cancel"), MessageButton::Role::plain}};
        if (dialogs_.message(confirm).button != 0) {
            return;
        }
    }
    // Prompt on conflicting weak-segment profile names (with "apply to all" when multiple clash).
    const std::size_t conflicts = profile_conflicts(settings_, incoming).size();
    std::optional<ProfileConflict> for_all;
    const auto ask = [&](const std::string& name) {
        if (for_all) {
            return *for_all;
        }
        Message message;
        message.kind = MessageKind::question;
        message.title = title;
        message.headline = app::tr("A profile named {name} is already here.", {{"name", text_of(name)}});
        message.text = app::tr("Its rules differ from the file's. Replace it, keep both (the file's named {name} "
                               "(2)), or skip the file's?",
                               {{"name", text_of(name)}});
        message.buttons = {{app::tr("Replace"), MessageButton::Role::plain},
                           {app::tr("Keep both"), MessageButton::Role::primary},
                           {app::tr("Skip"), MessageButton::Role::plain}};
        message.default_button = 1;
        message.escape_button = 2;
        if (conflicts > 1) {
            message.check = app::tr("Do the same for the other names already here");
        }
        const MessageAnswer answer = dialogs_.message(message);
        const ProfileConflict chosen = answer.button == 0   ? ProfileConflict::replace
                                       : answer.button == 1 ? ProfileConflict::keep_both
                                                            : ProfileConflict::skip;
        if (answer.checked) {
            for_all = chosen;
        }
        return chosen;
    };
    SettingsImported imported = apply_settings_import(settings_, incoming, ask);
    if (whole && run_active_) {
        // Re-check run lock in case a run started while the confirmation dialogs were open.
        say(not_during_a_run_text(), ExportIndicator::Note::info);
        return;
    }
    // Summarize changes before restarting (or after saving profiles).
    QStringList said;
    if (whole) {
        said << ntr("{count} setting changed.", "{count} settings changed.", imported.settings_changed);
    }
    said << app::tr("Weak segment profiles: {added} added, {replaced} replaced, {skipped} skipped.",
                    {{"added", imported.profiles_added},
                     {"replaced", imported.profiles_replaced},
                     {"skipped", imported.profiles_skipped}});
    for (const auto& [key, folder] : imported.missing_folders) {
        said << app::tr("Not on this PC: {setting}, {folder}.",
                        {{"setting", folder_name(key)}, {"folder", text_of(folder)}});
    }
    Message done;
    if (whole) {
        // Keep the previous settings for rollback until the synchronous save succeeds.
        std::swap(settings_, imported.settings);
        if (!host_.save_now(imported.taken)) {
            std::swap(settings_, imported.settings);
            host_.save();
            return;
        }
        done.title = title;
        done.headline = app::tr("Settings imported. VideoMetricsLab restarts to apply them.");
        done.buttons = {{app::tr("Restart now"), MessageButton::Role::primary}};
    } else {
        store_segment_profiles(settings_, segment_profiles(imported.settings));
        fill_weak_profiles();
        on_edited();
        done.title = app::tr("Import profiles");
        done.headline = app::tr("Profiles imported.");
    }
    done.text = said.join(QStringLiteral("\n"));
    dialogs_.message(done);
    if (whole) emit import_restart_requested();
}

}  // namespace vml::app
