// Settings > General > Settings file, and the weak segment profiles' Export
// and Import (PF-18): the settings carried to another PC or profile
// (settings_transfer.h).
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

#include "app_dialog.h"
#include "dialogs.h"
#include "i18n.h"
#include "settings_panel.h"
#include "theme.h"
#include "window_helpers.h"
#include "vml/python_json.h"
#include "vml/settings_transfer.h"
#include "vml/temp_files.h"

namespace vml::app {

namespace {

QString json_filter() { return app::tr("JSON files (*.json)"); }

// A folder setting's name, as Settings shows it.
QString folder_name(const std::string& key) {
    return key == "ffmpeg_dir"  ? app::tr("FFmpeg folder")
           : key == "cache_dir" ? app::tr("Saved results folder")
                                : app::tr("Export folder");
}

}  // namespace

QGroupBox* SettingsPanel::build_transfer_box() {
    auto* box = new QGroupBox(app::tr("Settings file"));
    auto* layout = new QVBoxLayout(box);
    auto* note = new QLabel(app::tr("Carry these settings to another PC or profile. Scrubbed leaves out what "
                                    "belongs to this PC: its folders, FFmpeg's folder, the GPU chosen, and the "
                                    "window's size and place. Complete keeps them, for PCs that share storage "
                                    "and keep FFmpeg in the same place. Neither holds a notification key, "
                                    "webhook or token."));
    note->setWordWrap(true);
    theme::style(note, "color: {muted};");
    layout->addWidget(note);
    auto* row = new QHBoxLayout;
    auto* export_button = new QPushButton(app::tr("Export settings"));
    export_button->setObjectName(QStringLiteral("exportSettingsButton"));
    auto* menu = new QMenu(export_button);
    menu->setToolTipsVisible(true);
    QAction* scrubbed = menu->addAction(app::tr("Scrubbed..."));
    scrubbed->setToolTip(app::tr("Without this PC's folders, FFmpeg's folder, GPU and window."));
    connect(scrubbed, &QAction::triggered, this, [this] { export_settings_file(SettingsExport::scrubbed); });
    QAction* complete = menu->addAction(app::tr("Complete..."));
    complete->setToolTip(app::tr("Everything but the notification keys, webhooks and tokens."));
    connect(complete, &QAction::triggered, this, [this] { export_settings_file(SettingsExport::complete); });
    export_button->setMenu(menu);
    row->addWidget(export_button);
    auto* import_button = new QPushButton(app::tr("Import settings..."));
    import_button->setObjectName(QStringLiteral("importSettingsButton"));
    import_button->setToolTip(app::tr("Takes a settings file's settings, and adds its weak segment profiles. "
                                      "VideoMetricsLab restarts to apply them."));
    connect(import_button, &QPushButton::clicked, this, [this] { import_file(false); });
    row->addWidget(import_button);
    row->addStretch(1);
    layout->addLayout(row);
    // An import restarts the app: not while a run would be stopped by it.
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
    import->setToolTip(app::tr("Adds the profiles of a profiles file, or of a settings file (its other settings "
                               "left out). A name already here is asked about."));
    connect(import, &QAction::triggered, this, [this] { import_file(true); });
    button->setMenu(menu);
    return button;
}

bool SettingsPanel::write_transfer_file(const QString& file, const nlohmann::ordered_json& document) {
    try {
        write_file_whole(path_of(file), python_json_dumps(document) + "\n");
        return true;
    } catch (const std::exception& error) {
        Message message;
        message.kind = MessageKind::failure;
        message.title = app::tr("Export");
        message.headline = app::tr("The file could not be written.");
        message.text = QString::fromStdString(error.what());
        dialogs_.message(message);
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
    read_typed_text();  // what the page shows, as it would be saved
    if (write_transfer_file(file, export_settings(settings_, kind))) {
        say(app::tr("Settings exported to {file}.", {{"file", QDir::toNativeSeparators(file)}}));
    }
}

void SettingsPanel::export_profiles_file(bool all) {
    read_typed_text();
    const SegmentProfile in_use = segment_profile_in_use(settings_);
    const QString name = in_use.name.empty() ? app::tr("Default") : text_of(in_use.name);
    const QString file = dialogs_.save_file(
        all ? app::tr("Export every profile") : app::tr("Export this profile"),
        all ? app::tr("Weak segment profiles") + QStringLiteral(".json") : name + QStringLiteral(".json"),
        json_filter());
    if (file.isEmpty()) {
        return;
    }
    const std::vector<std::string> names =
        all ? std::vector<std::string>{} : std::vector<std::string>{in_use.name.empty() ? "Default" : in_use.name};
    if (write_transfer_file(file, export_segment_profiles(settings_, names))) {
        say(app::tr("Profiles exported to {file}.", {{"file", QDir::toNativeSeparators(file)}}));
    }
}

void SettingsPanel::import_file(bool profiles_only) {
    if (!profiles_only && !settings_.unopened.empty()) {
        // settings.json could not be read as the app started: an import
        // would save over it (the defaults merged with the file's), which
        // every other save is refused (Settings::save_to). Said up front,
        // with the save's reason.
        Message refused;
        refused.kind = MessageKind::failure;
        refused.title = app::tr("Import settings");
        refused.headline = app::tr("Settings can't be imported now.");
        refused.text = tr_message(QString::fromStdString(settings_.unopened));
        dialogs_.message(refused);
        return;
    }
    const QString file = dialogs_.open_file(profiles_only ? app::tr("Import profiles") : app::tr("Import settings"),
                                            json_filter());
    if (file.isEmpty()) {
        return;
    }
    SettingsImport incoming;
    try {
        incoming = read_settings_import(path_of(file));
    } catch (const std::exception& error) {
        Message message;
        message.kind = MessageKind::failure;
        message.title = profiles_only ? app::tr("Import profiles") : app::tr("Import settings");
        message.headline = app::tr("This file can't be imported.");
        message.text = QString::fromStdString(error.what());
        dialogs_.message(message);
        return;
    }
    const bool whole = !profiles_only && incoming.kind.has_value();
    if (!whole) {
        incoming.settings = nlohmann::ordered_json::object();  // the profiles alone
        incoming.kind.reset();
    }
    read_typed_text();
    if (whole) {
        Message confirm;
        confirm.kind = MessageKind::question;
        confirm.title = app::tr("Import settings");
        confirm.headline = app::tr("Replace these settings with the file's?");
        confirm.text =
            (*incoming.kind == SettingsExport::complete
                 ? app::tr("A complete export: its folders, FFmpeg's folder, GPU and window replace this PC's too.")
                 : app::tr("A scrubbed export: this PC's folders, FFmpeg's folder, GPU and window stay as they "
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
    // A profile name taken here (with other rules): asked, once for all where asked to.
    const std::size_t conflicts = profile_conflicts(settings_, incoming).size();
    std::optional<ProfileConflict> for_all;
    const auto ask = [&](const std::string& name) {
        if (for_all) {
            return *for_all;
        }
        Message message;
        message.kind = MessageKind::question;
        message.title = profiles_only ? app::tr("Import profiles") : app::tr("Import settings");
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
    const SettingsImported imported = apply_settings_import(settings_, incoming, ask);
    if (whole && run_active_) {
        // A run started while a question waited: Import is locked for it (the run's folders, the restart).
        say(not_during_a_run_text(), ExportIndicator::Note::info);
        return;
    }
    // What it did, said before a restart takes the window away.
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
    if (!whole) {
        // The profiles alone: the page shows them, and they are saved as an edit.
        settings_.weak_segment_profiles_json = imported.settings.weak_segment_profiles_json;
        settings_.weak_segment_conditions = imported.settings.weak_segment_conditions;
        settings_.weak_segments_all = imported.settings.weak_segments_all;
        settings_.weak_segment_min_frames = imported.settings.weak_segment_min_frames;
        settings_.weak_segment_merge_frames = imported.settings.weak_segment_merge_frames;
        fill_weak_profiles();
        on_edited();
        Message done;
        done.title = app::tr("Import profiles");
        done.headline = app::tr("Profiles imported.");
        done.text = said.join(QStringLiteral("\n"));
        dialogs_.message(done);
        return;
    }
    // Saved as the window's settings, before the restart; where that fails
    // (said by the window), they are put back, and saved as such in case the
    // file took them after all: the page's next edit would save a mix of both.
    const Settings before = settings_;
    settings_ = imported.settings;
    if (!host_.save_now(imported.taken)) {
        settings_ = before;
        host_.save();
        return;
    }
    Message done;
    done.title = app::tr("Import settings");
    done.headline = app::tr("Settings imported. VideoMetricsLab restarts to apply them.");
    done.text = said.join(QStringLiteral("\n"));
    done.buttons = {{app::tr("Restart now"), MessageButton::Role::primary}};
    dialogs_.message(done);
    emit import_restart_requested();
}

}  // namespace vml::app
