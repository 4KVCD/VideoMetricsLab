#include "run_words.h"

#include <QStringList>

#include <string>
#include <variant>

#include "i18n.h"
#include "window_helpers.h"
#include "vml/video_words.h"

namespace vml::app {

const Wording& app_wording() {
    static const Wording wording{
        [](std::string_view english, const WordingValues& values) {
            std::vector<NamedValue> named;
            for (const auto& [name, value] : values) {
                named.push_back({name.c_str(), std::visit([](const auto& held) { return FormatValue(held); }, value)});
            }
            return app::tr(qt_text(english), named).toStdString();
        },
    };
    return wording;
}

QString backup_lines(const std::vector<BackupUsed>& backups) {
    QStringList lines{app::tr("Backup method used:")};
    for (BackupUsed backup : backups) {
        backup.reason = tr_message(QString::fromStdString(backup.reason)).toStdString();
        lines.append(QStringLiteral("• ") + qt_text(format_fallback_note(backup, app_wording())));
    }
    return lines.join("\n");
}

}  // namespace vml::app
