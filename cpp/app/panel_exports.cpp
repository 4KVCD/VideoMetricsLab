#include "panel_exports.h"

#include <QImage>

#include <optional>

#include "i18n.h"
#include "window_helpers.h"

namespace vml::app {

void PanelExports::describe_data_save(SaveButton& button, const QString& what,
                                      const std::function<bool()>& shown) const {
    button.why_not = [this, shown] {
        return !shown()                               ? nothing_shown_text()
               : quick_saves().data_formats().empty() ? no_format_text()
                                                      : QString();
    };
    button.describe = [this, what] { return quick_save_tooltip(what, quick_saves().data_formats()); };
}

void PanelExports::save_data(const QString& stem, const std::function<std::string(const std::string& format)>& text) {
    const QuickSaves saves = quick_saves();
    saves.save_in_export_folder(data_files(stem, saves.data_formats(), text), reporter());
}

void PanelExports::save_picture(const QString& name, const QPixmap& picture) {
    quick_saves().save_in_export_folder({image_file(name, [&picture] { return picture; })}, reporter());
}

void PanelExports::save_data_as(const Dialogs& dialogs, const QString& title, const QString& stem,
                                const std::string& format, const std::function<std::string()>& text) {
    const bool json = format == "json";
    const QString path = dialogs.save_file(title, suggested_file_name(stem, json ? ".json" : ".csv"),
                                           json ? app::tr("JSON file (*.json)") : app::tr("CSV file (*.csv)"));
    report_to(reporter(), save_as(path, [&text](const QString& out) { return write_export_file(out, text()); }));
}

void PanelExports::save_picture_as(const Dialogs& dialogs, const QString& title, const QString& name,
                                   const QPixmap& picture) {
    const QString path = dialogs.save_file(title, name, app::tr("PNG image (*.png)"));
    report_to(reporter(),
              save_as(path, [&picture](const QString& out) { return write_image_file(out, picture.toImage()); }));
}

void PanelExports::save_graph_as(const Dialogs& dialogs, const QString& title, const QString& name,
                                 const QString& graph_title,
                                 const std::function<QPixmap(const QString& graph_title)>& picture) {
    if (const std::optional<QString> asked = ask_graph_title(dialogs, title, graph_title)) {
        save_picture_as(dialogs, title, name, picture(*asked));
    }
}

}  // namespace vml::app
