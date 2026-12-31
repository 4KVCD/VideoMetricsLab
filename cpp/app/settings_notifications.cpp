// Settings > Notifications page: run-end triggers, service credentials and secret
// storage (DPAPI encryption vs plain text), and notification message templates with preview.
#include <QCheckBox>
#include <QComboBox>
#include <QDateTime>
#include <QFormLayout>
#include <QGroupBox>
#include <QHBoxLayout>
#include <QLabel>
#include <QLineEdit>
#include <QListWidget>
#include <QMenu>
#include <QPlainTextEdit>
#include <QPushButton>
#include <QSignalBlocker>
#include <QSpinBox>
#include <QStackedWidget>
#include <QStyle>
#include <QTextDocument>
#include <QTimer>
#include <QVBoxLayout>

#include <cmath>
#include <initializer_list>
#include <map>
#include <string>
#include <utility>
#include <vector>

#include "i18n.h"
#include "label_widgets.h"
#include "metric_order.h"
#include "notifier.h"
#include "setting_controls.h"
#include "settings_panel.h"
#include "theme.h"
#include "window_helpers.h"
#include "vml/metrics.h"
#include "vml/notifications.h"

namespace vml::app {

namespace {

// Plain-text template editor sized to display `lines` lines without scrollbars,
// accounting for document margin, frame border, and contents margins.
QPlainTextEdit* template_editor(const std::string& text, int lines) {
    auto* editor = new QPlainTextEdit(qt_text(text));
    editor->setTabChangesFocus(true);
    const QMargins margins = editor->contentsMargins();
    const int around = static_cast<int>(std::ceil(2 * editor->document()->documentMargin())) +
                       2 * editor->frameWidth() + margins.top() + margins.bottom();
    editor->setFixedHeight(editor->fontMetrics().lineSpacing() * lines + around + 2);
    return editor;
}

// Tooltip text describing available template placeholder fields.
QString fields_help() {
    return app::tr(
        "Placeholders are filled in when the notification is sent.\n\n"
        "Title & message: {outcome}, {duration}, {reference}, {finished}, {app}, {video_count}, {scored_count}, "
        "{failed_count}, and {videos} (one line per test video).\n\n"
        "Per-video line: {name}, {status}, {frames}, {scores} (all means), {scores.min} (or any stat), or specific "
        "metrics like {vmaf}, {vmaf.min}, {ssimulacra2.worst_1}. Missing metrics show a dash. Leave a line blank to "
        "omit it.");
}

// Builds HTML hint text, substituting `{link}` with an anchor tag when `url` is provided.
QString service_hint(const QString& words, const char* url = nullptr, const QString& shown = QString()) {
    QString html = words.toHtmlEscaped();
    if (url != nullptr) {
        html.replace("{link}", QStringLiteral("<a href=\"%1\">%2</a>")
                                   .arg(QString::fromLatin1(url), shown.toHtmlEscaped()));
    }
    return html;
}

// Populates the service selector list/stack in notification_services() order and keeps checkboxes synced.
void wire_service_list(QWidget* owner, QListWidget* list, QStackedWidget* pages,
                       const std::map<std::string_view, std::pair<QWidget*, QCheckBox*>>& controls) {
    std::vector<QCheckBox*> boxes;  // Indexed in lockstep with list rows
    for (const std::string_view name : notification_services()) {
        const auto& [page, enabled] = controls.at(name);
        pages->addWidget(page);
        boxes.push_back(enabled);
        auto* item = new QListWidgetItem(qt_text(name), list);
        item->setData(Qt::UserRole, item->text());
        item->setFlags(item->flags() | Qt::ItemIsUserCheckable);
        item->setCheckState(enabled->isChecked() ? Qt::Checked : Qt::Unchecked);
        // Each item belongs to the fixed service list for its entire lifetime.
        QObject::connect(enabled, &QCheckBox::toggled, list, [list, item](bool checked) {
            const QSignalBlocker blocker(list);
            item->setCheckState(checked ? Qt::Checked : Qt::Unchecked);
        });
    }
    QObject::connect(list, &QListWidget::itemChanged, owner, [list, boxes = std::move(boxes)](QListWidgetItem* item) {
        boxes[static_cast<std::size_t>(list->row(item))]->setChecked(item->checkState() == Qt::Checked);
    });
    QObject::connect(list, &QListWidget::currentRowChanged, pages, &QStackedWidget::setCurrentIndex);
    list->setCurrentRow(0);
    // Size the list to show all services without scrollbars.
    list->setVerticalScrollBarPolicy(Qt::ScrollBarAlwaysOff);
    list->setHorizontalScrollBarPolicy(Qt::ScrollBarAlwaysOff);
    list->setFixedWidth(list->sizeHintForColumn(0) + 2 * list->frameWidth() +
                        list->style()->pixelMetric(QStyle::PM_IndicatorWidth) + 24);
    list->setMinimumHeight(list->sizeHintForRow(0) * list->count() + 2 * list->frameWidth() + 4);
}

}  // namespace

struct NotificationsState : QObject {
    explicit NotificationsState(QObject* parent) : QObject(parent) {}

    Notifier* test_notifier_ = nullptr;
    // Trim service addresses and mentions on every save, even before focus leaves the field.
    std::vector<std::pair<std::string*, QLineEdit*>> service_edits_;
    // Pairs of (Settings secret member, QLineEdit) toggled by Show keys.
    std::vector<std::pair<std::string*, QLineEdit*>> secret_edits_;
    QTimer* template_typing_ = nullptr;
    QWidget* last_template_ = nullptr;
};

void SettingsPanel::save_pending_edit() {
    if (notifications_ != nullptr && notifications_->template_typing_ != nullptr && notifications_->template_typing_->isActive()) {
        notifications_->template_typing_->stop();
        on_edited();
    }
}

QWidget* SettingsPanel::build_notifications_page() {
    notifications_ = new NotificationsState(this);
    notifications_->test_notifier_ = new Notifier(this);
    connect(notifications_->test_notifier_, &Notifier::sent, this, [this](const QString& service, const QString& error) {
        // Replace any prior notification note for this service on the status indicator.
        const QString from = note_from::notification(service);
        if (error.isEmpty()) {
            say(app::tr("Notification sent to {service}.", {{"service", service}}), ExportIndicator::Note::done, from);
        } else {
            say(app::tr("Couldn't send the notification to {service}: {error}", {{"service", service}, {"error", error}}),
                ExportIndicator::Note::failed, from);
        }
    });
    notifications_->template_typing_ = new QTimer(this);
    notifications_->template_typing_->setSingleShot(true);
    notifications_->template_typing_->setInterval(600);
    connect(notifications_->template_typing_, &QTimer::timeout, this, [this] { on_edited(); });

    auto* page = new QWidget;
    auto* columns = new QHBoxLayout(page);
    auto* left = new QVBoxLayout;
    // Build Keys box first so `show_keys` exists when secret_edit() creates service fields.
    QGroupBox* keys = build_keys_box();
    for (QGroupBox* box : {build_notify_when_box(), build_services_box(), keys}) {
        left->addWidget(box);
    }
    left->addStretch(1);
    auto* right = new QVBoxLayout;
    right->addWidget(build_message_box());
    right->addStretch(1);
    columns->addLayout(left, 2);
    columns->addLayout(right, 3);
    show_secret_note();
    show_notification_preview();
    return page;
}

QGroupBox* SettingsPanel::build_notify_when_box() {
    auto* box = new QGroupBox(app::tr("When a run ends"));
    auto* layout = new QVBoxLayout(box);
    notify_finished = checkbox(&Settings::notify_finished, app::tr("Finished"));
    notify_with_failures = checkbox(&Settings::notify_with_failures, app::tr("Finished with failures"));
    notify_cancelled = checkbox(&Settings::notify_cancelled, app::tr("Canceled"));
    auto* outcomes = new QHBoxLayout;
    for (QCheckBox* check : {notify_finished, notify_with_failures, notify_cancelled}) {
        outcomes->addWidget(check);
    }
    outcomes->addStretch(1);
    layout->addLayout(outcomes);
    notify_min_minutes = new QSpinBox;
    notify_min_minutes->setRange(0, 24 * 60);
    notify_min_minutes->setSuffix(app::tr(" min"));
    notify_min_minutes->setSpecialValueText(app::tr("Every run"));
    const QString min_minutes_tip =
        app::tr("Skips notifications for quick runs shorter than this duration (0 notifies for every run).");
    notify_min_minutes->setToolTip(min_minutes_tip);
    bind(notify_min_minutes, &Settings::notify_min_minutes);
    auto* length = new QHBoxLayout;
    auto* length_label = new QLabel(app::tr("Only for runs of at least:"));
    length_label->setToolTip(min_minutes_tip);
    length->addWidget(length_label);
    length->addWidget(notify_min_minutes);
    length->addStretch(1);
    layout->addLayout(length);
    return box;
}

QGroupBox* SettingsPanel::build_services_box() {
    auto* box = new QGroupBox(app::tr("Services"));
    auto* layout = new QHBoxLayout(box);
    notify_services = new QListWidget;
    notify_services->setObjectName("notificationServices");
    service_pages = new QStackedWidget;

    const auto field = [this](std::string& stored, auto& edits) {
        auto* edit = new QLineEdit;
        connect(edit, &QLineEdit::editingFinished, this, [this] { on_edited(); });
        edits.emplace_back(&stored, edit);
        return edit;
    };
    const auto service_edit = [&](std::string& stored, const QString& placeholder) {
        auto* edit = field(stored, notifications_->service_edits_);
        edit->setText(qt_text(stored));
        edit->setPlaceholderText(placeholder);
        return edit;
    };
    const auto secret_edit = [&](std::string& stored, const QString& placeholder = {}) {
        auto* edit = field(stored, notifications_->secret_edits_);
        edit->setEchoMode(show_keys->isChecked() ? QLineEdit::Normal : QLineEdit::Password);
        const auto secret = secret_of(stored);
        if (secret) edit->setText(qt_text(*secret));
        edit->setPlaceholderText(secret ? placeholder
                                        : app::tr("Saved by another Windows user or on another PC: enter it again"));
        return edit;
    };

    // Register each form here, then put the list and stack in notification_services() order.
    std::map<std::string_view, std::pair<QWidget*, QCheckBox*>> controls;
    const auto service_page = [this, &controls](std::string_view name, QCheckBox*& enabled, bool Settings::*on,
                                                std::initializer_list<std::pair<QString, QWidget*>> rows,
                                                const QString& hint_text) {
        const QString service = qt_text(name);
        auto* page = new QWidget;
        auto* form = new QFormLayout(page);
        form->setContentsMargins(0, 0, 0, 0);
        enabled = checkbox(on, app::tr("Send to {service}", {{"service", service}}));
        form->addRow(enabled);
        for (const auto& [label, widget] : rows) {
            if (label.isEmpty()) {
                form->addRow(widget);
            } else {
                form->addRow(label, widget);
            }
        }
        auto* note = new QLabel(hint_text);
        note->setWordWrap(true);
        note->setOpenExternalLinks(true);
        note->setTextFormat(Qt::RichText);
        theme::style(note, "color: {muted};");
        auto* test = new QPushButton(app::tr("Send test"));
        connect(test, &QPushButton::clicked, this, [this, service] { send_notification_test(service); });
        auto* row = new QHBoxLayout;
        row->addWidget(note, 1);
        row->addWidget(test, 0, Qt::AlignTop);
        form->addRow(row);
        controls.emplace(name, std::pair{page, enabled});
    };

    // Pushover
    pushover_user = secret_edit(settings_.pushover_user);
    pushover_token = secret_edit(settings_.pushover_token);
    pushover_priority = combo(&Settings::pushover_priority,
                              {{app::tr("Lowest"), -2}, {app::tr("Low"), -1},
                               {app::tr("Normal"), 0}, {app::tr("High"), 1}});
    service_page(
        "Pushover", pushover_enabled, &Settings::pushover_enabled,
        {{app::tr("User key:"), pushover_user},
         {app::tr("Application token:"), pushover_token},
         {app::tr("Priority:"), pushover_priority}},
        service_hint(app::tr("Your user key is on {link}'s front page once signed in; make an application there for its token."), "https://pushover.net", "pushover.net"));

    // Discord
    discord_webhook = secret_edit(settings_.discord_webhook);
    auto* discord_mention = service_edit(settings_.discord_mention, app::tr("No one"));
    discord_mention->setToolTip(app::tr("Who to ping in the notification: <@&role_ID> for a role, <@user_ID> for a "
                                        "user (enable Discord Developer Mode and right-click > Copy ID), @here, or "
                                        "@everyone. Leave blank for no ping."));
    discord_mention_when = combo(&Settings::discord_mention_when,
                                 {{app::tr("When a run has failures or is canceled"), "problems"},
                                  {app::tr("Every run"), "always"}});
    discord_silent = checkbox(&Settings::discord_silent,
                              app::tr("Send without a push or a sound when no one is mentioned"));
    service_page(
        "Discord", discord_enabled, &Settings::discord_enabled,
        {{app::tr("Webhook URL:"), discord_webhook},
         {app::tr("Mention:"), discord_mention},
         {app::tr("Mention them:"), discord_mention_when},
         {QString(), discord_silent}},
        service_hint(app::tr("Create a webhook in channel settings under Integrations > Webhooks and paste its URL. "
                "Each test video is formatted as its own embed field.")));

    // Gotify
    gotify_url = service_edit(settings_.gotify_url, "https://gotify.example.org");
    gotify_token = secret_edit(settings_.gotify_token);
    gotify_priority = new QSpinBox;
    gotify_priority->setRange(0, 10);
    bind(gotify_priority, &Settings::gotify_priority);
    service_page(
        "Gotify", gotify_enabled, &Settings::gotify_enabled,
        {{app::tr("Server:"), gotify_url},
         {app::tr("Application token:"), gotify_token},
         {app::tr("Priority:"), gotify_priority}},
        service_hint(app::tr("Enter your Gotify server URL and an application token from its Apps tab. "
                "Plain http:// sends tokens unencrypted—use it only on a trusted local network.")));

    // ntfy
    auto* ntfy_url = service_edit(settings_.ntfy_url, "https://ntfy.sh");
    ntfy_topic = secret_edit(settings_.ntfy_topic);
    ntfy_topic->setToolTip(app::tr("Anyone who knows a topic name on a public server can read its messages, so "
                                   "choose a hard-to-guess name (up to 64 letters, digits, - or _)."));
    ntfy_token = secret_edit(settings_.ntfy_token, app::tr("Only for a topic that needs one"));
    ntfy_priority = combo(&Settings::ntfy_priority,
                          {{app::tr("Lowest"), 1}, {app::tr("Low"), 2}, {app::tr("Normal"), 3},
                           {app::tr("High"), 4}, {app::tr("Highest"), 5}});
    service_page(
        "ntfy", ntfy_enabled, &Settings::ntfy_enabled,
        {{app::tr("Server:"), ntfy_url},
         {app::tr("Topic:"), ntfy_topic},
         {app::tr("Access token:"), ntfy_token},
         {app::tr("Priority:"), ntfy_priority}},
        service_hint(app::tr("Subscribe to the topic in the ntfy app ({link}). A topic on your own server can need an access "
                "token."), "https://ntfy.sh", "ntfy.sh"));

    // Pushbullet
    pushbullet_token = secret_edit(settings_.pushbullet_token);
    auto* pushbullet_device = service_edit(settings_.pushbullet_device, app::tr("Every device"));
    service_page(
        "Pushbullet", pushbullet_enabled, &Settings::pushbullet_enabled,
        {{app::tr("Access token:"), pushbullet_token}, {app::tr("Device iden:"), pushbullet_device}},
        service_hint(app::tr("Make an access token in {link}, Settings > Account."), "https://www.pushbullet.com/#settings/account", "pushbullet.com"));

    // Slack
    slack_webhook = secret_edit(settings_.slack_webhook);
    service_page(
        "Slack", slack_enabled, &Settings::slack_enabled, {{app::tr("Webhook URL:"), slack_webhook}},
        service_hint(app::tr("Add Incoming Webhooks to a Slack app, pick the channel, and copy the webhook's URL "
                "(https://hooks.slack.com/...).")));

    // Telegram
    telegram_token = secret_edit(settings_.telegram_token);
    auto* telegram_chat = service_edit(settings_.telegram_chat, app::tr("A chat's ID, or @channelname"));
    telegram_silent = checkbox(&Settings::telegram_silent, app::tr("Send without a sound"));
    service_page(
        "Telegram", telegram_enabled, &Settings::telegram_enabled,
        {{app::tr("Bot token:"), telegram_token}, {app::tr("Chat:"), telegram_chat}, {QString(), telegram_silent}},
        service_hint(app::tr("Make a bot with {link} for its token, and send it a message: the chat's ID is in "
                "api.telegram.org/bot<token>/getUpdates."), "https://t.me/BotFather", "@BotFather"));

    // Webhook
    webhook_url = secret_edit(settings_.webhook_url);
    webhook_header = secret_edit(settings_.webhook_header, app::tr("Optional: Authorization: Bearer ..."));
    service_page(
        "Webhook", webhook_enabled, &Settings::webhook_enabled,
        {{app::tr("URL:"), webhook_url}, {app::tr("Header:"), webhook_header}},
        service_hint(app::tr("Any URL that accepts HTTP POST (such as Home Assistant, n8n, or a custom script) receives the "
                "run summary and per-video stats as JSON. Plain http:// is unencrypted—use it only on a trusted "
                "local network.")));

    wire_service_list(this, notify_services, service_pages, controls);
    layout->addWidget(notify_services);
    layout->addWidget(service_pages, 1);
    return box;
}

QGroupBox* SettingsPanel::build_keys_box() {
    auto* box = new QGroupBox(app::tr("Keys"));
    auto* layout = new QVBoxLayout(box);
    secret_storage = new QComboBox;
    secret_storage->setToolTip(
        app::tr("Where notification API tokens and webhooks are saved. Encrypting them keeps secrets out of the "
                "plain-text settings file."));
    secret_storage->addItem(app::tr("Encrypted for this Windows user"), true);
    secret_storage->addItem(app::tr("As plain text in settings.json"), false);
    if (secrets_can_be_encrypted()) {
        bind(secret_storage, &Settings::notify_secrets_encrypted);
    } else {
        secret_storage->setItemData(0, 0, Qt::UserRole - 1);  // Disable Windows-only encryption.
        show_value(secret_storage, false);
    }
    connect(secret_storage, &QComboBox::currentIndexChanged, this, [this] { show_secret_note(); });
    show_keys = new QCheckBox(app::tr("Show keys"));
    connect(show_keys, &QCheckBox::toggled, this, [this](bool shown) {
        for (const auto& [stored, edit] : notifications_->secret_edits_) {
            edit->setEchoMode(shown ? QLineEdit::Normal : QLineEdit::Password);
        }
    });
    auto* row = new QHBoxLayout;
    row->addWidget(new QLabel(app::tr("Stored:")));
    row->addWidget(secret_storage);
    row->addStretch(1);
    row->addWidget(show_keys);
    layout->addLayout(row);
    // Show a warning glyph and attention color when storing keys in plain text.
    auto* note_row = new QHBoxLayout;
    secret_glyph = new WarningGlyph;
    note_row->addWidget(secret_glyph, 0, Qt::AlignTop);
    secret_note = new QLabel;
    secret_note->setObjectName("secretNote");
    secret_note->setWordWrap(true);
    note_row->addWidget(secret_note, 1);
    layout->addLayout(note_row);
    return box;
}

QGroupBox* SettingsPanel::build_message_box() {
    auto* box = new QGroupBox(app::tr("Message"));
    auto* layout = new QVBoxLayout(box);
    notify_presets = new QPushButton(app::tr("Start from"));
    auto* presets = new QMenu(notify_presets);
    for (const NotificationPreset& preset : notification_presets()) {
        presets->addAction(preset.name, this, [this, preset] {
            QWidget* const editing = notifications_->last_template_;  // Preserve active template target across programmatic updates
            notify_title->setText(qt_text(preset.title));
            notify_message->setPlainText(qt_text(preset.message));
            notify_video_line->setPlainText(qt_text(preset.video_line));
            notifications_->last_template_ = editing;
            notifications_->template_typing_->stop();
            show_notification_preview();
            on_edited();
        });
    }
    notify_presets->setMenu(presets);
    auto* insert_field = new QPushButton(app::tr("Insert field"));
    insert_field->setToolTip(fields_help());
    auto* fields = new QMenu(insert_field);
    const auto add_field = [this](QMenu* menu, const QString& field) {
        menu->addAction(field, this, [this, field] { insert_notification_field(field); });
    };
    const auto add_statistics = [add_field](QMenu* menu, const QString& key) {
        for (const std::string_view statistic : notification_statistics()) {
            add_field(menu, statistic == "mean" ? QString("{%1}").arg(key)
                                                : QString("{%1.%2}").arg(key).arg(statistic));
        }
    };
    QMenu* run_fields = fields->addMenu(app::tr("The run"));
    for (const char* field : {"{outcome}", "{duration}", "{reference}", "{finished}", "{app}", "{video_count}",
                              "{scored_count}", "{failed_count}", "{videos}"}) {
        add_field(run_fields, field);
    }
    QMenu* video_fields = fields->addMenu(app::tr("Each test video"));
    for (const char* field : {"{name}", "{status}", "{frames}"}) {
        add_field(video_fields, field);
    }
    video_fields->addSeparator();
    add_statistics(video_fields, "scores");
    // Populate per-metric field submenus in display order and rebuild if metrics are reordered.
    const auto add_metric_fields = [video_fields, add_statistics] {
        for (const MetricDefinition* metric : shown_metrics()) {
            add_statistics(video_fields->addMenu(qt_text(metric->label)), qt_text(metric->key));
        }
    };
    add_metric_fields();
    connect(&metric_order_signal(), &MetricOrderSignal::changed, video_fields, [video_fields, add_metric_fields] {
        qDeleteAll(video_fields->findChildren<QMenu*>(Qt::FindDirectChildrenOnly));
        add_metric_fields();
    });
    insert_field->setMenu(fields);
    auto* buttons = new QHBoxLayout;
    buttons->addWidget(notify_presets);
    buttons->addWidget(insert_field);
    buttons->addStretch(1);
    layout->addLayout(buttons);

    auto* form = new QFormLayout;
    notify_title = new QLineEdit(qt_text(settings_.notify_title));
    notify_message = template_editor(settings_.notify_message, 5);
    notify_video_line = template_editor(settings_.notify_video_line, 4);
    form->addRow(app::tr("Title:"), notify_title);
    form->addRow(app::tr("Message:"), notify_message);
    form->addRow(app::tr("Each test video:"), notify_video_line);
    layout->addLayout(form);
    const auto edited = [this](QWidget* editor) {
        notifications_->last_template_ = editor;
        show_notification_preview();
        notifications_->template_typing_->start();
    };
    connect(notify_title, &QLineEdit::textEdited, this, [this, edited] { edited(notify_title); });
    for (QPlainTextEdit* editor : {notify_message, notify_video_line}) {
        connect(editor, &QPlainTextEdit::textChanged, this, [editor, edited] { edited(editor); });
    }
    notifications_->last_template_ = notify_message;

    auto* preview_label = new QLabel(app::tr("Preview"));
    theme::style(preview_label, "color: {muted};");
    layout->addWidget(preview_label);
    notify_preview = new QLabel;
    notify_preview->setObjectName("notificationPreview");
    notify_preview->setWordWrap(true);
    notify_preview->setTextFormat(Qt::RichText);
    notify_preview->setAlignment(Qt::AlignTop | Qt::AlignLeft);
    notify_preview->setTextInteractionFlags(Qt::TextSelectableByMouse);
    notify_preview->setFrameShape(QFrame::StyledPanel);
    notify_preview->setMargin(8);
    layout->addWidget(notify_preview);
    return box;
}

void SettingsPanel::read_notification_texts() {
    settings_.notify_title = notify_title->text().toStdString();
    settings_.notify_message = notify_message->toPlainText().toStdString();
    settings_.notify_video_line = notify_video_line->toPlainText().toStdString();
    for (const auto& [stored, edit] : notifications_->service_edits_) {
        *stored = edit->text().trimmed().toStdString();
    }
    const bool encrypted = secret_storage->currentData().toBool();
    // Persist the effective storage mode (a Windows settings.json copied to macOS/Linux
    // cannot encrypt, so any newly typed key must be marked plain text).
    settings_.notify_secrets_encrypted = encrypted;
    // Re-encode a secret only when its value or encryption mode changed; preserve an
    // undecryptable secret from another user/PC until the user types a replacement.
    for (const auto& [stored, edit] : notifications_->secret_edits_) {
        const std::string typed = edit->text().trimmed().toStdString();
        const auto now = secret_of(*stored);
        if (!now && typed.empty()) continue;
        if (!now || *now != typed || (encrypted && !typed.empty()) != secret_is_encrypted(*stored)) {
            *stored = stored_secret(typed, encrypted);
        }
    }
}

void SettingsPanel::show_notification_preview() {
    const NotifiedRun run = sample_notified_run(app::tr("Finished"));
    const std::string line = notify_video_line->toPlainText().toStdString();
    const QString title = qt_text(render_notification(notify_title->text().toStdString(), run, line));
    const QString message = qt_text(render_notification(notify_message->toPlainText().toStdString(), run, line));
    QString html;
    if (!title.trimmed().isEmpty()) {
        html += "<b>" + title.toHtmlEscaped() + "</b>";
    }
    if (!message.trimmed().isEmpty()) {
        html += (html.isEmpty() ? "" : "<br>") + message.toHtmlEscaped().replace('\n', "<br>");
    }
    notify_preview->setText(html.isEmpty() ? app::tr("Finished").toHtmlEscaped() : html);
}

void SettingsPanel::show_secret_note() {
    const bool encrypted = secret_storage->currentData().toBool();
    secret_note->setText(
        encrypted ? app::tr("Encrypted: only this Windows user, on this PC, can read them back. On another PC, or "
                            "after Windows is reinstalled, enter them again.")
                  : app::tr("Plain text: anyone who can read settings.json (a backup, a synced or shared folder, "
                            "a copy of your profile, another program) can read these keys and send messages as "
                            "you. Choose \"Encrypted for this Windows user\" unless you need to copy them between "
                            "PCs."));
    // Show warning glyph and attention color for plain-text storage; scope stylesheet
    // by object name so it does not leak into tooltips.
    if (secret_glyph != nullptr) {
        secret_glyph->setVisible(!encrypted);
    }
    theme::style(secret_note, encrypted ? "#secretNote { color: {muted}; }" : "#secretNote { color: {stale}; }");
}

void SettingsPanel::insert_notification_field(const QString& field) {
    if (auto* editor = qobject_cast<QPlainTextEdit*>(notifications_->last_template_)) {
        editor->insertPlainText(field);
        editor->setFocus();
    } else if (auto* edit = qobject_cast<QLineEdit*>(notifications_->last_template_)) {
        edit->insert(field);
        edit->setFocus();
        show_notification_preview();
        notifications_->template_typing_->start();
    }
}

void SettingsPanel::send_notification_test(const QString& service) {
    notifications_->template_typing_->stop();
    on_edited();  // Flush any typed edits before sending the test notification
    const NotificationPlan plan = plan_notification(
        settings_, sample_notified_run(app::tr("Test notification")),
        QDateTime::currentDateTimeUtc().toString(Qt::ISODate).toStdString(), service.toStdString());
    const QString from = note_from::notification(service);
    if (plan.requests.empty()) {
        say(notification_problems(plan).join(' '), ExportIndicator::Note::failed, from);
        return;
    }
    say(app::tr("Sending a test to {service}...", {{"service", service}}), ExportIndicator::Note::info, from);
    notifications_->test_notifier_->send(plan.requests);
}

// Builds HTML hint text, substituting `{link}` with an anchor tag when `url` is provided.
QString service_hint(const QString& words, const char* url = nullptr, const QString& shown = QString()) {
    QString html = words.toHtmlEscaped();
    if (url != nullptr) {
        html.replace("{link}", QStringLiteral("<a href=\"%1\">%2</a>")
                                   .arg(QString::fromLatin1(url), shown.toHtmlEscaped()));
    }
    return html;
}

// Populates the service selector list/stack in notification_services() order and keeps checkboxes synced.
void wire_service_list(QWidget* owner, QListWidget* list, QStackedWidget* pages,
                       const std::map<std::string_view, std::pair<QWidget*, QCheckBox*>>& controls) {
    std::vector<QCheckBox*> boxes;  // Indexed in lockstep with list rows
    for (const std::string_view name : notification_services()) {
        const auto& [page, enabled] = controls.at(name);
        pages->addWidget(page);
        boxes.push_back(enabled);
        auto* item = new QListWidgetItem(qt_text(name), list);
        item->setData(Qt::UserRole, item->text());
        item->setFlags(item->flags() | Qt::ItemIsUserCheckable);
        item->setCheckState(enabled->isChecked() ? Qt::Checked : Qt::Unchecked);
        // Each item belongs to the fixed service list for its entire lifetime.
        QObject::connect(enabled, &QCheckBox::toggled, list, [list, item](bool checked) {
            const QSignalBlocker blocker(list);
            item->setCheckState(checked ? Qt::Checked : Qt::Unchecked);
        });
    }
    QObject::connect(list, &QListWidget::itemChanged, owner, [list, boxes = std::move(boxes)](QListWidgetItem* item) {
        boxes[static_cast<std::size_t>(list->row(item))]->setChecked(item->checkState() == Qt::Checked);
    });
    QObject::connect(list, &QListWidget::currentRowChanged, pages, &QStackedWidget::setCurrentIndex);
    list->setCurrentRow(0);
    // Size the list to show all services without scrollbars.
    list->setVerticalScrollBarPolicy(Qt::ScrollBarAlwaysOff);
    list->setHorizontalScrollBarPolicy(Qt::ScrollBarAlwaysOff);
    list->setFixedWidth(list->sizeHintForColumn(0) + 2 * list->frameWidth() +
                        list->style()->pixelMetric(QStyle::PM_IndicatorWidth) + 24);
    list->setMinimumHeight(list->sizeHintForRow(0) * list->count() + 2 * list->frameWidth() + 4);
}

}  // namespace vml::app
