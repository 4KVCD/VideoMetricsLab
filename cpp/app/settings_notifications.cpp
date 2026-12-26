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
#include "vml/metrics.h"
#include "vml/notifications.h"

namespace vml::app {

namespace {

QString text_of(const std::string& text) { return QString::fromStdString(text); }

// Plain-text template editor sized to display `lines` lines without scrollbars,
// accounting for document margin, frame border, and contents margins.
QPlainTextEdit* template_editor(const std::string& text, int lines) {
    auto* editor = new QPlainTextEdit(text_of(text));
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

}  // namespace

void SettingsPanel::save_pending_edit() {
    if (template_typing_ != nullptr && template_typing_->isActive()) {
        template_typing_->stop();
        on_edited();
    }
}

QWidget* SettingsPanel::build_notifications_page() {
    test_notifier_ = new Notifier(this);
    connect(test_notifier_, &Notifier::sent, this, [this](const QString& service, const QString& error) {
        // Replace any prior notification note for this service on the status indicator.
        const QString from = note_from::notification(service);
        if (error.isEmpty()) {
            say(app::tr("Notification sent to {service}.", {{"service", service}}), ExportIndicator::Note::done, from);
        } else {
            say(app::tr("Couldn't send the notification to {service}: {error}", {{"service", service}, {"error", error}}),
                ExportIndicator::Note::failed, from);
        }
    });
    template_typing_ = new QTimer(this);
    template_typing_->setSingleShot(true);
    template_typing_->setInterval(600);
    connect(template_typing_, &QTimer::timeout, this, [this] { on_edited(); });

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
    notify_finished = new QCheckBox(app::tr("Finished"));
    notify_with_failures = new QCheckBox(app::tr("Finished with failures"));
    notify_cancelled = new QCheckBox(app::tr("Canceled"));
    bind(notify_finished, &Settings::notify_finished);
    bind(notify_with_failures, &Settings::notify_with_failures);
    bind(notify_cancelled, &Settings::notify_cancelled);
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

QLineEdit* SettingsPanel::secret_edit(std::string& stored) {
    auto* edit = new QLineEdit;
    edit->setEchoMode(show_keys != nullptr && show_keys->isChecked() ? QLineEdit::Normal : QLineEdit::Password);
    connect(edit, &QLineEdit::editingFinished, this, [this] { on_edited(); });
    show_secret(edit, stored);
    secret_edits_.emplace_back(&stored, edit);
    return edit;
}

QWidget* SettingsPanel::service_page(const QString& service, QCheckBox*& enabled, bool Settings::*on,
                                     const std::vector<std::pair<QString, QWidget*>>& rows, const QString& hint) {
    auto* page = new QWidget;
    auto* form = new QFormLayout(page);
    form->setContentsMargins(0, 0, 0, 0);
    enabled = new QCheckBox(app::tr("Send to {service}", {{"service", service}}));
    bind(enabled, on);
    form->addRow(enabled);
    for (const auto& [label, widget] : rows) {
        if (label.isEmpty()) {
            form->addRow(widget);
        } else {
            form->addRow(label, widget);
        }
    }
    auto* note = new QLabel(hint);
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
    // Keep the service list checkbox synchronized with the page's "Send to ..." checkbox.
    QCheckBox* const box = enabled;
    connect(box, &QCheckBox::toggled, this, [this, service](bool checked) {
        for (int at = 0; at < notify_services->count(); ++at) {
            if (QListWidgetItem* item = notify_services->item(at); item->data(Qt::UserRole).toString() == service) {
                const QSignalBlocker blocker(notify_services);
                item->setCheckState(checked ? Qt::Checked : Qt::Unchecked);
            }
        }
    });
    return page;
}

QGroupBox* SettingsPanel::build_services_box() {
    auto* box = new QGroupBox(app::tr("Services"));
    auto* layout = new QHBoxLayout(box);
    notify_services = new QListWidget;
    notify_services->setObjectName("notificationServices");
    service_pages = new QStackedWidget;

    // Builds HTML hint text, substituting `{link}` with an anchor tag when `url` is provided.
    const auto hint = [](const QString& words, const char* url = nullptr, const QString& shown = QString()) {
        QString html = words.toHtmlEscaped();
        if (url != nullptr) {
            html.replace("{link}", QStringLiteral("<a href=\"%1\">%2</a>")
                                       .arg(QString::fromLatin1(url), shown.toHtmlEscaped()));
        }
        return html;
    };

    // Pushover
    pushover_user = secret_edit(settings_.pushover_user);
    pushover_token = secret_edit(settings_.pushover_token);
    pushover_priority = new QComboBox;
    pushover_priority->addItem(app::tr("Lowest"), -2);
    pushover_priority->addItem(app::tr("Low"), -1);
    pushover_priority->addItem(app::tr("Normal"), 0);
    pushover_priority->addItem(app::tr("High"), 1);
    bind(pushover_priority, &Settings::pushover_priority);
    QWidget* pushover = service_page(
        "Pushover", pushover_enabled, &Settings::pushover_enabled,
        {{app::tr("User key:"), pushover_user},
         {app::tr("Application token:"), pushover_token},
         {app::tr("Priority:"), pushover_priority}},
        hint(app::tr("Your user key is on {link}'s front page once signed in; make an application there for its token."), "https://pushover.net", "pushover.net"));

    // Discord
    discord_webhook = secret_edit(settings_.discord_webhook);
    discord_mention = new QLineEdit(text_of(settings_.discord_mention));
    discord_mention->setPlaceholderText(app::tr("No one"));
    discord_mention->setToolTip(app::tr("Who to ping in the notification: <@&role_ID> for a role, <@user_ID> for a "
                                        "user (enable Discord Developer Mode and right-click > Copy ID), @here, or "
                                        "@everyone. Leave blank for no ping."));
    connect(discord_mention, &QLineEdit::editingFinished, this, [this] { on_edited(); });
    discord_mention_when = new QComboBox;
    discord_mention_when->addItem(app::tr("When a run has failures or is canceled"), "problems");
    discord_mention_when->addItem(app::tr("Every run"), "always");
    bind(discord_mention_when, &Settings::discord_mention_when);
    discord_silent = new QCheckBox(app::tr("Send without a push or a sound when no one is mentioned"));
    bind(discord_silent, &Settings::discord_silent);
    QWidget* discord = service_page(
        "Discord", discord_enabled, &Settings::discord_enabled,
        {{app::tr("Webhook URL:"), discord_webhook},
         {app::tr("Mention:"), discord_mention},
         {app::tr("Mention them:"), discord_mention_when},
         {QString(), discord_silent}},
        hint(app::tr("Create a webhook in channel settings under Integrations > Webhooks and paste its URL. "
                "Each test video is formatted as its own embed field.")));

    // Gotify
    gotify_url = new QLineEdit(text_of(settings_.gotify_url));
    gotify_url->setPlaceholderText("https://gotify.example.org");
    connect(gotify_url, &QLineEdit::editingFinished, this, [this] { on_edited(); });
    gotify_token = secret_edit(settings_.gotify_token);
    gotify_priority = new QSpinBox;
    gotify_priority->setRange(0, 10);
    bind(gotify_priority, &Settings::gotify_priority);
    QWidget* gotify = service_page(
        "Gotify", gotify_enabled, &Settings::gotify_enabled,
        {{app::tr("Server:"), gotify_url},
         {app::tr("Application token:"), gotify_token},
         {app::tr("Priority:"), gotify_priority}},
        hint(app::tr("Enter your Gotify server URL and an application token from its Apps tab. "
                "Plain http:// sends tokens unencrypted—use it only on a trusted local network.")));

    // ntfy
    ntfy_url = new QLineEdit(text_of(settings_.ntfy_url));
    ntfy_url->setPlaceholderText("https://ntfy.sh");
    connect(ntfy_url, &QLineEdit::editingFinished, this, [this] { on_edited(); });
    ntfy_topic = secret_edit(settings_.ntfy_topic);
    ntfy_topic->setToolTip(app::tr("Anyone who knows a topic name on a public server can read its messages, so "
                                   "choose a hard-to-guess name (up to 64 letters, digits, - or _)."));
    ntfy_token = secret_edit(settings_.ntfy_token);
    if (secret_of(settings_.ntfy_token)) {  // Preserve unreadable-secret placeholder if decryption failed
        ntfy_token->setPlaceholderText(app::tr("Only for a topic that needs one"));
    }
    ntfy_priority = new QComboBox;
    ntfy_priority->addItem(app::tr("Lowest"), 1);
    ntfy_priority->addItem(app::tr("Low"), 2);
    ntfy_priority->addItem(app::tr("Normal"), 3);
    ntfy_priority->addItem(app::tr("High"), 4);
    ntfy_priority->addItem(app::tr("Highest"), 5);
    bind(ntfy_priority, &Settings::ntfy_priority);
    QWidget* ntfy = service_page(
        "ntfy", ntfy_enabled, &Settings::ntfy_enabled,
        {{app::tr("Server:"), ntfy_url},
         {app::tr("Topic:"), ntfy_topic},
         {app::tr("Access token:"), ntfy_token},
         {app::tr("Priority:"), ntfy_priority}},
        hint(app::tr("Subscribe to the topic in the ntfy app ({link}). A topic on your own server can need an access "
                "token."), "https://ntfy.sh", "ntfy.sh"));

    // Pushbullet
    pushbullet_token = secret_edit(settings_.pushbullet_token);
    pushbullet_device = new QLineEdit(text_of(settings_.pushbullet_device));
    pushbullet_device->setPlaceholderText(app::tr("Every device"));
    connect(pushbullet_device, &QLineEdit::editingFinished, this, [this] { on_edited(); });
    QWidget* pushbullet = service_page(
        "Pushbullet", pushbullet_enabled, &Settings::pushbullet_enabled,
        {{app::tr("Access token:"), pushbullet_token}, {app::tr("Device iden:"), pushbullet_device}},
        hint(app::tr("Make an access token in {link}, Settings > Account."), "https://www.pushbullet.com/#settings/account", "pushbullet.com"));

    // Slack
    slack_webhook = secret_edit(settings_.slack_webhook);
    QWidget* slack = service_page(
        "Slack", slack_enabled, &Settings::slack_enabled, {{app::tr("Webhook URL:"), slack_webhook}},
        hint(app::tr("Add Incoming Webhooks to a Slack app, pick the channel, and copy the webhook's URL "
                "(https://hooks.slack.com/...).")));

    // Telegram
    telegram_token = secret_edit(settings_.telegram_token);
    telegram_chat = new QLineEdit(text_of(settings_.telegram_chat));
    telegram_chat->setPlaceholderText(app::tr("A chat's ID, or @channelname"));
    connect(telegram_chat, &QLineEdit::editingFinished, this, [this] { on_edited(); });
    telegram_silent = new QCheckBox(app::tr("Send without a sound"));
    bind(telegram_silent, &Settings::telegram_silent);
    QWidget* telegram = service_page(
        "Telegram", telegram_enabled, &Settings::telegram_enabled,
        {{app::tr("Bot token:"), telegram_token}, {app::tr("Chat:"), telegram_chat}, {QString(), telegram_silent}},
        hint(app::tr("Make a bot with {link} for its token, and send it a message: the chat's ID is in "
                "api.telegram.org/bot<token>/getUpdates."), "https://t.me/BotFather", "@BotFather"));

    // Webhook
    webhook_url = secret_edit(settings_.webhook_url);
    webhook_header = secret_edit(settings_.webhook_header);
    if (secret_of(settings_.webhook_header)) {  // Preserve unreadable-secret placeholder if decryption failed
        webhook_header->setPlaceholderText(app::tr("Optional: Authorization: Bearer ..."));
    }
    QWidget* webhook = service_page(
        "Webhook", webhook_enabled, &Settings::webhook_enabled,
        {{app::tr("URL:"), webhook_url}, {app::tr("Header:"), webhook_header}},
        hint(app::tr("Any URL that accepts HTTP POST (such as Home Assistant, n8n, or a custom script) receives the "
                "run summary and per-video stats as JSON. Plain http:// is unencrypted—use it only on a trusted "
                "local network.")));

    // Map each service name to its stacked page widget and enable checkbox.
    const std::map<std::string_view, std::pair<QWidget*, QCheckBox*>> controls{
        {"Pushover", {pushover, pushover_enabled}},       {"Discord", {discord, discord_enabled}},
        {"Gotify", {gotify, gotify_enabled}},             {"ntfy", {ntfy, ntfy_enabled}},
        {"Pushbullet", {pushbullet, pushbullet_enabled}}, {"Slack", {slack, slack_enabled}},
        {"Telegram", {telegram, telegram_enabled}},       {"Webhook", {webhook, webhook_enabled}}};
    std::vector<QCheckBox*> boxes;  // Indexed in lockstep with notify_services rows
    for (const std::string_view name : notification_services()) {
        const auto& [page, enabled] = controls.at(name);
        service_pages->addWidget(page);
        boxes.push_back(enabled);
        auto* item = new QListWidgetItem(text_of(std::string(name)), notify_services);
        item->setData(Qt::UserRole, text_of(std::string(name)));
        item->setFlags(item->flags() | Qt::ItemIsUserCheckable);
        item->setCheckState(service_enabled(settings_, name) ? Qt::Checked : Qt::Unchecked);
    }
    connect(notify_services, &QListWidget::itemChanged, this, [this, boxes](QListWidgetItem* item) {
        boxes[static_cast<std::size_t>(notify_services->row(item))]->setChecked(item->checkState() == Qt::Checked);
    });
    connect(notify_services, &QListWidget::currentRowChanged, service_pages, &QStackedWidget::setCurrentIndex);
    notify_services->setCurrentRow(0);
    // Size the list to show all services without scrollbars.
    notify_services->setVerticalScrollBarPolicy(Qt::ScrollBarAlwaysOff);
    notify_services->setHorizontalScrollBarPolicy(Qt::ScrollBarAlwaysOff);
    notify_services->setFixedWidth(notify_services->sizeHintForColumn(0) + 2 * notify_services->frameWidth() +
                                   notify_services->style()->pixelMetric(QStyle::PM_IndicatorWidth) + 24);
    notify_services->setMinimumHeight(notify_services->sizeHintForRow(0) * notify_services->count() +
                                      2 * notify_services->frameWidth() + 4);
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
    const bool can_encrypt = secrets_can_be_encrypted();
    if (!can_encrypt) {
        // Only Windows supports per-user DPAPI encryption; disable that option elsewhere.
        secret_storage->setItemData(0, 0, Qt::UserRole - 1);  // Disable item 0
    }
    if (can_encrypt) {
        bind(secret_storage, &Settings::notify_secrets_encrypted);
    } else {
        show_value(secret_storage, false);
    }
    connect(secret_storage, &QComboBox::currentIndexChanged, this, [this] { show_secret_note(); });
    show_keys = new QCheckBox(app::tr("Show keys"));
    connect(show_keys, &QCheckBox::toggled, this, [this](bool shown) {
        for (const auto& [stored, edit] : secret_edits_) {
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
            QWidget* const editing = last_template_;  // Preserve active template target across programmatic updates
            notify_title->setText(text_of(preset.title));
            notify_message->setPlainText(text_of(preset.message));
            notify_video_line->setPlainText(text_of(preset.video_line));
            last_template_ = editing;
            template_typing_->stop();
            show_notification_preview();
            on_edited();
        });
    }
    notify_presets->setMenu(presets);
    insert_field = new QPushButton(app::tr("Insert field"));
    insert_field->setToolTip(fields_help());
    auto* fields = new QMenu(insert_field);
    QMenu* run_fields = fields->addMenu(app::tr("The run"));
    for (const char* field : {"{outcome}", "{duration}", "{reference}", "{finished}", "{app}", "{video_count}",
                              "{scored_count}", "{failed_count}", "{videos}"}) {
        run_fields->addAction(field, this, [this, field] { insert_notification_field(field); });
    }
    QMenu* video_fields = fields->addMenu(app::tr("Each test video"));
    for (const char* field : {"{name}", "{status}", "{frames}"}) {
        video_fields->addAction(field, this, [this, field] { insert_notification_field(field); });
    }
    video_fields->addSeparator();
    for (const std::string_view statistic : notification_statistics()) {
        const QString field = statistic == "mean" ? QString("{scores}") : QString("{scores.%1}").arg(statistic);
        video_fields->addAction(field, this, [this, field] { insert_notification_field(field); });
    }
    // Populate per-metric field submenus in display order and rebuild if metrics are reordered.
    const auto add_metric_fields = [this, video_fields] {
        for (const MetricDefinition* metric : shown_metrics()) {
            QMenu* metric_fields = video_fields->addMenu(text_of(std::string(metric->label)));
            for (const std::string_view statistic : notification_statistics()) {
                const QString key = text_of(std::string(metric->key));
                const QString field =
                    statistic == "mean" ? QString("{%1}").arg(key) : QString("{%1.%2}").arg(key).arg(statistic);
                metric_fields->addAction(field, this, [this, field] { insert_notification_field(field); });
            }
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
    notify_title = new QLineEdit(text_of(settings_.notify_title));
    notify_message = template_editor(settings_.notify_message, 5);
    notify_video_line = template_editor(settings_.notify_video_line, 4);
    form->addRow(app::tr("Title:"), notify_title);
    form->addRow(app::tr("Message:"), notify_message);
    form->addRow(app::tr("Each test video:"), notify_video_line);
    layout->addLayout(form);
    connect(notify_title, &QLineEdit::textEdited, this, [this] {
        last_template_ = notify_title;
        show_notification_preview();
        template_typing_->start();
    });
    for (QPlainTextEdit* editor : {notify_message, notify_video_line}) {
        connect(editor, &QPlainTextEdit::textChanged, this, [this, editor] {
            last_template_ = editor;
            show_notification_preview();
            template_typing_->start();
        });
    }
    last_template_ = notify_message;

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

void SettingsPanel::show_secret(QLineEdit* edit, const std::string& stored) {
    const std::optional<std::string> secret = secret_of(stored);
    edit->setText(secret ? text_of(*secret) : QString());
    edit->setPlaceholderText(secret ? QString()
                                    : app::tr("Saved by another Windows user or on another PC: enter it again"));
}

void SettingsPanel::read_notification_texts() {
    settings_.notify_title = notify_title->text().toStdString();
    settings_.notify_message = notify_message->toPlainText().toStdString();
    settings_.notify_video_line = notify_video_line->toPlainText().toStdString();
    settings_.discord_mention = discord_mention->text().trimmed().toStdString();
    settings_.gotify_url = gotify_url->text().trimmed().toStdString();
    settings_.ntfy_url = ntfy_url->text().trimmed().toStdString();
    settings_.pushbullet_device = pushbullet_device->text().trimmed().toStdString();
    settings_.telegram_chat = telegram_chat->text().trimmed().toStdString();
    const bool encrypted = secret_storage->currentData().toBool();
    // Persist the effective storage mode (a Windows settings.json copied to macOS/Linux
    // cannot encrypt, so any newly typed key must be marked plain text).
    settings_.notify_secrets_encrypted = encrypted;
    // Re-encode a secret only when its value or encryption mode changed; preserve an
    // undecryptable secret from another user/PC until the user types a replacement.
    const auto store = [encrypted](std::string& stored, const QLineEdit* edit) {
        const std::string typed = edit->text().trimmed().toStdString();
        const std::optional<std::string> now = secret_of(stored);
        if (!now && typed.empty()) {
            return;
        }
        if (!now || *now != typed || (encrypted && !typed.empty()) != secret_is_encrypted(stored)) {
            stored = stored_secret(typed, encrypted);
        }
    };
    for (const auto& [stored, edit] : secret_edits_) {
        store(*stored, edit);
    }
}

void SettingsPanel::show_notification_preview() {
    const NotifiedRun run = sample_notified_run(app::tr("Finished"));
    const std::string line = notify_video_line->toPlainText().toStdString();
    const QString title = text_of(render_notification(notify_title->text().toStdString(), run, line));
    const QString message = text_of(render_notification(notify_message->toPlainText().toStdString(), run, line));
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
    if (auto* editor = qobject_cast<QPlainTextEdit*>(last_template_)) {
        editor->insertPlainText(field);
        editor->setFocus();
    } else if (auto* edit = qobject_cast<QLineEdit*>(last_template_)) {
        edit->insert(field);
        edit->setFocus();
        show_notification_preview();
        template_typing_->start();
    }
}

void SettingsPanel::send_notification_test(const QString& service) {
    template_typing_->stop();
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
    test_notifier_->send(plan.requests);
}

}  // namespace vml::app
