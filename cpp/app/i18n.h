// UI localization backed by JSON catalogs (resources/translations/<code>.json).
//
// Defaults to the OS display language if supported, otherwise English; can be
// overridden in Settings > Window > Language. Only UI text is translated; logs,
// saved results, exported files, and core engine strings remain in English.
//
// API:
// - tr(): translates an English key and formats Python-style {name:spec} fields.
// - ntr(): selects the CLDR plural form for `count` and formats {count} + fields.
// - N_(): marks static English strings for catalog extraction without translating.
// - tr_message(): translates known core-engine message templates (message_templates()).
#pragma once

#include <QString>
#include <QTranslator>

#include <initializer_list>
#include <string>
#include <variant>
#include <vector>

namespace vml::app {

// Typed placeholder value formatted with Python str.format syntax.
class FormatValue {
public:
    FormatValue(const QString& text) : value_(text) {}
    FormatValue(const char* text) : value_(QString::fromUtf8(text)) {}
    FormatValue(const std::string& text) : value_(QString::fromStdString(text)) {}
    FormatValue(int number) : value_(static_cast<long long>(number)) {}
    FormatValue(long number) : value_(static_cast<long long>(number)) {}
    FormatValue(long long number) : value_(number) {}
    FormatValue(unsigned number) : value_(static_cast<long long>(number)) {}
    FormatValue(unsigned long number) : value_(static_cast<long long>(number)) {}
    FormatValue(unsigned long long number) : value_(static_cast<long long>(number)) {}
    FormatValue(double number) : value_(number) {}

    // Formats using a Python format spec: [[fill]align][width][,][.precision][type].
    QString formatted(const QString& spec) const;

private:
    std::variant<QString, long long, double> value_;
};

// Name/value pair for placeholder substitution.
struct NamedValue {
    const char* name;
    FormatValue value;
};

// Marks `text` for catalog extraction without translating it immediately.
constexpr const char* N_(const char* text) { return text; }

// Translates `text` into the active UI language and substitutes {placeholders}.
QString tr(const char* text, std::initializer_list<NamedValue> values = {});
QString tr(const QString& text, std::initializer_list<NamedValue> values = {});

// Replaces "ffmpeg.exe"/"ffprobe.exe" with "ffmpeg"/"ffprobe" on non-Windows platforms.
QString with_program_names(QString text);

// Translates a counted string using CLDR plural rules for `count` and formats {count} + `values`.
QString ntr(const char* singular, const char* plural, long long count, std::initializer_list<NamedValue> values = {});

// Translates a core-engine message line-by-line when it matches a known template; otherwise leaves it unchanged.
QString tr_message(const QString& text);

// Substitutes {placeholders} using Python str.format rules (unknown fields are left literal).
QString python_format(const QString& text, std::initializer_list<NamedValue> values);

// Vector-backed overloads for runtime-constructed placeholder lists.
QString tr(const QString& text, const std::vector<NamedValue>& values);
QString ntr(const char* singular, const char* plural, long long count, const std::vector<NamedValue>& values);
QString python_format(const QString& text, const std::vector<NamedValue>& values);

// Supported UI language entry (code + native display name).
struct Language {
    QString code;
    QString name;
};
const std::vector<Language>& languages();

// Returns true for right-to-left languages (mirrors window layout).
bool right_to_left(const QString& code);

// Returns the CLDR plural-form index for `count` in `code`.
int plural_index(const QString& code, long long count);

// Maps a BCP-47/OS locale tag (e.g. "de-DE", "zh-Hant-TW") to a supported catalog code, or "en".
QString language_for(const QString& ui_language);

// Returns the best supported catalog code for the OS display language, or "en".
QString windows_language();

// Developer pseudo-locale (dev_tools.h): brackets and stretches English strings
// by ~40% to expose truncation and narrow layouts.
inline const QString long_text_language = QStringLiteral("en-XL");

// Loads the catalog for `code` (falling back to "en" if missing/unreadable) and returns the active code.
QString set_language(const QString& code);

// Returns the currently active UI language code (e.g. "en", "de").
QString language();

// Loads Qt's own qtbase_<code>.qm translator for standard dialogs/buttons.
// Returns the installed translator (owned by QCoreApplication), or nullptr for
// English or languages without a Qt translation (id, th, vi).
QTranslator* install_qt_translations(const QString& code);

// RAII guard that forces tr()/ntr()/tr_message() to return English on the
// current thread (used when formatting text destined for English-only logs).
class InEnglish {
public:
    InEnglish();
    ~InEnglish();
    InEnglish(const InEnglish&) = delete;
    InEnglish& operator=(const InEnglish&) = delete;

private:
    bool before_;
};

// Returns all registered core-engine message templates translated by tr_message().
const std::vector<QString>& message_templates();

}  // namespace vml::app
