// The window's text in each language, held to reference/i18n.json: fixed data, changed by hand with a text.
#include "i18n.h"

#include <QCoreApplication>
#include <QDialogButtonBox>
#include <QFile>
#include <QLibraryInfo>
#include <QPushButton>
#include <QRegularExpression>
#include <gtest/gtest.h>
#include <nlohmann/json.hpp>

#include <string>
#include <vector>

#include "reference.h"

namespace vml::app {
namespace {

using Json = nlohmann::json;

// A text's placeholder values from the reference: text, a whole number or a
// number with a fraction, each by its name.
class Values {
public:
    explicit Values(const Json& values) {
        // Every name first: the values point into them.
        for (const auto& item : values.items()) {
            names_.push_back(item.key());
        }
        std::size_t name = 0;
        for (const auto& item : values.items()) {
            const Json& value = item.value();
            list_.push_back({names_[name++].c_str(),
                             value.is_string()           ? FormatValue(value.get<std::string>())
                             : value.is_number_integer() ? FormatValue(value.get<long long>())
                                                         : FormatValue(value.get<double>())});
        }
    }

    const std::vector<NamedValue>& list() const { return list_; }

private:
    std::vector<std::string> names_;
    std::vector<NamedValue> list_;
};

// What differs from the expected text, at most the first few, so that a broken rule says what it broke without a
// thousand lines.
class Differences {
public:
    void check(const std::string& expected, const QString& actual, const std::string& what) {
        if (actual.toStdString() == expected) {
            return;
        }
        if (++count_ <= 10) {
            shown_ += what + "\n  expected: " + expected + "\n  actual:   " + actual.toStdString() + "\n";
        }
    }

    ~Differences() { EXPECT_EQ(count_, 0) << shown_; }

private:
    int count_ = 0;
    std::string shown_;
};

// English again at the end of a test that chose another language.
struct InEnglishAfter {
    ~InEnglishAfter() { set_language("en"); }
};

// Every text the window translates is in every catalog, with its placeholders, and no catalog keeps a text the window
// no longer has: scripts/i18n_catalog.py's report, which building these tests writes whenever the script, a catalog or
// a source it reads changes (cpp/tests/CMakeLists.txt), empty when all is well.
TEST(I18n, EveryCatalogHasTheWindowsTextsAndNoOthers) {
#ifdef VML_I18N_REPORT
    QFile report(QString::fromUtf8(VML_I18N_REPORT));
    ASSERT_TRUE(report.open(QIODevice::ReadOnly)) << "no report at " << VML_I18N_REPORT << ": build the tests";
    const QByteArray problems = report.readAll();
    EXPECT_TRUE(problems.isEmpty()) << "the catalogs (resources/translations) lack or keep these texts, as "
                                       "scripts/i18n_catalog.py check lists them:\n"
                                    << problems.toStdString();
#else
    GTEST_SKIP() << "Python 3 was not found when the build was configured: the catalogs are not checked";
#endif
}

const Json& i18n_reference() {
    static const Json data = test::load_reference("i18n.json");
    return data;
}

// Localized sentences can reorder their fields. Compare whole values so that
// "111.0" cannot stand in for "11.0", and preserve repeated timecodes.
QStringList numeric_fields(const QString& text) {
    static const QRegularExpression field(R"([0-9]+(?:[.:][0-9]+)*)");
    QStringList values;
    auto matches = field.globalMatch(text);
    while (matches.hasNext()) {
        const auto value = matches.next().captured();
        // These examples use decimal times and frame 11509. Japanese writes "two masters" with a single digit.
        if (value.size() > 1) values.append(value);
    }
    values.sort();
    return values;
}


struct AlignmentSentence {
    QString text;
    QStringList fields;
};

std::vector<AlignmentSentence> alignment_sentences() {
    const std::string masters =
        " Its pictures differ more than an encode's would: another release, it seems, so the scores compare the two "
        "masters.";
    const std::string opening =
        "Its opening, up to 0:00:18.0, doesn't line up with the reference's (another logo, or frames added or "
        "dropped) and is left out; after it, it lines up with the reference. The rest is scored: 0:12:00.000.";
    const std::string ending =
        "Its ending, from 1:35:19.0, doesn't line up with the reference's (another ending, or frames added or "
        "dropped) and is left out; before it, it lines up with the reference. The rest is scored: 1:35:18.000.";
    const std::string both =
        "Its opening, up to 0:01:51.0, and its ending, from 1:45:00.0, don't line up with the reference's and are "
        "left out; between them it lines up with the reference. The rest is scored: 1:43:09.000.";
    const std::vector<std::string> lines{
        opening, ending, both, opening + masters, ending + masters, both + masters,
        "Lines up with the reference from the start, but its pictures differ more than an encode's would: another "
        "release, it seems, so the scores compare the two masters. The common length is scored: 2:22:06.000.",
        "Starts 1.0 s later than the reference and lines up after that, but its pictures differ more than an "
        "encode's would: another release, it seems, so the scores compare the two masters. The common length is "
        "scored: 2:22:06.000.",
        "Starts 11.0 s earlier than the reference and lines up after that, but its pictures differ more than an "
        "encode's would: another release, it seems, so the scores compare the two masters. The common length is "
        "scored: 0:11:59.000.",
        "A part of the reference, from its 0:08:00.042 (frame 11509): that part is scored: 0:00:30.030."};
    std::vector<AlignmentSentence> examples;
    for (const auto& line : lines) {
        const auto text = QString::fromStdString(line);
        examples.push_back({text, numeric_fields(text)});
    }
    return examples;
}

void check_alignment_sentences() {
    static const auto examples = alignment_sentences();
    for (const auto& example : examples) {
        const QString said = tr_message(example.text);
        EXPECT_NE(said, example.text) << example.text.toStdString();
        EXPECT_EQ(numeric_fields(said).join(' ').toStdString(), example.fields.join(' ').toStdString())
            << example.text.toStdString() << " -> " << said.toStdString();
    }
}

// The six historical catalogs also check alignment while loaded for the engine messages below.
TEST(I18n, AlignmentSentencesInTheOtherCatalogs) {
    const InEnglishAfter english;
    EXPECT_EQ(numeric_fields("0:08:00.042 (frame 11509) / 0:00:30.030"),
              (QStringList{"0:00:30.030", "0:08:00.042", "11509"}));
    const auto& historical = i18n_reference().at("languages");
    std::size_t shared = 0;
    for (const Language& language : languages()) {
        if (language.code == "en" || language.code == long_text_language) continue;
        if (historical.contains(language.code.toStdString())) {
            ++shared;
            continue;
        }
        SCOPED_TRACE(language.code.toStdString());
        ASSERT_EQ(set_language(language.code), language.code);
        check_alignment_sentences();
    }
    EXPECT_EQ(shared, historical.size());
}

TEST(I18n, WindowsLanguagesMapToTheTranslations) {
    Differences differences;
    const Json& windows = i18n_reference().at("windows");
    ASSERT_TRUE(windows.is_object());
    ASSERT_EQ(windows.size(), 35U);
    for (const auto& item : windows.items()) {
        differences.check(item.value().get<std::string>(), language_for(QString::fromStdString(item.key())),
                          "\"" + item.key() + "\"");
    }
}

TEST(I18n, EachLanguagesPluralRules) {
    const Json& reference = i18n_reference();
    ASSERT_TRUE(reference.at("plural").is_object());
    ASSERT_EQ(reference.at("plural").size(), 21U);
    const Json& counts = test::rows(reference, "counts", 241);
    for (const auto& item : reference.at("plural").items()) {
        std::string forms;
        for (const Json& count : counts) {
            forms += std::to_string(plural_index(QString::fromStdString(item.key()), count.get<long long>()));
        }
        EXPECT_EQ(forms, item.value().get<std::string>()) << item.key();
    }
}

TEST(I18n, PlaceholdersAreFilledInAsPythonsStrFormatFillsThem) {
    Differences differences;
    const Json& formats = test::rows(i18n_reference(), "formats", 42);
    for (const Json& item : formats) {
        const std::string text = item.at("text").get<std::string>();
        differences.check(item.at("formatted").get<std::string>(),
                          python_format(QString::fromStdString(text), Values(item.at("values")).list()),
                          text + " with " + item.at("values").dump());
    }
}

// The engine's messages, taken apart to find their templates and put together again in the language, and a counted
// text in the catalog's form for the count: in plural forms of two, three and six, right to left, with ideographic full
// stops, and with no spaces. That every text of the window has its translation is the report's above.
TEST(I18n, EngineMessagesCountsAndAlignmentInHistoricalCatalogs) {
    const Json& reference = i18n_reference();
    const InEnglishAfter english;
    Differences differences;
    const Json& counts = test::rows(reference, "counted_counts", 10);
    const Json& messages = test::rows(reference, "messages", 170);
    const auto& languages = reference.at("languages");
    ASSERT_TRUE(languages.is_object());
    ASSERT_EQ(languages.size(), 6U);
    const std::string singular = reference.at("counted").at("singular").get<std::string>();
    const std::string plural = reference.at("counted").at("plural").get<std::string>();
    for (const auto& item : languages.items()) {
        const std::string& code = item.key();
        SCOPED_TRACE(code);
        const Json& expected = item.value();
        ASSERT_EQ(set_language(QString::fromStdString(code)).toStdString(), code);
        check_alignment_sentences();
        ASSERT_EQ(expected.at("counted").size(), counts.size()) << code;
        ASSERT_EQ(expected.at("messages").size(), messages.size()) << code;
        for (std::size_t i = 0; i < counts.size(); ++i) {
            const long long count = counts[i].get<long long>();
            differences.check(expected.at("counted").at(i).get<std::string>(), ntr(singular.c_str(), plural.c_str(), count),
                              code + ": " + singular + " for " + std::to_string(count));
        }
        for (std::size_t i = 0; i < messages.size(); ++i) {
            const std::string message = messages[i].get<std::string>();
            differences.check(expected.at("messages").at(i).get<std::string>(), tr_message(QString::fromStdString(message)),
                              code + ": " + message);
        }
    }
}

// Qt's own buttons, in Qt's translation (qtbase_de.qm), where Qt's folder has
// its translations.
TEST(I18n, QtsOwnButtonsAreInTheChosenLanguage) {
    if (!QFile::exists(QLibraryInfo::path(QLibraryInfo::TranslationsPath) + "/qtbase_de.qm")) {
        GTEST_SKIP() << "this Qt has no translations (qttranslations)";
    }
    QTranslator* german = install_qt_translations("de");
    ASSERT_NE(german, nullptr);
    const QDialogButtonBox buttons(QDialogButtonBox::Cancel);
    const QString cancel = buttons.button(QDialogButtonBox::Cancel)->text();
    QCoreApplication::removeTranslator(german);
    delete german;
    EXPECT_EQ(cancel.toStdString(), "Abbrechen");
}

// The developers' long-text language (dev_tools.h): each text in English,
// two fifths longer and bracketed, its placeholders filled in, with the
// spaces and line breaks at its ends outside the brackets.
TEST(I18n, TheLongTextLanguageStretchesEachText) {
    const InEnglishAfter english;
    ASSERT_EQ(set_language(long_text_language), long_text_language);
    EXPECT_EQ(tr("Close").toStdString(), "[Close \u00B7\u00B7]");
    EXPECT_EQ(tr("Shortcut: {keys}", {{"keys", QStringLiteral("F5")}}).toStdString(),
              "[Shortcut: F5 \u00B7\u00B7\u00B7\u00B7\u00B7\u00B7]");
    EXPECT_EQ(tr("\n\nFFmpeg was looked for at:").toStdString(),
              "\n\n[FFmpeg was looked for at: \u00B7\u00B7\u00B7\u00B7\u00B7\u00B7\u00B7\u00B7\u00B7\u00B7]");
    // The engine's messages too, as tr_message translates them (it said
    // them unstretched, as if untranslated); other text as it came.
    EXPECT_EQ(tr_message("Paused").toStdString(), "[Paused \u00B7\u00B7]");
    EXPECT_EQ(tr_message("4/4 streams").toStdString(), "[4/4 streams \u00B7\u00B7\u00B7\u00B7]");
    EXPECT_EQ(tr_message("VK_ERROR_INCOMPATIBLE_DRIVER").toStdString(), "VK_ERROR_INCOMPATIBLE_DRIVER");
    // A text the catalogs have whole that is no template: tr_message
    // translates it in every language, so it is stretched too (it came
    // through as it was, as if no language had it).
    EXPECT_EQ(tr_message("No video selected.").toStdString(),
              "[No video selected. \u00B7\u00B7\u00B7\u00B7\u00B7\u00B7\u00B7]");
    set_language("en");
    EXPECT_EQ(tr("Close").toStdString(), "Close");
}

}  // namespace
}  // namespace vml::app
