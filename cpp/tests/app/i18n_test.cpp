// The window's text in each language, held to reference/i18n.json: made by
// the Python app's vmaf_app/i18n.py from the same catalogs, and kept since
// as fixed data, changed by hand with a text (the Python app is gone).
#include "i18n.h"

#include <QCoreApplication>
#include <QDialogButtonBox>
#include <QFile>
#include <QLibraryInfo>
#include <QPushButton>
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

// What differs from the Python app's text, at most the first few, so that a
// broken rule says what it broke without a thousand lines.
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

// Content alignment, step 3: each new sentence, its times filled in, is found among the templates and said in
// every language, the times kept.
TEST(I18n, TheAlignmentsSentencesOfPartsAndReleasesAreTranslated) {
    const InEnglishAfter english;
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
    for (const Language& language : languages()) {
        if (language.code == "en" || language.code == long_text_language) {
            continue;
        }
        ASSERT_EQ(set_language(language.code), language.code);
        for (const std::string& line : lines) {
            const std::string said = tr_message(QString::fromStdString(line)).toStdString();
            EXPECT_NE(said, line) << language.code.toStdString() << ": not translated: " << line;
            for (const char* time : {"0:00:18.0", "1:35:19.0", "0:01:51.0", "1:45:00.0", "11.0", "0:11:59.000",
                                     "0:08:00.042", "11509"}) {
                if (line.find(time) != std::string::npos) {
                    EXPECT_NE(said.find(time), std::string::npos) << language.code.toStdString() << ": " << said;
                }
            }
        }
    }
}

TEST(I18n, WindowsLanguagesMapToTheTranslations) {
    const Json reference = test::load_reference("i18n.json");
    Differences differences;
    for (const auto& item : reference["windows"].items()) {
        differences.check(item.value().get<std::string>(), language_for(QString::fromStdString(item.key())),
                          "\"" + item.key() + "\"");
    }
}

TEST(I18n, EachLanguagesPluralRules) {
    const Json reference = test::load_reference("i18n.json");
    for (const auto& item : reference["plural"].items()) {
        std::string forms;
        for (const Json& count : reference["counts"]) {
            forms += std::to_string(plural_index(QString::fromStdString(item.key()), count.get<long long>()));
        }
        EXPECT_EQ(forms, item.value().get<std::string>()) << item.key();
    }
}

TEST(I18n, PlaceholdersAreFilledInAsPythonsStrFormatFillsThem) {
    const Json reference = test::load_reference("i18n.json");
    Differences differences;
    for (const Json& item : reference["formats"]) {
        const std::string text = item["text"].get<std::string>();
        differences.check(item["formatted"].get<std::string>(),
                          python_format(QString::fromStdString(text), Values(item["values"]).list()),
                          text + " with " + item["values"].dump());
    }
}

// Every text with placeholders, every counted text, and the engine's
// messages, in each kind of catalog: plural forms of two, three and six,
// right to left, ideographic full stops, no spaces.
TEST(I18n, TheWindowsTextIsThePythonAppsInEachLanguage) {
    const Json reference = test::load_reference("i18n.json");
    const InEnglishAfter english;
    Differences differences;
    ASSERT_FALSE(reference["languages"].empty());
    for (const auto& item : reference["languages"].items()) {
        const std::string& code = item.key();
        const Json& expected = item.value();
        ASSERT_EQ(set_language(QString::fromStdString(code)).toStdString(), code);
        const Json& fielded = reference["fielded"];
        for (std::size_t i = 0; i < fielded.size(); ++i) {
            const std::string text = fielded[i]["text"].get<std::string>();
            differences.check(expected["fielded"][i].get<std::string>(),
                              tr(QString::fromStdString(text), Values(fielded[i]["values"]).list()),
                              code + ": " + text);
        }
        const Json& counted = reference["counted"];
        const Json& counts = reference["counted_counts"];
        for (std::size_t i = 0; i < counted.size(); ++i) {
            const std::string singular = counted[i]["singular"].get<std::string>();
            const std::string plural = counted[i]["plural"].get<std::string>();
            const Values values(counted[i]["values"]);
            for (std::size_t j = 0; j < counts.size(); ++j) {
                const long long count = counts[j].get<long long>();
                differences.check(expected["counted"][i][j].get<std::string>(),
                                  ntr(singular.c_str(), plural.c_str(), count, values.list()),
                                  code + ": " + singular + " for " + std::to_string(count));
            }
        }
        const Json& messages = reference["messages"];
        for (std::size_t i = 0; i < messages.size(); ++i) {
            const std::string message = messages[i].get<std::string>();
            differences.check(expected["messages"][i].get<std::string>(), tr_message(QString::fromStdString(message)),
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
