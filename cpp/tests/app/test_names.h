// Video names as a real library has them, for the tests of lists, tables and
// panels that show names: film-style release names of 100-200 characters,
// accents, Japanese, Cyrillic and Arabic, an apostrophe and an ampersand,
// names that differ only at their ends, an upper-case extension. Short,
// uniform names ("a.mkv", "crf20.mkv") hid bugs that only a real name shows
// (a list sized to its rows, under a scroll bar that a long line brought).
// All invented: none is a real film's title. The same names suit hand-test
// clips, so a check by hand meets what the tests do.
#pragma once

#include <QAbstractItemView>
#include <QString>

#include <array>
#include <string>
#include <string_view>

namespace vml::test_names {

// 122 characters: the typical film-style name, wider than any panel.
inline constexpr std::string_view film =
    "The Glasshouse Meridian (2016) [Open Matte] 2160p UHD BluRay REMUX HEVC DV HDR10 TrueHD Atmos 7.1 - "
    "Encode by Arden v1.mkv";

// Two names that differ only in their last characters (v1, v2): cut at
// their end they look the same.
inline constexpr std::array<std::string_view, 2> twins{
    film,
    "The Glasshouse Meridian (2016) [Open Matte] 2160p UHD BluRay REMUX HEVC DV HDR10 TrueHD Atmos 7.1 - "
    "Encode by Arden v2.mkv"};

// One of each kind, film first: 100-200 characters each.
inline constexpr std::array<std::string_view, 8> varied{
    film,
    "The Glasshouse Meridian Trilogy Part II - The Lantern Keepers of the Northern Reach (2019) [Extended "
    "Director's Cut] [Open Matte] 2160p UHD BluRay REMUX HEVC DV HDR10+ TrueHD Atmos 7.1 - LNG.mkv",
    "Les Étoiles Égarées de Montréal (2021) [Version Française Intégrale] 2160p WEB-DL AV1 Opus 5.1 HDR10+ - "
    "Équipe Crème Brûlée.mkv",
    "硝子の灯台と七つの鍵 (2020) [劇場公開版 4Kリマスター] 2160p UHD BluRay REMUX HEVC DV HDR10 TrueHD Atmos 7.1 - "
    "字幕組 字幕付き.mkv",
    "Тихая гавань Вестмарша (2018) [Режиссёрская версия] 1080p BluRay x264 DTS-HD MA 5.1 - Группа Северный "
    "Ветер.mkv",
    "حديقة القمر الزجاجي (2022) [النسخة الكاملة المرممة] 1080p WEB-DL H.264 AAC 2.0 Dual Audio - "
    "فريق الترجمة العربية.mkv",
    "Marlow & Finch's Last Errand (2017) [Collector's Edition] 1080p BluRay HEVC 10bit DD+ 5.1 - R&D Encodes.mkv",
    "THE.GLASSHOUSE.MERIDIAN.2016.OPEN.MATTE.REMASTERED.1080p.BLURAY.X264.DTS-HD.MA.5.1-CAPSLOCK.DISC1.TITLE00.MKV"};

inline std::string text(std::string_view name) { return std::string(name); }
inline QString qtext(std::string_view name) {
    return QString::fromUtf8(name.data(), static_cast<qsizetype>(name.size()));
}
// The name without its extension, as the window names a run by default.
inline QString stem(std::string_view name) {
    const QString whole = qtext(name);
    return whole.left(whole.lastIndexOf('.'));
}

// Whether `view`'s `row` is shown whole: top to bottom inside the part of
// the view that shows rows, so not under a sideways scroll bar that a long
// name brought (which takes its room from the rows).
inline bool row_shown_whole(const QAbstractItemView& view, int row) {
    const QRect cell = view.visualRect(view.model()->index(row, 0));
    const QRect shown = view.viewport()->rect();
    return cell.isValid() && cell.top() >= shown.top() && cell.bottom() <= shown.bottom();
}

}  // namespace vml::test_names
