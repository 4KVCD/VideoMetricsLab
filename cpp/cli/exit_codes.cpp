#include "exit_codes.h"

#include <stdexcept>

namespace vml::cli {

namespace {

// Shared description for commands that accept `--settings FILE`.
#define VML_SETTINGS_FILE "the --settings file could not be read"

constexpr ExitCodeFact compare[] = {
    {0, "all videos completed every applicable metric"},
    {1, "a video or metric failed, or an output file could not be written"},
    {2, "invalid CLI arguments, unusable FFmpeg, or unwritable --log-file (nothing compared)"},
    {3, "quality gate failed (a video missed a --require threshold or triggered --fail-on-segments)"},
    {4, "unreadable input: reference, test video, empty glob (other videos still run), --batch, --list, or "
        "--settings file"},
    {124, "canceled by --timeout or stopped by --video-timeout"},
    {130, "canceled by Ctrl+C, Ctrl+Break, console close, or stdin EOF (--cancel-on-stdin-eof)"},
};
constexpr ExitCodeFact devices[] = {
    {0, "reported active devices and metric routing"},
    {1, "JSON output could not be written"},
    {2, "invalid CLI arguments or unusable FFmpeg (detected devices are still printed)"},
    {4, VML_SETTINGS_FILE},
    {130, "canceled by Ctrl+C"},
};
constexpr ExitCodeFact bitrate[] = {
    {0, "all videos analyzed"},
    {1, "output file could not be written"},
    {2, "invalid CLI arguments, unusable ffprobe, --difference without two videos, or raw stream without --fps"},
    {4, "unreadable video (empty glob, raw YUV with no packets, or FFmpeg read error; others still run), or "
        VML_SETTINGS_FILE},
    {130, "canceled by Ctrl+C"},
};
constexpr ExitCodeFact bdrate[] = {
    {0, "both files read (metrics present in only one file show n/a)"},
    {1, "results could not be written"},
    {2, "invalid CLI arguments or missing --group-by column in anchor file"},
    {4, "unreadable file, no metric scores found, or no shared sequences"},
};
constexpr ExitCodeFact saved[] = {
    {0, "completed successfully"},
    {1, "output write error; show: unreadable cache or unusable FFmpeg for --stills; delete: deletion failed; "
        "rebuild: index build failed; relocate: no paths rewritten (or none would be in --dry-run) or rewrite failed"},
    {2, "invalid CLI arguments, ambiguous/too-short delete ID (nothing deleted), invalid show item, or bad --segments"},
    {4, "no matching saved comparison (other items still run); relocate: no paths under FROM; or " VML_SETTINGS_FILE},
};
constexpr ExitCodeFact report[] = {
    {0, "all run files reported"},
    {1, "output write error or unusable FFmpeg for --stills"},
    {2, "invalid CLI arguments or bad --segments"},
    {4, "empty glob, unreadable run file, or " VML_SETTINGS_FILE},
};
constexpr ExitCodeFact target[] = {
    {0, "all sequences answered (interpolated or extrapolated)"},
    {1, "one or more sequences had no answer, or results could not be written"},
    {2, "invalid CLI arguments or missing --by column"},
    {4, "unreadable file, no scores for the metric, or no encodes for --sequence"},
};
constexpr ExitCodeFact diff[] = {
    {0, "runs compared"},
    {1, "results could not be written"},
    {2, "invalid CLI arguments or bad --segments"},
    {4, "unreadable run, or " VML_SETTINGS_FILE},
};
constexpr ExitCodeFact align[] = {
    {0, "videos align (from frame 0 or at an offset)"},
    {1, "drift, uncertain, no match, non-alignable pair (e.g., unknown frame rate), check failed, or JSON write error"},
    {2, "invalid CLI arguments or unusable FFmpeg"},
    {4, "unreadable video, or " VML_SETTINGS_FILE},
    {130, "canceled by Ctrl+C"},
};
constexpr ExitCodeFact stills[] = {
    {0, "all frame pairs saved"},
    {1, "save failed (earlier pairs kept), output folder creation failed, or videos are not comparable / do not align"},
    {2, "invalid timestamp, out-of-range time, unreadable --at-file, leads leaving zero frames, or unusable FFmpeg "
        "(no pairs saved)"},
    {4, "unreadable video, or " VML_SETTINGS_FILE},
    {130, "canceled by Ctrl+C"},
};
constexpr ExitCodeFact inspect[] = {
    {0, "all videos inspected"},
    {1, "output could not be written"},
    {2, "invalid CLI arguments or unusable FFmpeg"},
    {4, "unreadable video (others still run), or " VML_SETTINGS_FILE},
    {130, "canceled by Ctrl+C"},
};
constexpr ExitCodeFact describe[] = {
    {0, "specification printed or written"},
    {1, "JSON output could not be written"},
    {2, "invalid CLI arguments"},
};
constexpr ExitCodeFact guide[] = {
    {0, "text printed"},
    {1, "output could not be written"},
    {2, "invalid CLI arguments"},
};
constexpr ExitCodeFact settings[] = {
    {0, "completed successfully"},
    {1, "output write error; import: settings could not be saved"},
    {2, "invalid CLI arguments (incompatible option, extra FILE, import with --no-settings) or profile conflict "
        "without --on-conflict (nothing imported)"},
    {4, "unreadable import FILE, unknown profile NAME, or " VML_SETTINGS_FILE},
};

#undef VML_SETTINGS_FILE

// Precedence when multiple conditions apply: ranked for aggregated checks, or
// first-encountered order for commands that stop on the first error.
constexpr CommandExitCodes all[] = {
    {"compare", compare, "130, then 124, 4, 1, 3"},
    {"devices", devices, "1, then 2"},
    {"bitrate", bitrate, "2 (raw stream without --fps, detected after reading), then 4, then 1"},
    {"bdrate", bdrate, "4, then 2, then 1"},
    {"saved", saved, "2, then 4, then 1 (4 if no item could be read)"},
    {"report", report, "2, then 4, then 1 (4 if no run file could be read)"},
    {"target", target,
     "first error encountered: unreadable file or missing metric (4), missing --by column (2), missing --sequence "
     "(4), then 1"},
    {"diff", diff, "4, then 2, then 1"},
    {"align", align, "first error encountered: FFmpeg (2), unreadable video (4), then 1"},
    {"stills", stills,
     "first error encountered: timestamps (2), output folder (1), FFmpeg (2), unreadable video (4), out-of-range "
     "time or leads (2), save error (1)"},
    {"inspect", inspect, "4, then 1"},
    {"describe", describe, ""},
    {"settings", settings, "4, then 1"},
    {"metrics", guide, ""},
    {"completion", guide, ""},
};

// Word-wraps `text` after `start` to at most `width` columns, indenting continuation lines with `indent`.
std::string wrapped(std::string start, std::string_view text, std::size_t width, std::string_view indent) {
    std::string out = std::move(start);
    std::size_t line = out.size();
    bool fresh = out.empty() || out.back() == ' ';  // True when the next word does not need a leading space.
    while (!text.empty()) {
        const std::size_t space = text.find(' ');
        const std::string_view word = text.substr(0, space);
        text = space == std::string_view::npos ? std::string_view() : text.substr(space + 1);
        if (!fresh && line + 1 + word.size() > width) {
            out += "\n" + std::string(indent);
            line = indent.size();
            fresh = true;
        }
        if (!fresh) {
            out += ' ';
            ++line;
        }
        out += word;
        line += word.size();
        fresh = false;
    }
    return out;
}

}  // namespace

std::span<const CommandExitCodes> exit_codes() { return all; }

const CommandExitCodes& exit_codes_of(std::string_view command) {
    for (const CommandExitCodes& codes : all) {
        if (codes.command == command) {
            return codes;
        }
    }
    throw std::invalid_argument("no command " + std::string(command));
}

std::string exit_codes_help(std::string_view command) {
    const CommandExitCodes& codes = exit_codes_of(command);
    // Format one entry per exit code ("  4    description..."), wrapping continuation lines beneath the description column.
    std::string text = "exit codes:\n";
    for (const ExitCodeFact& fact : codes.codes) {
        std::string number = "  " + std::to_string(fact.code);
        number.resize(7, ' ');
        text += wrapped(number, fact.when, 79, "       ") + "\n";
    }
    const std::string first =
        codes.first.empty() ? std::string() : "Where more than one applies: " + std::string(codes.first) + ".";
    text += wrapped("An error it does not expect is 1 (\"Error: ...\").", first, 79, "") + "\n";
    return text;
}

}  // namespace vml::cli
