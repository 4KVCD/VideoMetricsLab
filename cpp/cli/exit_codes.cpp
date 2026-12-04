#include "exit_codes.h"

#include <stdexcept>

namespace vml::cli {

namespace {

// Said once for every command that reads the settings (--settings FILE).
#define VML_SETTINGS_FILE "the --settings file could not be read"

constexpr ExitCodeFact compare[] = {
    {0, "every video got every metric asked for that applies to it"},
    {1, "a video failed or lost a metric, or a file asked for could not be written"},
    {2, "a wrong command: options that do not fit, FFmpeg that cannot be used, a --log-file that cannot be "
        "opened, or what this version cannot compare yet; nothing is compared"},
    {3, "a quality gate failed: every score asked for is there, but a test video misses a --require bar or has "
        "a weak segment with --fail-on-segments"},
    {4, "an input could not be read: the reference, a test video or a pattern that finds no file (the other "
        "videos are still compared), or the --batch list, the --list file or the --settings file (nothing is "
        "compared)"},
    {124, "--timeout cancelled the run, or --video-timeout stopped a video"},
    {130, "cancelled with Ctrl+C (or Ctrl+Break, the console window closed, or the end of the standard input with "
          "--cancel-on-stdin-eof)"},
};
constexpr ExitCodeFact devices[] = {
    {0, "every metric's place said"},
    {1, "the JSON could not be written"},
    {2, "a wrong command, or FFmpeg cannot be used (what it found is still said)"},
    {4, VML_SETTINGS_FILE},
    {130, "cancelled with Ctrl+C"},
};
constexpr ExitCodeFact bitrate[] = {
    {0, "every video read"},
    {1, "a file could not be written"},
    {2, "a wrong command: ffprobe that cannot be used, --difference without two videos, or a raw stream that "
        "stores no frame rate without --fps"},
    {4, "a video could not be read (a pattern that finds no file, a raw YUV file, which has no packets, or a file "
        "FFmpeg cannot read; the others are still given), or " VML_SETTINGS_FILE},
    {130, "cancelled with Ctrl+C"},
};
constexpr ExitCodeFact bdrate[] = {
    {0, "both files read (a metric only one of them has is n/a)"},
    {1, "the results could not be written"},
    {2, "a wrong command, or a --group-by column the anchor file does not have"},
    {4, "a file could not be read, neither file has a metric's scores, or the files share no sequence"},
};
constexpr ExitCodeFact saved[] = {
    {0, "done"},
    {1, "a file could not be written; show: a comparison's saved scores could not be read, or --stills with "
        "FFmpeg that cannot be used; delete: one could not be deleted; rebuild: the index could not be made; "
        "relocate: none was rewritten (with --dry-run, none would be), or one could not be"},
    {2, "a wrong command: an ID to delete that is too short or begins more than one comparison's (nothing is "
        "deleted), an item to show that is neither an ID nor a path, or --segments that cannot be used"},
    {4, "an item names no saved comparison (the other items are still shown or deleted); relocate: no comparison "
        "has a file under FROM; or " VML_SETTINGS_FILE},
};
constexpr ExitCodeFact report[] = {
    {0, "every run file reported"},
    {1, "a file could not be written, or --stills with FFmpeg that cannot be used"},
    {2, "a wrong command, or --segments that cannot be used"},
    {4, "a pattern finds no file, a run file could not be read, or " VML_SETTINGS_FILE},
};
constexpr ExitCodeFact target[] = {
    {0, "every sequence has an answer, extrapolated or not"},
    {1, "a sequence has no answer, or the results could not be written"},
    {2, "a wrong command, or a --by column no file has"},
    {4, "a file could not be read, no file has scores of the metric, or no encode is of --sequence"},
};
constexpr ExitCodeFact diff[] = {
    {0, "the runs compared"},
    {1, "the results could not be written"},
    {2, "a wrong command, or --segments that cannot be used"},
    {4, "a run could not be read, or " VML_SETTINGS_FILE},
};
constexpr ExitCodeFact align[] = {
    {0, "they line up, from the start or at an offset"},
    {1, "anything else (drift, not sure, no match), a pair that cannot be lined up (not a pair, a raw stream), "
        "the check failed, or the JSON could not be written"},
    {2, "a wrong command, or FFmpeg cannot be used"},
    {4, "a video could not be read, or " VML_SETTINGS_FILE},
    {130, "cancelled with Ctrl+C"},
};
constexpr ExitCodeFact stills[] = {
    {0, "every pair saved"},
    {1, "a pair could not be saved (those before it stay), the folder could not be made, or the videos are not a "
        "pair or do not line up"},
    {2, "a wrong command: a time that is not one, past the frames compared or before the test video's first "
        "frame, an --at-file that cannot be read, leads that leave no frames, or FFmpeg that cannot be used; no "
        "pair is saved"},
    {4, "a video could not be read, or " VML_SETTINGS_FILE},
    {130, "cancelled with Ctrl+C"},
};
constexpr ExitCodeFact inspect[] = {
    {0, "every video read"},
    {1, "the facts could not be written"},
    {2, "a wrong command, or FFmpeg cannot be used"},
    {4, "a video could not be read (the others are still given), or " VML_SETTINGS_FILE},
    {130, "cancelled with Ctrl+C"},
};
constexpr ExitCodeFact describe[] = {
    {0, "described"},
    {1, "the JSON could not be written"},
    {2, "a wrong command"},
};
constexpr ExitCodeFact settings[] = {
    {0, "done"},
    {1, "a file could not be written; import: the settings could not be saved"},
    {2, "a wrong command (an option its action does not take, more than one FILE but for profiles, import with "
        "--no-settings); import: a profile whose name is taken here with other rules, without --on-conflict "
        "(nothing is imported)"},
    {4, "FILE cannot be imported, NAME is no profile, or " VML_SETTINGS_FILE},
};

#undef VML_SETTINGS_FILE

// Each command's order where more than one applies, as its code decides it: a ranking where it collects them,
// the order it finds them in where it stops at the first.
constexpr CommandExitCodes all[] = {
    {"compare", compare, "130, then 124, 4, 1, 3"},
    {"devices", devices, "1, then 2"},
    {"bitrate", bitrate, "2 (a raw stream without --fps, found once the videos are read), then 4, then 1"},
    {"bdrate", bdrate, "4, then 2, then 1"},
    {"saved", saved, "2, then 4, then 1; with no item read, 4"},
    {"report", report, "2, then 4, then 1; with no run file read, 4"},
    {"target", target,
     "the first it finds, in this order: a file not read or no scores of the metric (4), a --by column (2), "
     "--sequence (4), then 1"},
    {"diff", diff, "4, then 2, then 1"},
    {"align", align, "the first it finds, in this order: FFmpeg (2), a video not read (4), then 1"},
    {"stills", stills,
     "the first it finds, in this order: the times (2), the folder (1), FFmpeg (2), a video not read (4), a time "
     "past the frames or leads that leave none (2), a pair not saved (1)"},
    {"inspect", inspect, "4, then 1"},
    {"describe", describe, ""},
    {"settings", settings, "4, then 1"},
};

// `start` followed by `text`, broken into lines of at most `width` characters at spaces, each line after the
// first starting with `indent`.
std::string wrapped(std::string start, std::string_view text, std::size_t width, std::string_view indent) {
    std::string out = std::move(start);
    std::size_t line = out.size();
    bool fresh = out.empty() || out.back() == ' ';  // the next word needs no space before it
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
    // A code a line: "  4    an input could not be read: ...", its text's further lines under its first.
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
