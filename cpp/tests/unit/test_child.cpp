// The program the process tests start.
//
//     vml_test_child echo ARG...   each ARG on a line of its own, ended with
//                                  CR LF, in UTF-8; "to standard error" on
//                                  standard error; then exits with code 3
//     vml_test_child sleep [FILE]  holds FILE open if given, says "held" on stderr, then sleeps for a minute
//     vml_test_child hold FIFO     (not Windows) writes a byte into the FIFO,
//                                  keeps it open for a minute, then exits
//     vml_test_child spawn-hold FIFO  (not Windows) starts "hold FIFO" as the
//                                  app starts its programs (a group of its
//                                  own, the reaper told), then sleeps for a
//                                  minute
//     vml_test_child warn N        "warning i of N" on N lines of standard
//                                  error, then "the last line"
//     vml_test_child data N        N bytes on standard output, byte i being
//                                  i modulo 251, in writes of 32 KiB as
//                                  FFmpeg's
//
// PlaybackWorker also starts this program in place of FFmpeg. The command
// selects the decoder, and VML_TEST_PLAYBACK controls its response.
//
// On Windows it reads its arguments as Unicode, as FFmpeg does, and writes
// bytes as they are (no text-mode line endings added).
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>
#include <thread>
#include <vector>

#include <fcntl.h>
#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <io.h>
#include <windows.h>
#else
#include <unistd.h>

#include "vml/platform/process.h"
#endif

namespace {

// A path from UTF-8 text, as the arguments are.
std::filesystem::path path_of(const std::string& utf8) {
    return std::filesystem::path(std::u8string(utf8.begin(), utf8.end()));
}

// Playback settings are ASCII scenario names and byte counts.
std::string variable(const char* name) {
#ifdef _WIN32
    const DWORD size = GetEnvironmentVariableA(name, nullptr, 0);
    if (!size) return {};
    std::string value(size, '\0');
    value.resize(GetEnvironmentVariableA(name, value.data(), size));
    return value;
#else
    const char* value = std::getenv(name);
    return value ? value : "";
#endif
}

int playback(const std::vector<std::string>& arguments, const std::string& scenario) {
    const auto has = [&](const char* arg) {
        return std::find(arguments.begin(), arguments.end(), arg) != arguments.end();
    };
    const bool interop = has("cuda=decode");
    const bool preview = has("vulkan=preview");
    if (scenario == "probe") return interop || preview ? 1 : 0;
    if (interop && (!has("-hwaccel") || !has("vulkan=preview@decode"))) return 1;

    // Transfer is available even on the second play, when interop would also work.
    if (scenario == "software") {
        if (interop || !preview || has("-hwaccel")) return 1;
    } else {
        if (scenario != "interop-error" && scenario != "interop-empty" && scenario != "interop-ok") return 1;
        if (interop && scenario == "interop-error") {
            std::fputs("no interop here\n", stderr);
            return 1;
        }
        if (interop && scenario == "interop-empty") return 0;
        if (!interop && !(preview && has("-hwaccel"))) return 1;
    }

    const auto seek = std::find(arguments.begin(), arguments.end(), "-ss");
    const double seconds = seek != arguments.end() && seek + 1 != arguments.end() ? std::atof((seek + 1)->c_str()) : 0;
    const auto start = std::llround(seconds * 24 + 0.125);  // PlaybackWorker's 24 fps source
    const auto bytes = static_cast<std::size_t>(std::atoll(variable("VML_TEST_FRAME_BYTES").c_str()));
    const int frames = scenario == "software" ? 2 : 1;
    for (int i = 0; i < frames; ++i) {
        const std::vector<char> picture(bytes, static_cast<char>((start + i) % 251));
        if (std::fwrite(picture.data(), 1, bytes, stdout) != bytes) return 1;
    }
    return std::fflush(stdout) == 0 ? 0 : 1;
}

int run(const std::vector<std::string>& arguments) {
    if (std::find(arguments.begin(), arguments.end(), "framecrc") != arguments.end() &&
        variable("VML_TEST_PLAYBACK") == "repeat-pts") {
        for (const int pts : {0, 1, 1, 3, 4}) std::printf("0, 0, %d, 1, 42, 0x01\n", pts);
        return 0;
    }
    if (const auto scenario = variable("VML_TEST_PLAYBACK"); !scenario.empty()) return playback(arguments, scenario);
    if (arguments.size() >= 2 && arguments[1] == "echo") {
        for (std::size_t i = 2; i < arguments.size(); ++i) {
            const std::string line = arguments[i] + "\r\n";
            std::fwrite(line.data(), 1, line.size(), stdout);
        }
        std::fputs("to standard error\n", stderr);
        return 3;
    }
    if (arguments.size() >= 2 && arguments[1] == "sleep") {
        std::ofstream held;
        if (arguments.size() >= 3) {
            held.open(path_of(arguments[2]), std::ios::binary);
            std::fputs(held ? "held\n" : "failed\n", stderr);
            std::fflush(stderr);
            if (!held) return 1;
        }
        std::this_thread::sleep_for(std::chrono::minutes(1));
        return 0;
    }
#ifndef _WIN32
    if (arguments.size() >= 3 && arguments[1] == "hold") {
        const int fifo = open(arguments[2].c_str(), O_WRONLY);
        if (fifo < 0 || write(fifo, "h", 1) != 1) {
            return 1;
        }
        std::this_thread::sleep_for(std::chrono::minutes(1));
        return 0;
    }
    if (arguments.size() >= 3 && arguments[1] == "spawn-hold") {
        const vml::platform::ChildProcess held =
            vml::platform::ChildProcess::start({arguments[0], "hold", arguments[2]});
        std::this_thread::sleep_for(std::chrono::minutes(1));
        return 0;
    }
#endif
    if (arguments.size() >= 3 && arguments[1] == "warn") {
        // A long line ending in CRLF, followed by a blank line.
        std::fputs((std::string(8191, 'x') + "\r\n\n").c_str(), stderr);
        const int count = std::stoi(arguments[2]);
        for (int i = 0; i < count; ++i) {
            const std::string line = "warning " + std::to_string(i) + " of " + arguments[2] + "\n";
            std::fwrite(line.data(), 1, line.size(), stderr);
        }
        std::fputs("the last line", stderr);
        return 0;
    }
    if (arguments.size() >= 3 && arguments[1] == "data") {
        const auto count = static_cast<std::size_t>(std::atoll(arguments[2].c_str()));
        std::vector<char> piece(32 * 1024);
        for (std::size_t written = 0; written < count;) {
            const std::size_t size = (std::min)(piece.size(), count - written);  // (): windows.h's min
            for (std::size_t i = 0; i < size; ++i) {
                piece[i] = static_cast<char>((written + i) % 251);
            }
            std::fwrite(piece.data(), 1, size, stdout);
            std::fflush(stdout);
            written += size;
        }
        return 0;
    }
    const auto value = [&](const char* option) -> std::string {
        const auto at = std::find(arguments.begin(), arguments.end(), option);
        return at != arguments.end() && at + 1 != arguments.end() ? *(at + 1) : "";
    };
    if (!arguments.empty() && arguments.back().ends_with("misstamped.mkv")) {
        // Packets 0,1,2,... are displayed as 0,2,1,... because of B pictures.
        const auto entries = value("-show_entries");
        if (entries == "packet=pts") {
            for (int i = 0; i < 32; ++i) std::printf("%d\n", i);
        } else if (entries == "frame=pts") {
            std::fputs("0\n2\n1\n3\n", stdout);
        } else if (std::find(arguments.begin(), arguments.end(), "-show_streams") != arguments.end()) {
            std::fputs(R"({"streams":[{"codec_type":"video","codec_name":"hevc","has_b_frames":1,)"
                       R"("width":640,"height":360,"r_frame_rate":"24/1"}],"format":{"format_name":"matroska,webm"}})",
                       stdout);
        } else {
            return 1;
        }
        return 0;
    }
    if (value("-i").ends_with("windows.mkv")) {
        // Merged windows including the backup. The source ends after frame 321.
        const auto filter = value("-vf");
        if (filter.find(R"(select='between(n\,2\,5)+between(n\,317\,323)')") == std::string::npos ||
            filter.find("scale=4:4:") == std::string::npos || value("-frames:v") != "11") return 1;
        for (int frame : {2, 3, 4, 5, 317, 318, 319, 320, 321}) {
            for (int i = 0; i < 16; ++i) std::putchar(frame % 256);
        }
        return 0;
    }
    return 1;
}

}  // namespace

#ifdef _WIN32
int wmain(int argc, wchar_t** argv) {
    _setmode(_fileno(stdout), _O_BINARY);
    _setmode(_fileno(stderr), _O_BINARY);
    std::vector<std::string> arguments;
    for (int i = 0; i < argc; ++i) {
        const int length = WideCharToMultiByte(CP_UTF8, 0, argv[i], -1, nullptr, 0, nullptr, nullptr);
        std::string utf8(static_cast<std::size_t>(length), '\0');
        WideCharToMultiByte(CP_UTF8, 0, argv[i], -1, utf8.data(), length, nullptr, nullptr);
        utf8.pop_back();  // the terminating zero
        arguments.push_back(utf8);
    }
    return run(arguments);
}
#else
int main(int argc, char** argv) { return run(std::vector<std::string>(argv, argv + argc)); }
#endif
