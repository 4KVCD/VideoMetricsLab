#include <algorithm>
#include <vector>
#include <filesystem>
#ifdef _WIN32
#include <io.h>
#include <windows.h>
#include <fcntl.h>
#endif
#include <cstdio>
#include <string_view>

int main(int argc, char** argv) {
    using namespace std::literals;
    const std::string_view path(argv[argc - 1]);
    const auto input = path.substr(path.find_last_of("/\\") + 1);
    if (input == "clock-prefix.mov"sv || input == "clock-gap.mov"sv) {
        std::puts(R"({"streams":[{}]})");
        return 0;
    }
    if (input == "clock-grid.mov"sv) {
        std::puts(R"({"streams":[{"nb_frames":"90"}]})");
        return 0;
    }
#ifdef _WIN32
    const auto is_pipe = [path](std::string_view suffix) {
        constexpr auto prefix = R"(\\.\pipe\vml-vmaf-)"sv;
        if (!path.starts_with(prefix) || !path.ends_with(suffix) || path.size() <= prefix.size() + suffix.size())
            return false;
        const auto id = path.substr(prefix.size(), path.size() - prefix.size() - suffix.size());
        const auto dash = id.find_first_not_of("0123456789");
        return dash > 0 && dash != id.npos && id[dash] == '-' && id.size() == dash + 13 &&
               id.find_first_not_of("0123456789abcdef", dash + 1) == id.npos;
    };
    if (argc > 4 && argv[argc - 4] == "yuv4mpegpipe"sv && (is_pipe("-reference") || is_pipe("-distorted"))) {
        const bool reference = is_pipe("-reference");
        bool matched = false, partial = false;
        for (int i = 1; i + 1 < argc; ++i) {
            if (argv[i] != "-i"sv) continue;
            const auto name = std::filesystem::path(argv[i + 1]).filename();
            partial = !reference && name == "partial-pixels.avi";
            matched = partial || name == (reference ? "reference-pixels.avi" : "encoded-pixels.avi");
        }
        if (!matched) return 25;
        std::string stream = "YUV4MPEG2 W176 H176 F25:1 Ip C420jpeg\n";
        constexpr int area = 176 * 176;
        for (int frame = 0; frame < 3; ++frame) {
            stream += "FRAME\n";
            for (int i = 0; i < area; ++i) {
                const int level = 32 + (i % 176 + i / 176 + frame * 13) % 160;
                stream.push_back(static_cast<char>(level + (reference ? 0 : frame)));
            }
            stream.append(area / 2, static_cast<char>(128));
        }
        if (partial) stream.pop_back();
        HANDLE pipe = CreateFileA(argv[argc - 1], GENERIC_WRITE, 0, nullptr, OPEN_EXISTING, 0, nullptr);
        if (pipe == INVALID_HANDLE_VALUE) return 23;
        DWORD sent = 0;
        const auto ok = WriteFile(pipe, stream.data(), static_cast<DWORD>(stream.size()), &sent, nullptr);
        CloseHandle(pipe);
        if (!ok || sent != stream.size()) return 24;
        std::puts("frame=3\nprogress=end");
        return 0;
    }
    if (argc > 4 && argv[argc - 3] == "-pix_fmt"sv &&
        (is_pipe("-perceptual-source") || is_pipe("-perceptual-test"))) {
        const bool source = is_pipe("-perceptual-source");
        const auto name = source ? "original-patches.avi" : "altered-patches.avi";
        bool matched = false;
        for (int i = 1; i + 1 < argc; ++i)
            if (argv[i] == "-i"sv && std::filesystem::path(argv[i + 1]).filename() == name) matched = true;
        const int channels = argv[argc - 2] == "gray16le"sv ? 1 : argv[argc - 2] == "rgb48le"sv ? 3 : 0;
        if (!channels || !matched) return 25;
        std::vector<unsigned short> pixels(176 * 176 * channels);
        HANDLE pipe = CreateFileA(argv[argc-1], GENERIC_WRITE, 0, nullptr, OPEN_EXISTING, 0, nullptr);
        if (pipe == INVALID_HANDLE_VALUE) return 23;
        bool ok = true;
        for (int frame = 0; frame < 2; ++frame) {
            for (int x = 0; x < 176 * 176; ++x) {
                const bool bright = (x % 176 < 88) != (frame && !source);
                std::fill_n(pixels.data() + x * channels, channels, bright ? 50000 : 16000);
            }
            DWORD sent = 0;
            const DWORD bytes = static_cast<DWORD>(pixels.size() * sizeof(unsigned short));
            ok = ok && WriteFile(pipe, pixels.data(), bytes, &sent, nullptr) && sent == bytes;
        }
        CloseHandle(pipe);
        return ok ? 0 : 24;
    }
    if (argc > 4 && argv[argc - 2] == "framecrc"sv) {
        bool data = false;
        bool seek = false, tail = false, gap = false, identified = false;
        for (int i = 1; i < argc - 1; ++i) {
            const std::string_view arg(argv[i]);
            data |= i > 2 && arg == "pipe:1" && argv[i - 1] == "data"sv && argv[i - 2] == "-f"sv;
            seek |= arg == "-ss" && std::string_view(argv[i + 1]) != "0.000000000";
            tail |= arg == "-sseof";
            if (arg == "-i") {
                const auto name = std::filesystem::path(argv[i + 1]).filename();
                gap = name == "clock-gap.mov";
                identified = gap || name == "clock-grid.mov" || name == "clock-prefix.mov";
            }
        }
        if (!identified || !data || !is_pipe("-gpu-frames")) return 22;
        _setmode(_fileno(stdout), _O_BINARY);
        HANDLE pipe = CreateFileA(argv[argc - 1], GENERIC_WRITE, 0, nullptr, OPEN_EXISTING, 0, nullptr);
        if (pipe == INVALID_HANDLE_VALUE) return 23;
        // The reader consumes one payload byte for each listing. Only the simulated decoder receives these bytes.
        std::string listing = "#tb 0: 1/1000\n";
        const int first = tail ? 85 : seek ? 72 : 0;
        const int end = seek ? first + 1 : 90;
        for (int frame = first; frame < end; ++frame) {
            const int dts = 375 + 500 * frame;
            const int pts = gap && frame == 50 ? dts - 500 : dts;
            listing += "0, " + std::to_string(dts) + ", " + std::to_string(pts) + ", 500, 1, 0x00580058\n";
        }
        DWORD sent = 0;
        const auto ok = WriteFile(pipe, listing.data(), static_cast<DWORD>(listing.size()), &sent, nullptr);
        CloseHandle(pipe);
        if (!ok || sent != listing.size()) return 24;
        for (int i = first; i < end; ++i) std::putchar('X');
        return 0;
    }
#endif
    if (argc > 3 && argv[argc - 1] == "-"sv) {
        for (int i = 1; i + 1 < argc; ++i) {
            if (argv[i] != "-i"sv || !std::string_view(argv[i+1]).ends_with("bars.avi")) continue;
#ifdef _WIN32
            _setmode(_fileno(stdout), _O_BINARY);
#endif
            std::puts("YUV4MPEG2 W160 H96 F24:1 Ip Cmono");
            const bool short_input = std::string_view(argv[i+1]).ends_with("short-bars.avi");
            int frames = short_input ? 2 : 8, bars = 12;
            for (int j = 1; j + 1 < argc; ++j) {
                if (argv[j] == "-frames:v"sv && argv[j + 1] == "1"sv) frames = 1;
                if (argv[j] == "-ss"sv && std::string_view(argv[j + 1]).starts_with("3.")) bars = 6;
            }
            for (int frame = 0; frame < frames; ++frame) {
                if (short_input && frame == 1) bars = 6;
                std::puts("FRAME");
                for (int y = 0; y < 96; ++y) {
                    for (int x = 0; x < 160; ++x) std::putchar(y < bars || y >= 96 - bars ? 16 : 80 + x % 100);
                }
            }
            return 0;
        }
    }
    return 2;
}
