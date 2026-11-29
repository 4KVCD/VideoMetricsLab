// What every system's ChildProcess shares.
#include "vml/platform/process.h"

#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <thread>
#include <utility>
#include <vector>

#include "vml/platform/blocking_calls.h"

namespace vml::platform {

std::optional<ProcessOutput> finished_program(const std::vector<std::string>& arguments,
                                              std::chrono::milliseconds timeout) {
    try {
        ProcessOutput output = run_program(arguments, timeout);
        return output.timed_out ? std::nullopt : std::optional(std::move(output));
    } catch (const ProcessError&) {
        return std::nullopt;
    }
}

std::string read_to_end(ChildProcess& process) {
    blocking_call("program output read to its end");
    std::string all;
    std::vector<char> chunk(1 << 16);
    while (const std::size_t count = process.read(chunk.data(), chunk.size())) {
        all.append(chunk.data(), count);
    }
    return all;
}

int ChildProcess::wait() {
    blocking_call("program's end");
    return wait_untold();
}

std::size_t ChildProcess::read_full(void* into, std::size_t bytes, const std::atomic<bool>& stop) {
    auto* const start = static_cast<std::uint8_t*>(into);
    std::size_t filled = 0;
    while (filled < bytes) {
        gather(bytes - filled, stop);
        const std::size_t got = read(start + filled, bytes - filled);
        if (got == 0) {
            break;
        }
        filled += got;
    }
    return filled;
}

std::string error_tail(const std::string& kept) {
    if (kept.size() <= error_tail_bytes) {
        return kept;
    }
    const std::size_t cut = kept.size() - error_tail_bytes;
    if (kept[cut - 1] == '\n') {
        return kept.substr(cut);  // a line starts there
    }
    const std::size_t line_end = kept.find('\n', cut);
    if (line_end == std::string::npos || line_end + 1 == kept.size()) {
        return kept.substr(cut);  // the last line alone is longer
    }
    return kept.substr(line_end + 1);
}

std::string universal_newlines(std::string_view text) {
    std::string lines;
    lines.reserve(text.size());
    for (std::size_t i = 0; i < text.size(); ++i) {
        if (text[i] != '\r') {
            lines.push_back(text[i]);
        } else if (i + 1 == text.size() || text[i + 1] != '\n') {
            lines.push_back('\n');  // a lone "\r"; one before "\n" goes
        }
    }
    return lines;
}

void keep_error_tail(std::string& kept, std::string_view written) {
    kept.append(written);
    if (kept.size() >= 2 * error_tail_bytes) {
        kept = error_tail(kept);
    }
}

ProcessOutput run_program(const std::vector<std::string>& arguments, std::chrono::milliseconds timeout,
                          const ProcessOptions& options, const std::function<bool()>& stop) {
    // A question with a time limit (a tool's version, a file's streams): at
    // Idle priority on a busy PC it could take minutes and run out of time,
    // which would be taken for a broken tool or file.
    if (!arguments.empty()) {
        blocking_call(std::filesystem::path(arguments[0]).filename().string());
    }
    ProcessOptions question = options;
    question.at_least_normal_priority = true;
    ChildProcess child = ChildProcess::start(arguments, question);
    // Read on a thread of its own, so that a program writing a lot is never
    // held up by a full pipe while this one waits for it to end.
    std::string output;
    std::thread reader([&child, &output] {
        while (const std::optional<std::string> line = child.read_line()) {
            output += *line;
            output += '\n';
        }
    });
    ProcessOutput result;
    const auto deadline = std::chrono::steady_clock::now() + timeout;
    while (true) {
        const auto left = std::max(std::chrono::duration_cast<std::chrono::milliseconds>(
                                       deadline - std::chrono::steady_clock::now()),
                                   std::chrono::milliseconds(0));
        if (child.wait_for(stop ? std::min(left, std::chrono::milliseconds(100)) : left)) {
            break;
        }
        if (stop && stop()) {
            child.terminate();
            result.stopped = true;
            break;
        }
        if (std::chrono::steady_clock::now() >= deadline) {
            child.terminate();
            result.timed_out = true;
            break;
        }
    }
    result.exit_code = child.wait_untold();  // it has ended, or was ended: told at the start
    reader.join();
    result.standard_output = std::move(output);
    result.standard_error = child.standard_error();
    return result;
}

}  // namespace vml::platform
