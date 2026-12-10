// ChildProcess on Windows: CreateProcessW with pipes, in a job object of its
// own.
//
// Each program is put in a job object that ends every process in it when
// the job's last handle closes (JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE). The
// handle is the app's alone, so the program and whatever it starts end with
// the app, however the app ends, and terminate() ends them together.
//
// Only the program's own pipe ends are handed down to it
// (PROC_THREAD_ATTRIBUTE_HANDLE_LIST), as Python's subprocess does. Handed
// down by plain inheritance, two programs started at the same moment could
// each take a copy of the other's pipe, and a reader would then wait for an
// end of output that never comes.
#include "vml/platform/process.h"

#include <algorithm>
#include <cctype>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <string_view>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>

#include "error_lines.h"
#include "read_ahead.h"
#include "text_windows.h"

namespace vml::platform {

namespace {

// A Windows handle, closed when it goes.
class Handle {
public:
    Handle() = default;
    explicit Handle(HANDLE handle) : handle_(handle == INVALID_HANDLE_VALUE ? nullptr : handle) {}
    Handle(Handle&& other) noexcept : handle_(other.release()) {}
    Handle& operator=(Handle&& other) noexcept {
        if (this != &other) {
            reset(other.release());
        }
        return *this;
    }
    ~Handle() { reset(); }

    HANDLE get() const { return handle_; }
    explicit operator bool() const { return handle_ != nullptr; }
    HANDLE release() { return std::exchange(handle_, nullptr); }
    void reset(HANDLE handle = nullptr) {
        if (handle_ != nullptr) {
            CloseHandle(handle_);
        }
        handle_ = handle;
    }

private:
    HANDLE handle_ = nullptr;
};

[[noreturn]] void fail(const std::string& what) {
    throw ProcessError(what + " (Windows error " + std::to_string(GetLastError()) + ")");
}

// One argument quoted as the Microsoft C run-time reads a command line back
// into arguments (CommandLineToArgvW): in double quotes when it has a space,
// a tab or a quote or is empty, with its quotes and the backslashes before
// them escaped.
std::wstring quote_argument(const std::wstring& argument) {
    if (!argument.empty() && argument.find_first_of(L" \t\n\v\"") == std::wstring::npos) {
        return argument;
    }
    std::wstring quoted = L"\"";
    std::size_t backslashes = 0;
    for (const wchar_t c : argument) {
        if (c == L'\\') {
            ++backslashes;
            continue;
        }
        // Backslashes count double before a quote, which itself is escaped.
        quoted.append(c == L'"' ? backslashes * 2 + 1 : backslashes, L'\\');
        quoted.push_back(c);
        backslashes = 0;
    }
    quoted.append(backslashes * 2, L'\\');  // before the closing quote
    quoted.push_back(L'"');
    return quoted;
}

std::wstring command_line(const std::vector<std::string>& arguments) {
    std::wstring line;
    for (const std::string& argument : arguments) {
        if (!line.empty()) {
            line.push_back(L' ');
        }
        line += quote_argument(widen(argument));
    }
    return line;
}

// A pipe whose write end is handed to the program.
struct Pipe {
    Handle read;
    Handle write;
};

// `bytes` is how much it holds; 0 is the system's size.
Pipe make_pipe(std::size_t bytes = 0) {
    SECURITY_ATTRIBUTES inheritable{sizeof(SECURITY_ATTRIBUTES), nullptr, TRUE};
    HANDLE read = nullptr;
    HANDLE write = nullptr;
    if (!CreatePipe(&read, &write, &inheritable, static_cast<DWORD>(std::min<std::size_t>(bytes, 1u << 30)))) {
        fail("a pipe could not be made");
    }
    Pipe pipe{Handle(read), Handle(write)};
    // Only the write end goes to the program.
    SetHandleInformation(pipe.read.get(), HANDLE_FLAG_INHERIT, 0);
    return pipe;
}

// A job object that ends its processes when its last handle closes.
Handle make_job() {
    Handle job(CreateJobObjectW(nullptr, nullptr));
    if (!job) {
        fail("a job object could not be made");
    }
    JOBOBJECT_EXTENDED_LIMIT_INFORMATION limits{};
    limits.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
    if (!SetInformationJobObject(job.get(), JobObjectExtendedLimitInformation, &limits, sizeof limits)) {
        fail("a job object could not be set up");
    }
    return job;
}

// The ids of the processes in `job`, in the order they joined it: the
// program, then what it started.
std::vector<DWORD> job_processes(HANDLE job) {
    // The two counts, then room for far more ids than a program starts.
    std::vector<ULONG_PTR> buffer(256);
    auto* list = reinterpret_cast<JOBOBJECT_BASIC_PROCESS_ID_LIST*>(buffer.data());
    if (!QueryInformationJobObject(job, JobObjectBasicProcessIdList, list,
                                   static_cast<DWORD>(buffer.size() * sizeof(ULONG_PTR)), nullptr)) {
        return {};
    }
    const std::size_t first = offsetof(JOBOBJECT_BASIC_PROCESS_ID_LIST, ProcessIdList) / sizeof(ULONG_PTR);
    std::vector<DWORD> ids;
    for (DWORD i = 0; i < list->NumberOfProcessIdsInList; ++i) {
        ids.push_back(static_cast<DWORD>(buffer[first + i]));
    }
    return ids;
}

// Whether the process is a console host (conhost.exe), which Windows starts
// for each console program: it does no work, so it is not suspended.
bool is_console_host(HANDLE process) {
    wchar_t path[MAX_PATH];
    DWORD length = MAX_PATH;
    if (!QueryFullProcessImageNameW(process, 0, path, &length)) {
        return false;
    }
    const std::wstring_view name = std::wstring_view(path, length).substr(
        std::wstring_view(path, length).find_last_of(L'\\') + 1);
    return CompareStringOrdinal(name.data(), static_cast<int>(name.size()), L"conhost.exe", -1, TRUE) == CSTR_EQUAL;
}

// ntdll's NtSuspendProcess or NtResumeProcess, which suspend or resume every
// thread of a process at once, as psutil does it for the Python app (Windows
// documents no call that does); nullptr if ntdll lacks it.
using ProcessCall = LONG(WINAPI*)(HANDLE);
ProcessCall ntdll_call(const char* name) {
    const HMODULE ntdll = GetModuleHandleW(L"ntdll.dll");
    if (ntdll == nullptr) {
        return nullptr;
    }
    // Through void (*)(), which any function type may be cast from and to.
    return reinterpret_cast<ProcessCall>(reinterpret_cast<void (*)()>(GetProcAddress(ntdll, name)));
}

}  // namespace

struct ChildProcess::State {
    Handle process;
    Handle job;
    Handle output;  // the program's standard output, read by read_line
    DWORD id = 0;
    std::string unread;  // read from the pipe, not yet given as lines
    bool output_ended = false;
    int output_error = 0;  // output_error()
    // Marks the output ended after a read that gave nothing (`succeeded`:
    // ReadFile's answer). A pipe the program closed fails with
    // ERROR_BROKEN_PIPE, which is no error here.
    void end_output(BOOL succeeded) {
        const DWORD error = succeeded ? ERROR_SUCCESS : GetLastError();
        output_ended = true;
        output_error = error == ERROR_BROKEN_PIPE ? 0 : static_cast<int>(error);
    }
    // The processes suspend() has suspended, each once, in that order. The
    // handles keep their ids from going to other processes meanwhile.
    // `holds` counts the suspend() calls not yet let go; `hold_mutex` guards
    // both.
    std::mutex hold_mutex;
    int holds = 0;
    std::vector<std::pair<DWORD, Handle>> suspended;
    // The writing end of the program's standard input (stop_by_input), until
    // ask_to_stop closes it; `asked` once it has, at `asked_time`. Guarded by hold_mutex.
    Handle stop_input;
    bool asked = false;
    std::chrono::steady_clock::time_point asked_time;

    // Standard error, read on a thread of its own so the program never
    // waits on a full pipe; its end is kept (keep_error_tail).
    std::thread error_reader;
    std::mutex error_mutex;
    std::condition_variable error_ended_signal;
    std::string error_text;
    bool error_ended = false;

    ~State() {
        if (process) {
            TerminateJobObject(job.get(), 1);
        }
        if (error_reader.joinable()) {
            error_reader.join();
        }
    }
};

ChildProcess ChildProcess::start(const std::vector<std::string>& arguments, const ProcessOptions& options) {
    if (arguments.empty()) {
        throw ProcessError("no program to start");
    }
    // The job first: the program starts in it.
    Handle job = make_job();
    Pipe output = make_pipe(options.output_pipe_bytes);
    Pipe error = make_pipe();
    Handle input;
    Handle stop_input;
    if (options.stop_by_input) {
        // Made with neither end inheritable, and only the program's end made so: this process's end must never
        // reach another program (one started at the same moment, or a restart through QProcess), whose copy would
        // keep the pipe open after ask_to_stop closed it.
        SECURITY_ATTRIBUTES own{sizeof(SECURITY_ATTRIBUTES), nullptr, FALSE};
        HANDLE read = nullptr;
        HANDLE write = nullptr;
        if (!CreatePipe(&read, &write, &own, 0)) {
            fail("a pipe could not be made");
        }
        input = Handle(read);
        stop_input = Handle(write);
        if (!SetHandleInformation(input.get(), HANDLE_FLAG_INHERIT, HANDLE_FLAG_INHERIT)) {
            fail("a pipe could not be handed down");
        }
    } else {
        SECURITY_ATTRIBUTES inheritable{sizeof(SECURITY_ATTRIBUTES), nullptr, TRUE};
        input = Handle(CreateFileW(L"NUL", GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE, &inheritable,
                                   OPEN_EXISTING, 0, nullptr));
        if (!input) {
            fail("NUL could not be opened");
        }
    }

    // The three handles the program is given, and no others; and its job, which Windows puts it in as it is
    // created. (Started suspended and put in its job afterwards, a program started just as this process was ended,
    // by end_process_now on a Ctrl+C while the videos are read, stayed outside any job, suspended for good.)
    HANDLE handed_down[3] = {input.get(), output.write.get(), error.write.get()};
    HANDLE jobs[1] = {job.get()};
    SIZE_T list_size = 0;
    InitializeProcThreadAttributeList(nullptr, 2, 0, &list_size);
    std::vector<char> list_memory(list_size);
    auto* attributes = reinterpret_cast<LPPROC_THREAD_ATTRIBUTE_LIST>(list_memory.data());
    if (!InitializeProcThreadAttributeList(attributes, 2, 0, &list_size) ||
        !UpdateProcThreadAttribute(attributes, 0, PROC_THREAD_ATTRIBUTE_HANDLE_LIST, handed_down,
                                   sizeof handed_down, nullptr, nullptr) ||
        !UpdateProcThreadAttribute(attributes, 0, PROC_THREAD_ATTRIBUTE_JOB_LIST, jobs, sizeof jobs, nullptr,
                                   nullptr)) {
        fail("the program's handles and job could not be listed");
    }

    STARTUPINFOEXW startup{};
    startup.StartupInfo.cb = sizeof startup;
    startup.StartupInfo.dwFlags = STARTF_USESTDHANDLES;
    startup.StartupInfo.hStdInput = input.get();
    startup.StartupInfo.hStdOutput = output.write.get();
    startup.StartupInfo.hStdError = error.write.get();
    startup.lpAttributeList = attributes;

    std::wstring line = command_line(arguments);
    const std::wstring folder = options.working_directory.empty() ? std::wstring() : options.working_directory.wstring();
    PROCESS_INFORMATION started{};
    // Without a priority class Windows starts it at this process's if that
    // is Idle or Below normal, else at Normal.
    DWORD flags = CREATE_NO_WINDOW | EXTENDED_STARTUPINFO_PRESENT | CREATE_UNICODE_ENVIRONMENT;
    if (options.at_least_normal_priority) {
        const DWORD own = GetPriorityClass(GetCurrentProcess());
        if (own == IDLE_PRIORITY_CLASS || own == BELOW_NORMAL_PRIORITY_CLASS) {
            flags |= NORMAL_PRIORITY_CLASS;
        }
    }
    const BOOL made = CreateProcessW(nullptr, line.data(), nullptr, nullptr, TRUE, flags, nullptr,
                                     folder.empty() ? nullptr : folder.c_str(), &startup.StartupInfo, &started);
    const DWORD start_error = made ? ERROR_SUCCESS : GetLastError();
    DeleteProcThreadAttributeList(attributes);
    if (!made) {
        // As Python's OSError says it, which the callers' messages carry:
        // "[WinError 2] The system cannot find the file specified" when
        // FFmpeg is not where it was looked for.
        std::string reason = std::system_category().message(static_cast<int>(start_error));
        while (!reason.empty() && (reason.back() == '.' || std::isspace(static_cast<unsigned char>(reason.back())))) {
            reason.pop_back();
        }
        const std::string what = "[WinError " + std::to_string(start_error) + "] " + reason;
        if (start_error == ERROR_FILE_NOT_FOUND || start_error == ERROR_PATH_NOT_FOUND) {
            throw ProgramNotFound(what);
        }
        throw ProcessError(what);
    }
    auto state = std::make_unique<State>();
    state->process = Handle(started.hProcess);
    CloseHandle(started.hThread);
    state->id = started.dwProcessId;
    state->job = std::move(job);
    state->stop_input = std::move(stop_input);

    // The program has its copies; ours must close, or the pipes never end.
    output.write.reset();
    error.write.reset();
    state->output = std::move(output.read);
    state->error_reader = std::thread([raw = state.get(), pipe = std::move(error.read),
                                       lines = ErrorLines(options.on_error_line)]() mutable {
        char buffer[4096];
        DWORD count = 0;
        while (ReadFile(pipe.get(), buffer, sizeof buffer, &count, nullptr) && count > 0) {
            lines.add(std::string_view(buffer, count));
            const std::lock_guard lock(raw->error_mutex);
            keep_error_tail(raw->error_text, std::string_view(buffer, count));
        }
        lines.finish();
        const std::lock_guard lock(raw->error_mutex);
        raw->error_ended = true;
        raw->error_ended_signal.notify_all();
    });
    return ChildProcess(std::move(state));
}

ChildProcess::ChildProcess(std::unique_ptr<State> state) : state_(std::move(state)) {}
ChildProcess::ChildProcess(ChildProcess&&) noexcept = default;
ChildProcess& ChildProcess::operator=(ChildProcess&&) noexcept = default;
ChildProcess::~ChildProcess() = default;

std::optional<std::string> ChildProcess::read_line() {
    while (true) {
        if (std::optional<std::string> line = take_line(state_->unread)) {
            return line;
        }
        if (state_->output_ended) {
            if (state_->unread.empty()) {
                return std::nullopt;
            }
            return std::exchange(state_->unread, std::string());
        }
        char buffer[4096];
        DWORD count = 0;
        const BOOL succeeded = ReadFile(state_->output.get(), buffer, sizeof buffer, &count, nullptr);
        if (succeeded && count > 0) {
            state_->unread.append(buffer, count);
        } else {
            state_->end_output(succeeded);
        }
    }
}

std::size_t ChildProcess::read(void* into, std::size_t bytes) {
    if (bytes == 0) {
        return 0;
    }
    if (!state_->unread.empty()) {  // what read_line read ahead
        return take_bytes(state_->unread, into, bytes);
    }
    if (state_->output_ended) {
        return 0;
    }
    DWORD count = 0;
    const DWORD wanted = static_cast<DWORD>(std::min<std::size_t>(bytes, 1u << 30));
    const BOOL succeeded = ReadFile(state_->output.get(), into, wanted, &count, nullptr);
    if (succeeded && count > 0) {
        return count;
    }
    state_->end_output(succeeded);
    return 0;
}

int ChildProcess::output_error() const { return state_->output_error; }

std::string exit_code_text(int exit_code) { return std::to_string(static_cast<std::uint32_t>(exit_code)); }

int ChildProcess::wait_untold() {
    WaitForSingleObject(state_->process.get(), INFINITE);
    DWORD code = 0;
    GetExitCodeProcess(state_->process.get(), &code);
    return static_cast<int>(code);
}

bool ChildProcess::wait_for(std::chrono::milliseconds timeout) {
    return WaitForSingleObject(state_->process.get(), static_cast<DWORD>(timeout.count())) == WAIT_OBJECT_0;
}

void ChildProcess::terminate() { TerminateJobObject(state_->job.get(), 1); }

bool ChildProcess::ask_to_stop() {
    static const ProcessCall resume_process = ntdll_call("NtResumeProcess");
    const std::lock_guard lock(state_->hold_mutex);
    if (state_->asked) {
        return true;
    }
    if (!state_->stop_input) {
        return false;
    }
    state_->asked = true;
    state_->asked_time = std::chrono::steady_clock::now();
    // Every hold let go, the last suspended first (as resume() does): a program held could not read the ask.
    if (resume_process != nullptr) {
        for (auto done = state_->suspended.rbegin(); done != state_->suspended.rend(); ++done) {
            resume_process(done->second.get());
        }
    }
    state_->suspended.clear();
    state_->holds = 0;
    // A line, then the end: a copy of the end that reached another process could hold off the end, never the line.
    // Nothing else is written to the pipe, so the write does not wait. It fails where the program has gone
    // already, which is fine.
    static constexpr char line[] = "stop\n";
    DWORD written = 0;
    WriteFile(state_->stop_input.get(), line, sizeof line - 1, &written, nullptr);
    state_->stop_input.reset();
    return true;
}

std::optional<std::chrono::steady_clock::time_point> ChildProcess::asked_at() const {
    const std::lock_guard lock(state_->hold_mutex);
    return state_->asked ? std::optional(state_->asked_time) : std::nullopt;
}

void ChildProcess::suspend() {
    static const ProcessCall suspend_process = ntdll_call("NtSuspendProcess");
    const std::lock_guard lock(state_->hold_mutex);
    if (state_->asked) {
        return;  // it is stopping on its own, which held it could not
    }
    ++state_->holds;
    if (suspend_process == nullptr) {
        return;
    }
    for (const DWORD id : job_processes(state_->job.get())) {
        if (std::any_of(state_->suspended.begin(), state_->suspended.end(),
                        [id](const auto& done) { return done.first == id; })) {
            continue;
        }
        Handle process(OpenProcess(PROCESS_SUSPEND_RESUME | PROCESS_QUERY_LIMITED_INFORMATION, FALSE, id));
        // The id may have gone to another process since the job listed it.
        BOOL in_job = FALSE;
        if (!process || !IsProcessInJob(process.get(), state_->job.get(), &in_job) || !in_job ||
            is_console_host(process.get())) {
            continue;
        }
        if (suspend_process(process.get()) >= 0) {
            state_->suspended.emplace_back(id, std::move(process));
        }
    }
}

void ChildProcess::resume() {
    static const ProcessCall resume_process = ntdll_call("NtResumeProcess");
    const std::lock_guard lock(state_->hold_mutex);
    if (state_->holds == 0 || --state_->holds > 0) {
        return;  // not held, or still held by another
    }
    if (resume_process != nullptr) {
        for (auto done = state_->suspended.rbegin(); done != state_->suspended.rend(); ++done) {
            resume_process(done->second.get());
        }
    }
    state_->suspended.clear();
}

void ChildProcess::end_at_normal_priority() {
    // CreateProcess's handle has every right, PROCESS_SET_INFORMATION too.
    // A program already gone fails both calls, which is fine: it has ended.
    const DWORD priority = GetPriorityClass(state_->process.get());
    if (priority == IDLE_PRIORITY_CLASS || priority == BELOW_NORMAL_PRIORITY_CLASS) {
        SetPriorityClass(state_->process.get(), NORMAL_PRIORITY_CLASS);
    }
}

std::string ChildProcess::standard_error() {
    std::unique_lock lock(state_->error_mutex);
    // Once the program has ended its error output ends with it, unless a
    // program it started still holds the pipe: then what came is enough.
    state_->error_ended_signal.wait_for(lock, std::chrono::seconds(5), [this] { return state_->error_ended; });
    return universal_newlines(error_tail(state_->error_text));
}

int ChildProcess::process_id() const { return static_cast<int>(state_->id); }

void start_programs_in_this_group() {}  // a job holds them already

void end_programs_now() {}  // their jobs end them as this process ends

}  // namespace vml::platform
