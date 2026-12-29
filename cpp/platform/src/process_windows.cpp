// Windows ChildProcess implementation via CreateProcessW and Job Objects.
//
// Each child runs in a Job Object configured with JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
// so terminate() and parent exit/crash kill the child and all descendants together.
// Uses PROC_THREAD_ATTRIBUTE_HANDLE_LIST so each child inherits only its own stdio
// handles, preventing concurrent spawns from leaking pipe handles across children.
#include "vml/platform/process.h"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

#include "error_lines.h"
#include "read_ahead.h"
#include "text_windows.h"

namespace vml::platform {

namespace {

// Observe existing jobs without duplicating their kill-on-close handles.
// A job is accounted once, on destruction or as part of a live snapshot.
struct JobMeasurements {
    std::mutex mutex;
    std::vector<HANDLE> live;
    ChildUsage finished;

    static void add(ChildUsage& usage, HANDLE job) {
        JOBOBJECT_BASIC_ACCOUNTING_INFORMATION times{};
        if (QueryInformationJobObject(job, JobObjectBasicAccountingInformation, &times, sizeof times, nullptr)) {
            usage.cpu_seconds += static_cast<double>(times.TotalKernelTime.QuadPart + times.TotalUserTime.QuadPart) / 1e7;
        } else {
            usage.cpu_available = false;
        }
        JOBOBJECT_EXTENDED_LIMIT_INFORMATION memory{};
        if (QueryInformationJobObject(job, JobObjectExtendedLimitInformation, &memory, sizeof memory, nullptr)) {
            usage.largest_peak_bytes = std::max(usage.largest_peak_bytes, memory.PeakJobMemoryUsed);
        } else {
            usage.peak_available = false;
        }
    }
};

std::atomic<JobMeasurements*> measuring{nullptr};

// RAII wrapper for a Win32 HANDLE (treats INVALID_HANDLE_VALUE as null).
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

// Quotes one argument using Microsoft CRT CommandLineToArgvW rules: wraps in
// double quotes if empty or containing whitespace/quotes, and escapes quotes
// and any immediately preceding backslashes.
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
        // Double backslashes immediately before a quote, then escape the quote itself.
        quoted.append(c == L'"' ? backslashes * 2 + 1 : backslashes, L'\\');
        quoted.push_back(c);
        backslashes = 0;
    }
    quoted.append(backslashes * 2, L'\\');  // Escape trailing backslashes before closing quote.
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

// Anonymous pipe whose write end is inheritable by the child process.
struct Pipe {
    Handle read;
    Handle write;
};

// Creates a pipe with requested buffer size `bytes` (0 = OS default).
Pipe make_pipe(std::size_t bytes = 0) {
    SECURITY_ATTRIBUTES inheritable{sizeof(SECURITY_ATTRIBUTES), nullptr, TRUE};
    HANDLE read = nullptr;
    HANDLE write = nullptr;
    if (!CreatePipe(&read, &write, &inheritable, static_cast<DWORD>(std::min<std::size_t>(bytes, 1u << 30)))) {
        fail("a pipe could not be made");
    }
    Pipe pipe{Handle(read), Handle(write)};
    // Keep the parent's read end non-inheritable.
    SetHandleInformation(pipe.read.get(), HANDLE_FLAG_INHERIT, 0);
    return pipe;
}

// Creates a Job Object configured to kill all member processes on last-handle close.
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

// Returns PIDs currently in `job` in join order (root child first, then descendants).
std::vector<DWORD> job_processes(HANDLE job) {
    // Header + room for up to ~254 PIDs, far more than any child subtree spawns.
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

// Returns true if `process` is conhost.exe (skipped during suspend).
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

// Looks up ntdll's undocumented NtSuspendProcess / NtResumeProcess (Windows has
// no public process-wide suspend API); returns nullptr if unavailable.
using ProcessCall = LONG(WINAPI*)(HANDLE);
ProcessCall ntdll_call(const char* name) {
    const HMODULE ntdll = GetModuleHandleW(L"ntdll.dll");
    if (ntdll == nullptr) {
        return nullptr;
    }
    // Cast through void (*)() to silence compiler warnings on FARPROC casts.
    return reinterpret_cast<ProcessCall>(reinterpret_cast<void (*)()>(GetProcAddress(ntdll, name)));
}

}  // namespace

void measure_child_jobs(bool enable) {
    // Like the POSIX reaper, keep the mutex alive for detached workers
    // that can still finish while process statics are being destroyed.
    static JobMeasurements* const counters = new JobMeasurements;
    const std::lock_guard lock(counters->mutex);
    counters->finished = {};
    counters->live.clear();
    measuring = enable ? counters : nullptr;
}

ChildUsage child_usage() {
    if (auto* counters = measuring.load()) {
        const std::lock_guard lock(counters->mutex);
        ChildUsage snapshot = counters->finished;
        for (HANDLE job : counters->live) JobMeasurements::add(snapshot, job);
        return snapshot;
    }
    return {0, 0, false, false};
}

struct ChildProcess::State {
    Handle process;
    Handle job;
    Handle output;  // Child stdout read handle.
    DWORD id = 0;
    std::string unread;  // Buffered stdout bytes read ahead by read_line().
    bool output_ended = false;
    int output_error = 0;  // Win32 error code on failed read (0 on clean EOF).

    std::size_t read_raw(void* into, std::size_t bytes) {
        if (output_ended) {
            return 0;
        }
        const DWORD wanted = static_cast<DWORD>(std::min<std::size_t>(bytes, 1u << 30));
        DWORD count = 0;
        const BOOL succeeded = ReadFile(output.get(), into, wanted, &count, nullptr);
        const DWORD error = succeeded ? ERROR_SUCCESS : GetLastError();
        if (succeeded && count > 0) {
            return count;
        }
        output_ended = true;
        // ERROR_BROKEN_PIPE is normal EOF when the child closes stdout.
        output_error = error == ERROR_BROKEN_PIPE ? 0 : static_cast<int>(error);
        return 0;
    }

    // Processes suspended by suspend() in suspension order (open handles pin
    // their PIDs against recycling) and nested hold count, guarded by hold_mutex.
    std::mutex hold_mutex;
    int holds = 0;
    std::vector<std::pair<DWORD, Handle>> suspended;
    // Write end of stop_by_input stdin pipe and ask_to_stop() timestamp (guarded by hold_mutex).
    Handle stop_input;
    bool asked = false;
    std::chrono::steady_clock::time_point asked_time;

    ErrorLines errors;

    ~State() {
        if (process) {
            if (auto* counters = measuring.load()) {
                const std::lock_guard lock(counters->mutex);
                if (std::erase(counters->live, job.get())) JobMeasurements::add(counters->finished, job.get());
            }
            TerminateJobObject(job.get(), 1);
        }
    }
};

ChildProcess ChildProcess::start(const std::vector<std::string>& arguments, const ProcessOptions& options) {
    if (arguments.empty()) {
        throw ProcessError("no program to start");
    }
    // Create the Job Object first so CreateProcessW attaches the child atomically.
    Handle job = make_job();
    Pipe output = make_pipe(options.output_pipe_bytes);
    Pipe error = make_pipe();
    Handle input;
    Handle stop_input;
    if (options.stop_by_input) {
        // Create both ends non-inheritable, then mark only the child's read end
        // inheritable so our write end cannot leak to concurrent child spawns.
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

    // Restrict handle inheritance to the three stdio handles and attach the
    // Job Object atomically at creation (avoiding the CREATE_SUSPENDED race
    // where end_process_now() on Ctrl+C could leave a suspended orphan outside the job).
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
    // By default Windows inherits Idle/Below Normal priority; override to Normal when requested.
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
        // Format like Python's OSError ("[WinError 2] The system cannot find the file specified").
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
    if (auto* counters = measuring.load()) {
        const std::lock_guard lock(counters->mutex);
        counters->live.push_back(state->job.get());
    }
    state->stop_input = std::move(stop_input);

    // Close parent's copies of child write ends so readers observe EOF when the child exits.
    output.write.reset();
    error.write.reset();
    state->output = std::move(output.read);
    state->errors.start(options, [pipe = std::move(error.read)](auto& buffer) {
        DWORD count = 0;
        return ReadFile(pipe.get(), buffer, sizeof buffer, &count, nullptr) ? count : 0;
    });
    return ChildProcess(std::move(state));
}

ChildProcess::ChildProcess(std::unique_ptr<State> state) : state_(std::move(state)) {}
ChildProcess::ChildProcess(ChildProcess&&) noexcept = default;
ChildProcess& ChildProcess::operator=(ChildProcess&&) noexcept = default;
ChildProcess::~ChildProcess() = default;

std::optional<std::string> ChildProcess::read_line() {
    return read_output_line(state_.get());
}

std::size_t ChildProcess::read(void* into, std::size_t bytes) {
    return read_output(state_.get(), into, bytes);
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
    // Release all suspend holds (LIFO, matching resume()) so the child can read the stop signal.
    if (resume_process != nullptr) {
        for (auto done = state_->suspended.rbegin(); done != state_->suspended.rend(); ++done) {
            resume_process(done->second.get());
        }
    }
    state_->suspended.clear();
    state_->holds = 0;
    // Write a line before closing so the child wakes up even if EOF were delayed;
    // pipe is otherwise empty so WriteFile never blocks (fails harmlessly if child exited).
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
        return;  // Already stopping gracefully; do not freeze it.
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
        // Re-verify job membership in case the PID was recycled after enumeration.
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
        return;  // Not suspended, or another hold is still active.
    }
    if (resume_process != nullptr) {
        for (auto done = state_->suspended.rbegin(); done != state_->suspended.rend(); ++done) {
            resume_process(done->second.get());
        }
    }
    state_->suspended.clear();
}

void ChildProcess::end_at_normal_priority() {
    // Handle from CreateProcessW includes PROCESS_SET_INFORMATION; calls fail
    // harmlessly if the process has already exited.
    const DWORD priority = GetPriorityClass(state_->process.get());
    if (priority == IDLE_PRIORITY_CLASS || priority == BELOW_NORMAL_PRIORITY_CLASS) {
        SetPriorityClass(state_->process.get(), NORMAL_PRIORITY_CLASS);
    }
}

std::string ChildProcess::standard_error() { return state_->errors.tail(); }

int ChildProcess::process_id() const { return static_cast<int>(state_->id); }

void start_programs_in_this_group() {}  // Handled by Windows Job Objects.

void end_programs_now() {}  // Handled by JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE.

}  // namespace vml::platform
