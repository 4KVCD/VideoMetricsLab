// A fixed HIP device list for VshipSelection. Keep the Vship 5.1 ABI independent of the loader.
#include <cstdint>
#include <cstring>
#include <iterator>

#ifdef _WIN32
#define FAKE_EXPORT extern "C" __declspec(dllexport)
#else
#define FAKE_EXPORT extern "C" __attribute__((visibility("default")))
#endif

namespace {

struct Version {
    int major, minor, minorMinor, backend;
};

struct DeviceInfo {
    char name[256];
    std::uint64_t VRAMSize;
    int integrated;
    int MultiProcessorCount;
    int WarpSize;
    bool vulkanFeatureMatrix[26];
};

struct Gpu {
    const char* name;
    int integrated;
    int check;
};

constexpr Gpu gpus[] = {{"Integrated", 1, 0}, {"Crashed", 0, 0}, {"Discrete", 0, 2}, {"Spare", 1, 0}};
constexpr int gpu_count = static_cast<int>(std::size(gpus));

void copy_text(const char* text, char* out, int bytes) {
    if (out != nullptr && bytes > 0) {
        std::strncpy(out, text, static_cast<std::size_t>(bytes) - 1);
        out[bytes - 1] = '\0';
    }
}

}  // namespace

FAKE_EXPORT Version Vship_GetVersion() { return {5, 1, 2, 0}; }

FAKE_EXPORT int Vship_GetDeviceCount(int* count) {
    *count = gpu_count;
    return 0;
}

FAKE_EXPORT int Vship_GetDeviceInfo(DeviceInfo* info, int gpu_id) {
    if (gpu_id < 0 || gpu_id >= gpu_count) return 1;
    *info = DeviceInfo{};
    copy_text(gpus[gpu_id].name, info->name, sizeof info->name);
    info->integrated = gpus[gpu_id].integrated;
    return 0;
}

FAKE_EXPORT int Vship_GPUFullCheck(int gpu_id) {
    return gpu_id >= 0 && gpu_id < gpu_count ? gpus[gpu_id].check : 1;
}

FAKE_EXPORT int Vship_GetErrorMessage(int code, char* out, int bytes) {
    copy_text(code == 2 ? "the fake check failed" : "fake error", out, bytes);
    return 0;
}

FAKE_EXPORT int Vship_GetDetailedLastError(char* out, int bytes) {
    copy_text("", out, bytes);
    return 0;
}

// The rest of the API, which the app checks is there; a probe calls none of it.
FAKE_EXPORT int Vship_PinnedMalloc2(void**, std::uint64_t, int) { return 1; }
FAKE_EXPORT int Vship_PinnedFree2(void*, int) { return 1; }
FAKE_EXPORT int Vship_InitHandler(void**, void*) { return 1; }
FAKE_EXPORT int Vship_FreeHandler(void*) { return 1; }
FAKE_EXPORT int Vship_ComputeHandler(void*, void*, const std::uint8_t* const*, const std::uint8_t* const*,
                                     const std::int64_t*, const std::int64_t*) {
    return 1;
}
FAKE_EXPORT int Vship_GetDetailedLastErrorHandler(void*, char* out, int bytes) {
    copy_text("", out, bytes);
    return 0;
}
FAKE_EXPORT int Vship_ResetScore(void*) { return 1; }
