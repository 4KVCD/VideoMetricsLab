// Developer benchmark. Feed matched RGB48 pairs (reference then test)
// on stdin. Measure upload through synchronized reduction, no decoding.
#include "vml/structural_gpu.h"
#include "vml/process_start.h"
#include <algorithm>
#include <array>
#include <chrono>
#include <atomic>
#include <latch>
#include <exception>
#include <ctime>
#include <thread>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <vector>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <io.h>
#include <fcntl.h>
#endif
using namespace vml;
using Values = std::array<double, 4>;
Values values(StructuralScores v) { return {v.psnr, v.ssim, v.multi, v.three}; }
double processTime() {
#ifdef _WIN32
    FILETIME created, ended, kernel, user;
    if (!GetProcessTimes(GetCurrentProcess(), &created, &ended, &kernel, &user))
        return 0;
    const auto seconds = [](FILETIME t) { return (t.dwHighDateTime * 4294967296. + t.dwLowDateTime) * 1.e-7; };
    return seconds(kernel) + seconds(user);
#else
    return static_cast<double>(std::clock()) / CLOCKS_PER_SEC;
#endif
}
// Hash outside the timing loop to check the exact inputs and doubles
// between release builds, without writing large RGB fixtures to disk.
template <class T>
std::uint64_t digest(const std::vector<T>& items) {
    std::uint64_t hash = 14695981039346656037ull;
    for (const auto& item : items) {
        const auto* bytes = reinterpret_cast<const unsigned char*>(&item);
        for (std::size_t i = 0; i < sizeof(T); ++i)
            hash = (hash ^ bytes[i]) * 1099511628211ull;
    }
    return hash;
}

int main(int argc, char** argv) try {
#ifdef _WIN32
    _setmode(_fileno(stdin), _O_BINARY);
#endif
    prepare_process_environment();
    const bool strict = argc > 1 && std::string(argv[argc - 1]) == "--strict";
    if (strict)
        --argc;
    const bool upload = argc == 8 && std::string(argv[7]) == "--upload";
    const bool pipeline = argc == 8 && std::string(argv[7]) == "--pipeline";
    const bool selected = argc == 8 && std::string(argv[7]) == "--selected";
    const bool overlap = argc == 8 && std::string(argv[7]) == "--overlap";
    const bool cpuOnly = argc == 8 && std::string(argv[7]) == "--cpu";
    const bool kernels = argc == 8 && std::string(argv[7]) == "--kernels";
    if (!kernels && !cpuOnly && argc != 7 && !upload && !pipeline && !selected && !overlap)
        throw std::invalid_argument(
            "device width height pairs_per_batch timed_batches mask (0 for all) [--upload|--pipeline|--selected|--overlap|--kernels|--cpu (device = worker count)] [--strict]");
    const int device = std::stoi(argv[1]), w = std::stoi(argv[2]), h = std::stoi(argv[3]), batch = std::stoi(argv[4]),
              n = std::stoi(argv[5]), mask = std::stoi(argv[6]);
    if (strict)
        printf("scope %s device %d size %dx%d batch %d blocks %d mask %d mode %s\n",
               cpuOnly ? "rgb48-cpu-workers" : "rgb48-upload-through-drain",
               device, w, h, batch, n, mask, argc == 8 ? argv[7] : "default");
    if (strict && n == 0)
        throw std::invalid_argument("--strict requires timed batches");
    if (w < 176 || h < 176 || w > 8192 || h > 8192 || batch < 1 || batch > 64 || n < 0 || mask < 0 || mask > 15)
        throw std::invalid_argument("invalid dimensions or mask");
    const size_t pixels = static_cast<size_t>(w) * h, size = 3 * pixels;
    std::vector<uint16_t> rgb(2 * size * batch);
    StructuralScratch s;
    std::array<std::array<double, 12>, 16> elapsed{};
    Values errors{};
    std::optional<ScoringAdapter> measured;
    std::vector<Values> solo(batch);
    if (cpuOnly && (device < 1 || device > 8))
        throw std::invalid_argument("Use 1 to 8 CPU workers");
    std::array<double, 16> cpuSeconds{};
    if (cpuOnly)
        fprintf(stderr, "CPU %s, %d workers\n", structural_target(), device);
    for (int block = 0; block <= n; ++block) {
        for (size_t pos = 0; pos < rgb.size();) {
            const size_t count = std::min<size_t>(rgb.size() - pos, 65536);
            if (fread(rgb.data() + pos, 2, count, stdin) != count)
                throw std::runtime_error("short input");
            pos += count;
        }
        if (cpuOnly || strict)
            printf("input %d %llx\n", block, static_cast<unsigned long long>(digest(rgb)));
        const std::vector<int> masks = mask ? std::vector<int>{mask} : std::vector<int>{1, 2, 4, 8, 7, 15};
        for (int k : masks) {
            StructuralOptions o{bool(k & 8), bool(k & 1), bool(k & 2), bool(k & 4), 12, 9, 9};
            std::vector<Values> reference(batch), ans(batch);
            std::vector<int> variants{0, 1, 3};
            if (cpuOnly) {
                variants.clear();
                std::latch ready(device), startGate(1), finish(device);
                std::atomic<int> next{0};
                std::vector<std::thread> workers;
                std::vector<std::exception_ptr> failures(device);
                std::vector<StructuralScratch> scratch(device);
                try {
                    for (int j = 0; j < device; ++j)
                        workers.emplace_back([&, j] {
                            try {
                                structural_scores(o, rgb.data(), rgb.data() + size, w, h, scratch[j]);
                            } catch (...) {
                                failures[j] = std::current_exception();
                            }
                            ready.count_down();
                            startGate.wait();
                            try {
                                if (!failures[j])
                                    for (int i = next++; i < batch; i = next++) {
                                        const auto* a = rgb.data() + 2 * size * i;
                                        ans[i] = values(structural_scores(o, a, a + size, w, h, scratch[j]));
                                    }
                            } catch (...) {
                                failures[j] = std::current_exception();
                            }
                            finish.count_down();
                        });
                } catch (...) {
                    next.store(batch);
                    startGate.count_down();
                    for (auto& worker : workers)
                        worker.join();
                    throw;
                }
                ready.wait();
                const auto ticks = processTime();
                const auto begin = std::chrono::steady_clock::now();
                startGate.count_down();
                finish.wait();
                const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count();
                const double cpuTime = processTime() - ticks;
                for (auto& worker : workers)
                    worker.join();
                for (auto e : failures)
                    if (e)
                        std::rethrow_exception(e);
                const auto& mem = scratch.front();
                if (block) {
                    elapsed[k][0] += dt;
                    cpuSeconds[k] += cpuTime;
                }
                printf("CPU block %d mask %d %.9f s %.9f clock scratch %zu hash %llx\n", block, k, dt, cpuTime,
                       8 * mem.rows.capacity() + 4 * (mem.a.capacity() + mem.b.capacity()),
                       static_cast<unsigned long long>(digest(ans)));
                fflush(stdout);
            }
            if (upload || pipeline)
                variants = {0, pipeline ? 5 : 4};
            if (selected)
                variants = {3, 6};
            if (overlap)
                variants = {6, 7, 8};
            if (kernels)
                variants = {6, 11};
            if (block % 2)
                std::reverse(variants.begin(), variants.end());
            bool first = true;
            for (int variant : variants) {
                if (!(k & 1) && variant == 1)
                    continue;
                using Mode = StructuralUpload;
                const auto mode = variant == 8   ? Mode::wide
                                  : variant == 7 ? Mode::overlap
                                  : variant >= 6 ? Mode::automatic
                                  : variant == 5 ? Mode::pipeline
                                  : variant == 4 ? Mode::concurrent
                                  : variant == 0 ? Mode::direct
                                                 : Mode::staged;
                const auto setup = std::chrono::steady_clock::now();
                StructuralGpu gpu(device, w, h, o, mode, variant == 3,
                                  kernels && variant == 6 ? StructuralKernel::reference : StructuralKernel::automatic);
                if (kernels)
                    printf("init %d %.6f ms\n", variant,
                           std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - setup).count());
                if (strict) {
                    if (!measured) measured = gpu.adapter();
                    if (*measured != gpu.adapter() || (measured->duplicate_name && measured->uuid.empty()))
                        throw std::runtime_error("Ambiguous or changing Vulkan adapter");
                }
                if (block == 0)
                    fprintf(stderr, "%s mask %d variant %d\n", gpu.name().c_str(), k, variant);
                gpu.score(rgb.data(), rgb.data() + size);
                if (pipeline || selected || overlap || kernels)
                    gpu.score(rgb.data(), rgb.data() + size);
                int done = 0;
                const auto cpuStart = processTime();
                const auto start = std::chrono::steady_clock::now();
                for (int i = 0; i < batch; ++i) {
                    const auto a = rgb.data() + 2 * size * i;
                    if (auto v = gpu.push(a, a + size))
                        ans.at(done++) = values(*v);
                }
                if (auto v = gpu.drain())
                    ans.at(done++) = values(*v);
                if (done != batch)
                    throw std::runtime_error("Lost frame pair");
                const auto dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
                if (block)
                    elapsed[k][variant] += dt;
                if (kernels || strict)
                    printf("CPU %d %d %d %.9f\n", block, k, variant, processTime() - cpuStart);
                if (strict)
                    printf("scores %d %d %d %llx\n", block, k, variant,
                           static_cast<unsigned long long>(digest(ans)));
                if (first) {
                    reference = ans;
                    first = false;
                } else if (ans != reference)
                    throw std::runtime_error("GPU variants differ");
                printf("block %d mask %d variant %d %.9f s\n", block, k, variant, dt);
                fflush(stdout);
            }
            for (int i = 0; i < batch; ++i) {
                for (int bit = 0; bit < 4; ++bit)
                    if (k & (1 << bit)) {
                        if (k == (1 << bit))
                            solo[i][bit] = ans[i][bit];
                        else if (!mask && solo[i][bit] != ans[i][bit])
                            throw std::runtime_error("GPU shared score mismatch");
                    }
                if (!cpuOnly && (k == 15 || mask)) {
                    const auto a = rgb.data() + 2 * size * i;
                    const auto cpu = values(structural_scores(o, a, a + size, w, h, s));
                    for (int bit = 0; bit < 4; ++bit) {
                        if (!(k & (1 << bit)) || cpu[bit] == ans[i][bit])
                            continue;  // Includes matching infinities for perfect pairs.
                        const double delta = std::abs(cpu[bit] - ans[i][bit]);
                        if (!std::isfinite(delta))
                            throw std::runtime_error("Non-finite score discrepancy");
                        errors[bit] = std::max(errors[bit], delta);
                    }
                }
            }
        }
    }
    for (int k = 1; k < 16; ++k)
        for (int v = 0; v < 12; ++v)
            if (elapsed[k][v] > 0)
                printf("mask %d variant %d %.3f FPS\n", k, v, n * batch / elapsed[k][v]);
    if (cpuOnly) {
        for (int k = 1; k < 16; k++)
            if (cpuSeconds[k] > 0)
                printf("mask %d clock %.9f\n", k, cpuSeconds[k]);
        if (strict) printf("strict complete\n");
        return 0;
    }
    printf("max errors PSNR %.9g SSIM %.9g MS %.9g Three %.9g\n", errors[0], errors[1], errors[2], errors[3]);
    if (strict) {
        constexpr Values limits{1e-5, 1e-6, 1e-6, 1e-6};
        for (size_t bit = 0; bit < limits.size(); ++bit)
            if (errors[bit] > limits[bit])
                throw std::runtime_error("CPU/GPU error exceeds tolerance");
    }
    if (strict) printf("strict complete\n");
    return 0;
} catch (const std::exception& e) {
    fprintf(stderr, "%s\n", e.what());
    return 2;
}
