// Developer benchmark. Feed matched RGB48 pairs (reference then test)
// on stdin. Measure upload through synchronized reduction, no decoding.
#include "vml/structural_gpu.h"
#include "vml/process_start.h"
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <vector>
#ifdef _WIN32
#include <io.h>
#include <fcntl.h>
#endif
using namespace vml;
using Values = std::array<double, 4>;
Values values(StructuralScores v) { return {v.psnr, v.ssim, v.multi, v.three}; }
int main(int argc, char** argv) try {
#ifdef _WIN32
    _setmode(_fileno(stdin), _O_BINARY);
#endif
    prepare_process_environment();
    const bool upload = argc == 8 && std::string(argv[7]) == "--upload";
    const bool pipeline = argc == 8 && std::string(argv[7]) == "--pipeline";
    const bool selected = argc == 8 && std::string(argv[7]) == "--selected";
    const bool overlap = argc == 8 && std::string(argv[7]) == "--overlap";
    if (argc != 7 && !upload && !pipeline && !selected && !overlap)
        throw std::invalid_argument(
            "device width height pairs_per_batch timed_batches mask (0 for all) [--upload|--pipeline|--selected|--overlap]");
    const int device = std::stoi(argv[1]), w = std::stoi(argv[2]), h = std::stoi(argv[3]), batch = std::stoi(argv[4]),
              n = std::stoi(argv[5]), mask = std::stoi(argv[6]);
    if (w < 176 || h < 176 || w > 8192 || h > 8192 || batch < 1 || batch > 64 || n < 0 || mask < 0 || mask > 15)
        throw std::invalid_argument("invalid dimensions or mask");
    const size_t pixels = static_cast<size_t>(w) * h, size = 3 * pixels;
    std::vector<uint16_t> rgb(2 * size * batch);
    StructuralScratch s;
    std::array<std::array<double, 9>, 16> elapsed{};
    Values errors{};
    std::vector<Values> solo(batch);
    for (int block = 0; block <= n; ++block) {
        for (size_t pos = 0; pos < rgb.size();) {
            const size_t count = std::min<size_t>(rgb.size() - pos, 65536);
            if (fread(rgb.data() + pos, 2, count, stdin) != count)
                throw std::runtime_error("short input");
            pos += count;
        }
        const std::vector<int> masks = mask ? std::vector<int>{mask} : std::vector<int>{1, 2, 4, 8, 7, 15};
        for (int k : masks) {
            StructuralOptions o{bool(k & 8), bool(k & 1), bool(k & 2), bool(k & 4), 12, 9, 9};
            std::vector<Values> reference(batch), ans(batch);
            std::vector<int> variants{0, 1, 3};
            if (upload || pipeline)
                variants = {0, pipeline ? 5 : 4};
            if (selected)
                variants = {3, 6};
            if (overlap)
                variants = {6, 7, 8};
            if (block % 2)
                std::reverse(variants.begin(), variants.end());
            bool first = true;
            for (int variant : variants) {
                if (!(k & 1) && variant == 1)
                    continue;
                using Mode = StructuralUpload;
                const auto mode = variant == 8   ? Mode::wide
                                  : variant == 7 ? Mode::overlap
                                  : variant == 6 ? Mode::automatic
                                  : variant == 5 ? Mode::pipeline
                                  : variant == 4 ? Mode::concurrent
                                  : variant == 0 ? Mode::direct
                                                 : Mode::staged;
                StructuralGpu gpu(device, w, h, o, mode, variant == 3);
                if (block == 0)
                    fprintf(stderr, "%s mask %d variant %d\n", gpu.name().c_str(), k, variant);
                gpu.score(rgb.data(), rgb.data() + size);
                if (pipeline || selected || overlap)
                    gpu.score(rgb.data(), rgb.data() + size);
                int done = 0;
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
                if (k == 15 || mask) {
                    const auto a = rgb.data() + 2 * size * i;
                    const auto cpu = values(structural_scores(o, a, a + size, w, h, s));
                    for (int bit = 0; bit < 4; bit++)
                        errors[bit] = std::max(errors[bit], std::abs(cpu[bit] - ans[i][bit]));
                }
            }
        }
    }
    for (int k = 1; k < 16; ++k)
        for (int v = 0; v < 9; ++v)
            if (elapsed[k][v] > 0)
                printf("mask %d variant %d %.3f FPS\n", k, v, n * batch / elapsed[k][v]);
    printf("max errors PSNR %.9g SSIM %.9g MS %.9g Three %.9g\n", errors[0], errors[1], errors[2], errors[3]);
    return 0;
} catch (const std::exception& e) {
    fprintf(stderr, "%s\n", e.what());
    return 2;
}
