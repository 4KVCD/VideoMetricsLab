// Random conversions through two builds of zimg: every sample of both must be the same. compare_conversions.sh
// builds both and runs it.
//
//     compare_conversions ORIGINAL.dylib PATCHED.dylib SEED COUNT
#include <dlfcn.h>
#include <zimg.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <random>
#include <type_traits>
#include <vector>

struct Library {
    decltype(&zimg_image_format_default) format;
    decltype(&zimg_graph_builder_params_default) params;
    decltype(&zimg_filter_graph_build) build;
    decltype(&zimg_filter_graph_get_tmp_size) scratch_size;
    decltype(&zimg_filter_graph_process) process;
    decltype(&zimg_filter_graph_free) free;

    explicit Library(const char* path) {
        void* handle = dlopen(path, RTLD_NOW | RTLD_LOCAL);
        const auto load = [&](auto& function, const char* name) {
            void* symbol = handle != nullptr ? dlsym(handle, name) : nullptr;
            function = reinterpret_cast<std::remove_reference_t<decltype(function)>>(symbol);
            if (function == nullptr) {
                std::fprintf(stderr, "%s: %s\n", path, dlerror());
                std::exit(2);
            }
        };
        load(format, "zimg_image_format_default");
        load(params, "zimg_graph_builder_params_default");
        load(build, "zimg_filter_graph_build");
        load(scratch_size, "zimg_filter_graph_get_tmp_size");
        load(process, "zimg_filter_graph_process");
        load(free, "zimg_filter_graph_free");
    }
};

constexpr std::size_t alignment = 64;

// A picture's three planes, each row's padding and 64 bytes before and after every plane filled like the rest.
struct Picture {
    const zimg_image_format format;
    std::vector<std::uint8_t> bytes;
    std::uint8_t* plane[3];
    std::ptrdiff_t stride[3];

    std::size_t sample() const {
        return format.pixel_type == ZIMG_PIXEL_BYTE ? 1 : format.pixel_type == ZIMG_PIXEL_FLOAT ? 4 : 2;
    }
    unsigned width(int i) const { return i != 0 ? format.width >> format.subsample_w : format.width; }
    unsigned height(int i) const { return i != 0 ? format.height >> format.subsample_h : format.height; }

    Picture(const zimg_image_format& of, std::uint8_t fill) : format(of) {
        std::size_t offset[3], size = alignment;
        for (int i = 0; i < 3; i++) {
            stride[i] = (width(i) * sample() + alignment - 1) / alignment * alignment;
            offset[i] = size;
            size += stride[i] * height(i) + alignment;
        }
        bytes.assign(size + alignment, fill);
        const auto start = reinterpret_cast<std::uintptr_t>(bytes.data());
        for (int i = 0; i < 3; i++) plane[i] = bytes.data() + (alignment - start % alignment) % alignment + offset[i];
    }
    Picture(const Picture&) = delete;

    bool operator==(const Picture& other) const {
        for (int i = 0; i < 3; i++) {
            for (unsigned y = 0; y < height(i); y++) {
                const std::ptrdiff_t row = y * stride[i];
                if (std::memcmp(plane[i] + row, other.plane[i] + row, width(i) * sample()) != 0) return false;
            }
        }
        return true;
    }
};

// Converts `from`; false where zimg fails or writes past its scratch memory, which starts out full of `fill`.
bool convert(const Library& zimg, const zimg_filter_graph* graph, const Picture& from, Picture& to, std::uint8_t fill) {
    std::size_t size = 0;
    zimg.scratch_size(graph, &size);
    void* scratch = nullptr;
    if (posix_memalign(&scratch, alignment, size + alignment)) std::abort();
    std::memset(scratch, fill, size + alignment);
    zimg_image_buffer_const source{ZIMG_API_VERSION, {}};
    zimg_image_buffer target{ZIMG_API_VERSION, {}};
    for (int i = 0; i < 3; i++) {
        source.plane[i] = {from.plane[i], from.stride[i], ZIMG_BUFFER_MAX};
        target.plane[i] = {to.plane[i], to.stride[i], ZIMG_BUFFER_MAX};
    }
    bool good = zimg.process(graph, &source, &target, scratch, nullptr, nullptr, nullptr, nullptr) == 0;
    const auto* end = static_cast<std::uint8_t*>(scratch) + size;
    good = good && std::all_of(end, end + alignment, [&](std::uint8_t byte) { return byte == fill; });
    std::free(scratch);
    return good;
}

int main(int count, char** arguments) {
    if (count != 5) return 2;
    const Library original(arguments[1]), patched(arguments[2]);
    std::mt19937 random(std::atoi(arguments[3]));
    const auto below = [&](int limit) { return static_cast<int>(random() % limit); };
    const auto one_of = [&]<typename T>(std::initializer_list<T> choices) {
        return choices.begin()[below(static_cast<int>(choices.size()))];
    };
    const auto any_format = [&](zimg_image_format& format) {
        original.format(&format, ZIMG_API_VERSION);
        format.matrix_coefficients = one_of({ZIMG_MATRIX_RGB, ZIMG_MATRIX_709, ZIMG_MATRIX_470BG,
                                             ZIMG_MATRIX_2020_NCL, ZIMG_MATRIX_ICTCP});
        format.transfer_characteristics = one_of({ZIMG_TRANSFER_709, ZIMG_TRANSFER_ST2084, ZIMG_TRANSFER_IEC_61966_2_1,
                                                  ZIMG_TRANSFER_ARIB_B67, ZIMG_TRANSFER_LINEAR});
        format.color_primaries = one_of({ZIMG_PRIMARIES_709, ZIMG_PRIMARIES_2020, ZIMG_PRIMARIES_ST432_1});
        const bool rgb = format.matrix_coefficients == ZIMG_MATRIX_RGB;
        format.color_family = rgb ? ZIMG_COLOR_RGB : ZIMG_COLOR_YUV;
        format.subsample_w = !rgb && below(4) != 0;
        format.subsample_h = format.subsample_w != 0 && below(4) != 0;
        format.pixel_type = one_of({ZIMG_PIXEL_WORD, ZIMG_PIXEL_WORD, ZIMG_PIXEL_WORD, ZIMG_PIXEL_BYTE,
                                    ZIMG_PIXEL_HALF, ZIMG_PIXEL_FLOAT});
        format.depth = format.pixel_type == ZIMG_PIXEL_WORD   ? 9 + below(8)
                       : format.pixel_type == ZIMG_PIXEL_BYTE ? 8
                       : format.pixel_type == ZIMG_PIXEL_HALF ? 16
                                                              : 32;
        format.pixel_range = one_of({ZIMG_RANGE_LIMITED, ZIMG_RANGE_LIMITED, ZIMG_RANGE_FULL});
        format.chroma_location = static_cast<zimg_chroma_location_e>(below(6));
    };
    long converted = 0, refused = 0, uncertain = 0, different = 0;
    for (long i = 0, wanted = std::atol(arguments[4]); i < wanted; i++) {
        zimg_image_format from, to;
        any_format(from);
        any_format(to);
        if (below(2) == 0) {  // HDR VMAF's: PQ, BT.2020 to ICtCp
            from.matrix_coefficients = ZIMG_MATRIX_2020_NCL;
            to.matrix_coefficients = ZIMG_MATRIX_ICTCP;
            from.color_family = to.color_family = ZIMG_COLOR_YUV;
            from.transfer_characteristics = to.transfer_characteristics = ZIMG_TRANSFER_ST2084;
            from.color_primaries = to.color_primaries = ZIMG_PRIMARIES_2020;
        }
        const auto even = [&](int widest) { return 2U * (1 + below(widest)); };
        const int widest = one_of({70, 70, 70, 400, 2200});
        from.width = even(widest);
        from.height = even(40);
        to.width = one_of({from.width, from.width, 2 * from.width, 2 * (from.width / 4 + 1), even(widest)});
        to.height = one_of({from.height, from.height, 2 * from.height, even(40)});
        // zimg's own filters read past a row this short.
        if (to.width < 16) continue;
        zimg_graph_builder_params params;
        original.params(&params, ZIMG_API_VERSION);
        for (zimg_resample_filter_e* filter : {&params.resample_filter, &params.resample_filter_uv}) {
            *filter = one_of({ZIMG_RESIZE_POINT, ZIMG_RESIZE_BILINEAR, ZIMG_RESIZE_BICUBIC, ZIMG_RESIZE_SPLINE16,
                              ZIMG_RESIZE_LANCZOS});
        }
        params.allow_approximate_gamma = below(5) != 0;
        zimg_filter_graph* graphs[] = {original.build(&from, &to, &params), patched.build(&from, &to, &params)};
        if (graphs[0] != nullptr && graphs[1] != nullptr) {
            // Noise of the whole range, of the top values only, or a ramp.
            Picture source(from, 0);
            const int kind = below(3);
            const auto noise = [&] { return static_cast<double>(random()) / std::mt19937::max(); };
            for (int p = 0; p < 3; p++) {
                for (unsigned y = 0; y < source.height(p); y++) {
                    for (unsigned x = 0; x < source.width(p); x++) {
                        const double value = kind == 2 ? (x + y) % 1024 / 1023.0 : kind == 1 ? 1 - noise() / 16 : noise();
                        std::uint8_t* at = source.plane[p] + y * source.stride[p] + x * source.sample();
                        if (from.pixel_type == ZIMG_PIXEL_FLOAT) {
                            const float real = static_cast<float>(value * 1.2 - 0.1);
                            std::memcpy(at, &real, sizeof(real));
                        } else if (from.pixel_type == ZIMG_PIXEL_HALF) {
                            const __fp16 real = static_cast<__fp16>(value * 1.2 - 0.1);
                            std::memcpy(at, &real, sizeof(real));
                        } else {
                            const auto code = static_cast<std::uint16_t>(value * ((1 << from.depth) - 1));
                            std::memcpy(at, &code, source.sample());
                        }
                    }
                }
            }
            Picture first(to, 0xA5), second(to, 0xA5), again(to, 0xA5);
            const bool good = convert(original, graphs[0], source, first, 0x5A) &&
                              convert(patched, graphs[1], source, second, 0x5A);
            converted++;
            if (!good || !(first == second)) {
                // Where the original reads memory it has not written, its own picture is not certain.
                if (good && convert(original, graphs[0], source, again, 0x7F) && !(first == again)) {
                    uncertain++;
                } else {
                    different++;
                    std::printf("seed %s, try %ld: %ux%u to %ux%u differs\n", arguments[3], i, from.width, from.height,
                                to.width, to.height);
                }
            }
        } else {
            refused++;
            different += (graphs[0] == nullptr) != (graphs[1] == nullptr);
        }
        for (int g = 0; g < 2; g++) (g == 0 ? original : patched).free(graphs[g]);
    }
    std::printf("%ld conversions, %ld refused by both, %ld where the original is not certain, %ld different\n", converted,
                refused, uncertain, different);
    return different != 0;
}
