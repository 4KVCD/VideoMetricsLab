// Compiled once for each supported instruction set. The C++ loops own
// frame bounds, scalar tails and the exact order of the double sums.
using Size = std::size_t;
using structural::Tables;
using structural::Weights;
#if VML_WIDTH
using F = float __attribute__((vector_size(VML_WIDTH)));
using I = int __attribute__((vector_size(VML_WIDTH)));
using D = double __attribute__((vector_size(VML_WIDTH)));
using Half = float __attribute__((vector_size(VML_WIDTH / 2)));
inline D promote(Half a) { return __builtin_convertvector(a, D); }
#else
using F = float;
using Half = float;
using D = double;
inline D promote(Half a) { return a; }
#endif
constexpr Size floats = sizeof(F) / 4, doubles = sizeof(D) / 8;
template <class V, class T>
inline V load(const T* p) {
    V v;
    std::memcpy(&v, p, sizeof(v));
    return v;
}
template <class V, class T>
inline void store(V v, T* p) {
    std::memcpy(p, &v, sizeof(v));
}

#if VML_WIDTH
__attribute__((always_inline)) inline F lookup(const auto& table, I index, int offset = 0) {
    const float* p = table.data() + offset;
    F v;
#if VML_WIDTH == 64
    __asm__("kxnorw %%k1, %%k1, %%k1\n\tvgatherdps (%1,%2,4), %0%{%%k1%}"
            : "=&v"(v)
            : "r"(p), "v"(index), "m"(table)
            : "k1");
#elif VML_WIDTH == 32
    I mask;
    __asm__("vpcmpeqd %1,%1,%1\n\tvgatherdps %1,(%2,%3,4),%0" : "=&x"(v), "=&x"(mask) : "r"(p), "x"(index), "m"(table));
#else
    v = F{p[index[0]], p[index[1]], p[index[2]], p[index[3]]};
#endif
    return v;
}
__attribute__((always_inline)) inline F channels(I ri, I gi, I bi, const Tables* lut, float red, float blue) {
    const auto channel = [&](I index) { return lut ? lookup(lut->pq, index) : __builtin_convertvector(index, F); };
    const F g = channel(gi);
    const F y = g + (channel(ri) - g) * red + (channel(bi) - g) * blue;
    if (!lut)
        return y * (255.f / 65535);
    const I bits = __builtin_bit_cast(I, y > .005f ? y : F{} + .005f);
    const I index = (bits >> 13) - Tables::base;
    const F part = __builtin_convertvector(bits & 8191, F) * (1.f / 8192);
#if VML_WIDTH == 16 && defined(__aarch64__)
    const auto* pu = lut->pu.data();
    // Read both knots for each pixel, then unzip low and high endpoints.
    F low, high;
    __asm__(
        "ldr d0,[%2]\n\tld1 {v0.d}[1],[%3]\n\tldr d1,[%4]\n\tld1 {v1.d}[1],[%5]\n\t"
        "uzp1 %0.4s,v0.4s,v1.4s\n\tuzp2 %1.4s,v0.4s,v1.4s"
        : "=w"(low), "=w"(high)
        : "r"(pu + index[0]), "r"(pu + index[1]), "r"(pu + index[2]), "r"(pu + index[3]), "m"(lut->pu)
        : "v0", "v1");
#else
    const F low = lookup(lut->pu, index), high = lookup(lut->pu, index, 1);
#endif
    return y > .005f ? low + (high - low) * part : F{};
}
__attribute__((always_inline)) inline F luminance(const std::uint8_t* rgb, const Tables* lut, float red, float blue) {
    I ri, gi, bi;
#if VML_WIDTH == 64
    // Select the low word of each gather index directly from two registers.
    // The final 32 bytes need no padding at the end of a decoder buffer.
    I a = load<I>(rgb);
    using Short = int __attribute__((vector_size(32)));
    I b{};
    std::memcpy(&b, rgb + 64, sizeof(Short));
    const auto split = [&](int channel) {
        I pos = I{0, 3, 6, 9, 12, 15, 18, 21, 24, 27, 30, 33, 36, 39, 42, 45} + channel;
        __asm__("vpermi2w %2,%1,%0" : "+v"(pos) : "v"(a), "v"(b));
        return pos & 65535;
    };
    ri = split(0);
    gi = split(1);
    bi = split(2);
#elif VML_WIDTH == 32
    // Each half uses two overlapping 16-byte reads for four RGB pixels.
    // Shuffle directly into zero-extended 32-bit lookup indices.
    const auto pair = [&](int at) {
        I out;
        __asm__("vmovdqu %1,%x0\n\tvinserti128 $1,%2,%0,%0"
                : "=&x"(out)
                : "m"(*(const unsigned char(*)[16])(rgb + at)), "m"(*(const unsigned char(*)[16])(rgb + at + 24)));
        return out;
    };
    const I a = pair(0), b = pair(8);
    const auto split = [&](int ch) {
        const int delta = ch * 514 + 0x100 - 65536;
        I left = I{0, 0x606, 0, 0, 0, 0x606, 0, 0} + delta;
        I right = I{0, 0, 0x404, 0xa0a, 0, 0, 0x404, 0xa0a} + delta;
        I out, tmp;
        __asm__("vpshufb %4,%2,%0\n\tvpshufb %5,%3,%1\n\tvpblendd $204,%1,%0,%0"
                : "=&x"(out), "=&x"(tmp)
                : "x"(a), "x"(b), "x"(left), "x"(right));
        return out;
    };
    ri = split(0);
    gi = split(1);
    bi = split(2);
#elif defined(__x86_64__)
    // SSE2 has neither gather nor a byte shuffle. The four source
    // pixels can still share the luminance arithmetic and window pass.
    std::uint16_t lanes[12];
    std::memcpy(lanes, rgb, sizeof(lanes));
    ri = I{lanes[0], lanes[3], lanes[6], lanes[9]};
    gi = I{lanes[1], lanes[4], lanes[7], lanes[10]};
    bi = I{lanes[2], lanes[5], lanes[8], lanes[11]};
#else
    // AArch64 LD3 splits four interleaved pixels in a single load.
    __asm__(
        "ld3 {v0.4h, v1.4h, v2.4h}, [%3]\n\t"
        "ushll %0.4s,v0.4h,#0\n\tushll %1.4s,v1.4h,#0\n\tushll %2.4s,v2.4h,#0"
        : "=w"(ri), "=w"(gi), "=w"(bi)
        : "r"(rgb), "m"(*(const unsigned char(*)[24])rgb)
        : "v0", "v1", "v2");
#endif
    return channels(ri, gi, bi, lut, red, blue);
}
#else
inline float luminance(const std::uint8_t* rgb, const Tables* lut, float red, float blue) {
    std::uint16_t v[3];
    std::memcpy(v, rgb, 6);
    const auto channel = [&](int i) { return lut ? lut->pq[v[i]] : static_cast<float>(v[i]); };
    const float g = channel(1), y = g + (channel(0) - g) * red + (channel(2) - g) * blue;
    if (!lut)
        return y * (255.f / 65535);
    if (y <= .005f)
        return 0;
    const auto bits = std::bit_cast<unsigned>(y);
    const auto i = (bits >> 13) - Tables::base;
    return lut->pu[i] + (lut->pu[i + 1] - lut->pu[i]) * (static_cast<float>(bits & 8191) * (1.f / 8192));
}
#endif

inline void convert(const std::uint8_t* input, float* out, Size count, const Tables* lut, Weights c) {
    Size i = 0;
#if defined(__clang__)
#pragma clang loop unroll_count(3)
#endif
    for (; i + floats <= count; i += floats)
        store(luminance(input + 6 * i, lut, c.red, c.blue), out + i);
    for (; i < count; ++i)
        out[i] = scalar::luminance(input + 6 * i, lut, c.red, c.blue);
}
// Match the shader's chroma siting, fixed-point rounding and RGB clipping.
// One chroma vector supplies two adjacent pixel vectors. Only the resulting
// luminance rows survive this loop, even for PQ.
template <class Sample>
void native_row(const StructuralYuv& picture, Size row, Size width, Size height, float* out, const Tables* lut,
                Weights c) {
    const auto coeff = structural::coefficients(picture.matrix, picture.full);
    const auto get = [&](int plane, Size y) {
        return picture.data[plane] + static_cast<std::ptrdiff_t>(y) * picture.pitch[plane];
    };
    const auto* luma = get(0, row);
    int first = static_cast<int>((row + 1) / 2) - 2;
    const std::uint8_t *u[4], *v[4];
    for (int j = 0; j < 4; ++j) {
        Size y = static_cast<Size>(std::clamp(first + j, 0, static_cast<int>(height / 2) - 1));
        u[j] = get(1, y);
        v[j] = get(2, y);
    }
    std::array<int, 4> taps = row % 2 ? std::array{-346, 3572, 985, -115} : std::array{-115, 985, 3572, -346};
    if (row == 0)
        taps = {0, 0, 4432, -336};
    if (row == 2)
        taps = {0, 959, 3473, -336};
    constexpr int shift = sizeof(Sample) == 1 ? 3 : 5;
    const int gain = picture.full ? 8192 : 9539;
    const int bias = 8192 - 536870912 - (picture.full ? 0 : 8192 * 9539);
    Size x = 0;
#if VML_WIDTH
    using Bytes = std::uint8_t __attribute__((vector_size(VML_WIDTH / 4)));
    using Words = std::uint16_t __attribute__((vector_size(VML_WIDTH / 2)));
    using Samples = std::conditional_t<sizeof(Sample) == 1, Bytes, Words>;
    const auto read = [](const std::uint8_t* p, Size i) {
        return __builtin_convertvector(load<Samples>(p + i * sizeof(Sample)), I);
    };
    for (; x + 2 * floats <= width; x += 2 * floats) {
        const auto filter = [&](const auto& p) {
            I sum{};
            for (int j = 0; j < 4; ++j)
                sum += read(p[j], x / 2) * taps[j];
            return (sum >> shift) - 65536;
        };
        I cb = filter(u), cr = filter(v);
        I r = cr * coeff[0], g = cb * coeff[2] + cr * coeff[3], b = cb * coeff[1];
        const auto pixel = [&](auto half) {
            const Size at = x + half.value * floats;
            const I y = (read(luma, at) << (12 - shift)) * gain + bias;
            const auto clip = [&](I z) {
                const auto repeat = [&]<Size... k>(std::index_sequence<k...>) {
                    return __builtin_shufflevector(z, z, (half.value * floats / 2 + k / 2)...);
                };
                I t = ((y + repeat(std::make_index_sequence<floats>{})) >> 14) + 32768;
                return t < 0 ? I{} : (t > 65535 ? I{} + 65535 : t);
            };
            store(channels(clip(r), clip(g), clip(b), lut, c.red, c.blue), out + at);
        };
        pixel(std::integral_constant<Size, 0>{});
        pixel(std::integral_constant<Size, 1>{});
    }
#endif
    for (; x < width; ++x) {
        const auto filter = [&](const auto& p) {
            int sum = 0;
            for (int j = 0; j < 4; ++j)
                sum += load<Sample>(p[j] + x / 2 * sizeof(Sample)) * taps[j];
            return (sum >> shift) - 65536;
        };
        const int cb = filter(u), cr = filter(v);
        const int y = (load<Sample>(luma + x * sizeof(Sample)) << (12 - shift)) * gain + bias;
        const auto clip = [&](int z) {
            return static_cast<std::uint16_t>(std::clamp(((y + z) >> 14) + 32768, 0, 65535));
        };
        const std::uint16_t rgb[] = {clip(cr * coeff[0]), clip(cb * coeff[2] + cr * coeff[3]), clip(cb * coeff[1])};
        out[x] = scalar::luminance(reinterpret_cast<const std::uint8_t*>(rgb), lut, c.red, c.blue);
    }
}

// 3-SSIM uses nonlinear luma. Normalize nominal black/white directly,
// without introducing RGB clipping or reading any chroma samples.
template <class T>
void luma_row(const StructuralYuv& f, Size row, Size w, float* out) {
    const auto* p = f.data[0] + static_cast<std::ptrdiff_t>(row) * f.pitch[0];
    const float black = f.full ? 0.f : f.wide ? 64.f : 16.f;
    const float gain = 255.f / (f.gray16 ? 65535.f : f.full ? (f.wide ? 1023.f : 255.f) : (f.wide ? 876.f : 219.f));
    Size i = 0;
#if VML_WIDTH
    using Bytes = std::uint8_t __attribute__((vector_size(VML_WIDTH / 4)));
    using Words = std::uint16_t __attribute__((vector_size(VML_WIDTH / 2)));
    using Samples = std::conditional_t<sizeof(T) == 1, Bytes, Words>;
    for (; i + floats <= w; i += floats) {
        F y = __builtin_convertvector(load<Samples>(p + i * sizeof(T)), F);
        y = (y - black) * gain;
        store(y < 0.f ? F{} : (y > 255.f ? F{} + 255.f : y), out + i);
    }
#endif
    for (; i < w; ++i)
        out[i] = std::clamp((load<T>(p + i * sizeof(T)) - black) * gain, 0.f, 255.f);
}

void read_row(const std::uint8_t* rgb, const StructuralYuv* planes, Size row, Size w, Size h, float* out,
              const Tables* lut, Weights c) {
    if (!planes)
        convert(rgb + 6 * row * w, out, w, lut, c);
    else if (!lut) {
        if (planes->wide)
            luma_row<std::uint16_t>(*planes, row, w, out);
        else
            luma_row<std::uint8_t>(*planes, row, w, out);
    } else if (planes->wide)
        native_row<std::uint16_t>(*planes, row, w, h, out, lut, c);
    else
        native_row<std::uint8_t>(*planes, row, w, h, out, lut, c);
}

inline double add(double total, D v, Size n) {
    double lanes[doubles];
    store(v, lanes);
    if (n == doubles) {
        for (double x : lanes)
            total += x;
    } else
        for (Size i = 0; i < n; ++i)
            total += lanes[i];
    return total;
}
inline D square(D v) {
#if VML_WIDTH == 16 && defined(__aarch64__)
    __asm__("fmul %0.2d,%0.2d,%0.2d" : "+w"(v));
#elif VML_WIDTH == 16
    __asm__("mulpd %0,%0" : "+x"(v));
#elif VML_WIDTH
    __asm__("vmulpd %0,%0,%0" : "+v"(v));
#else
    v *= v;
#endif
    return v;
}
double psnr_only(const std::uint8_t* a, const std::uint8_t* b, Size count, const Tables& tables, Weights c) {
    Size i = 0;
    double error = 0;
#if VML_WIDTH
    for (; i + floats <= count; i += floats) {
        const F l = luminance(a + 6 * i, &tables, c.red, c.blue), r = luminance(b + 6 * i, &tables, c.red, c.blue);
        Half x[2], y[2];
        store(l, x);
        store(r, y);
        for (int j = 0; j < 2; ++j)
            error = add(error, square(promote(x[j]) - promote(y[j])), doubles);
    }
#endif
    for (; i < count; ++i) {
        const double l = scalar::luminance(a + 6 * i, &tables, c.red, c.blue);
        const double r = scalar::luminance(b + 6 * i, &tables, c.red, c.blue);
        error += (l - r) * (l - r);
    }
    return error;
}

template <class V>
inline V sobel(const float* top, const float* center, const float* bottom) {
    const auto diag1 = load<V>(bottom + 1) - load<V>(top - 1);
    const auto diag2 = load<V>(top + 1) - load<V>(bottom - 1);
    const auto dx = load<V>(center + 1) - load<V>(center - 1);
    const auto dy = load<V>(bottom) - load<V>(top);
    const auto gx = diag1 + diag2 + (dx + dx), gy = diag1 - diag2 + (dy + dy);
    return gx * gx + gy * gy;
}
float max_gradient(const std::uint8_t* rgb, const StructuralYuv* planes, Weights weights, float* image, Size w,
                   Size h) {
    F peak{};
    for (Size y = 0; y < h; ++y) {
        read_row(rgb, planes, y, w, h, image + (y % 3) * w, nullptr, weights);
        if (y < 2)
            continue;
        const auto* top = image + ((y - 2) % 3) * w;
        const auto* middle = image + ((y - 1) % 3) * w;
        const auto* bottom = image + (y % 3) * w;
        for (Size x = 1; x + 1 < w; x += floats) {
            auto v = sobel<F>(top + x, middle + x, bottom + x);
#if VML_WIDTH
            if (x + floats >= w)
                for (Size j = w - 1 - x; j < floats; j++)
                    v[j] = 0;
#endif
            peak = v > peak ? v : peak;
        }
    }
    float values[floats];
    store(peak, values);
    return *std::max_element(values, values + floats);
}
// Symmetric 11-tap convolution. Keep the taps in order, with separate
// multiply and add instructions for identical rounding on all CPUs.
template <class Load>
inline D gaussian(Load read) {
    D sum = .26601172486179436 * read(5);
    constexpr double weight[] = {.00102838008447911, .007598758135239184, .03600077212843083, .10936068950970002,
                                 .2130055377112537};
#if defined(__clang__)
#pragma clang loop unroll(full)
#elif defined(__GNUC__)
#pragma GCC unroll 5
#endif
    for (int i = 0; i < 5; i++) {
#if VML_WIDTH == 16 && defined(__aarch64__)
        D tmp;
        __asm__("fadd %1.2d,%2.2d,%3.2d\n\tfmul %1.2d,%1.2d,%4.2d\n\tfadd %0.2d,%0.2d,%1.2d"
                : "+w"(sum), "=&w"(tmp)
                : "w"(read(i)), "w"(read(10 - i)), "w"(D{} + weight[i]));
#elif VML_WIDTH == 16
        auto pair = read(i);
        __asm__("addpd %1,%0" : "+x"(pair) : "x"(read(10 - i)));
        __asm__("mulpd %1,%0" : "+x"(pair) : "x"(D{} + weight[i]));
        __asm__("addpd %1,%0" : "+x"(sum) : "x"(pair));
#elif VML_WIDTH
        D pair;
        __asm__("vaddpd %2,%1,%0" : "=v"(pair) : "v"(read(i)), "v"(read(10 - i)));
        D weighted;
        __asm__("vmulpd %2,%1,%0" : "=v"(weighted) : "v"(pair), "v"(D{} + weight[i]));
        __asm__("vaddpd %2,%1,%0" : "=v"(sum) : "v"(sum), "v"(weighted));
#else
        sum += weight[i] * (read(i) + read(10 - i));
#endif
    }
    return sum;
}
// Keep horizontal taps in memory operands. Issue the five
// independent pair sums before the dependent reduction.
inline D horizontal(const double* row) {
#if VML_WIDTH == 32 || VML_WIDTH == 64
    D sum, a, b, c, d, e;
    __asm__(
        "vmovupd 0(%6),%1\n\tvmovupd 8(%6),%2\n\tvmovupd 16(%6),%3\n\t"
        "vmovupd 24(%6),%4\n\tvmovupd 32(%6),%5\n\tvmovupd 40(%6),%0\n\t"
        "vaddpd 80(%6),%1,%1\n\tvaddpd 72(%6),%2,%2\n\tvaddpd 64(%6),%3,%3\n\t"
        "vaddpd 56(%6),%4,%4\n\tvaddpd 48(%6),%5,%5"
        : "=&v"(sum), "=&v"(a), "=&v"(b), "=&v"(c), "=&v"(d), "=&v"(e)
        : "r"(row), "m"(*(const double(*)[10 + doubles]) row));
    return (
        ((((sum * .26601172486179436 + a * .00102838008447911) + b * .007598758135239184) + c * .03600077212843083) +
         d * .10936068950970002) +
        e * .2130055377112537);
#else
    return gaussian([&](int j) { return load<D>(row + j); });
#endif
}
struct Means {
    double ssim, cs;
};
// At the first HDR scale, convert directly into two alternating rows.
// A consumed pair of rows yields one row of the next level.
struct Input {
    const std::uint8_t *a, *b;
    const Tables* tables;
    Weights weights;
    double* error;
    int matrix, test_matrix;
    const StructuralYuv* planes;
};

void downsample(const float* top, const float* bottom, float* out, Size w) {
    for (Size x = 0; x < w / 2; ++x) {
        out[x] = ((top[2 * x] + top[2 * x + 1]) + (bottom[2 * x] + bottom[2 * x + 1])) * .25f;
    }
}

constexpr Size strip = structural_strip_rows;  // multiple of the 16-row decimation period
Size row_stride(Size width) { return (width + 7) / 8 * 8 + 8; }
struct Scale {
    Size offset = 0, height = strip;
    double sum = 0, cs = 0;
    Means mean{};
};
template <bool three, bool full, bool first>
Means windows(StructuralScratch& scratch, Size w, Size h, const Input& input, bool reduce, Scale& scale, Size begin) {
    constexpr Size lanes = doubles;
    // Stagger row starts across cache sets even for power-of-two widths.
    const Size stride = row_stride(w);
    auto* rows = scratch.rows.data() + scale.offset;
    float* a = scratch.a.data();
    float* b = scratch.b.data();
    const Size offset = reduce ? (w / 2) * (strip / 2) : 0;
    // Find the reference peak with three rows. Reconvert during the
    // window scan, keeping eight rows for the delayed Sobel centers.
    const float peak = three ? max_gradient(input.a, input.planes, Weights(input.matrix), a, w, h) : 0;
    const double range = three ? 255 : 256;
    const auto c1 = .0001 * range * range;
    const auto c2 = .0009 * range * range;
    double sums[3]{scale.sum}, contrast = scale.cs;
    Size counts[3]{};
    const Size end = three ? h : std::min(h, begin + scale.height);
    for (Size y = begin; y < end; ++y) {
        double* row = rows + (y % 12) * 4 * stride;
        const Size atRow = first ? offset + (y % 2) * w : three ? (y % 8) * w : (y - begin) * w;
        float* pa = a + atRow;
        float* pb = b + atRow;
        if constexpr (three) {
            read_row(input.a, input.planes, y, w, h, pa, nullptr, Weights(input.matrix));
            read_row(input.b, input.planes ? input.planes + 1 : nullptr, y, w, h, pb, nullptr,
                     Weights(input.test_matrix));
        } else if constexpr (first) {
            read_row(input.a, input.planes, y, w, h, pa, input.tables, input.weights);
            read_row(input.b, input.planes ? input.planes + 1 : nullptr, y, w, h, pb, input.tables, input.weights);
        }
        const auto moments = [&](bool psnr) {
            double total = psnr ? *input.error : 0;
            for (Size x = 0; x < w; x += lanes) {
                const auto l = promote(load<Half>(pa + x));
                const auto r = promote(load<Half>(pb + x));
                store(l, row + x);
                store(r, row + stride + x);
                store(l * l + r * r, row + 2 * stride + x);
                store(l * r, row + 3 * stride + x);
                if (psnr)
                    total = add(total, (l - r) * (l - r), std::min(lanes, w - x));
            }
            if (psnr)
                *input.error = total;
        };
        if constexpr (first) {
            if (input.error)
                moments(true);
            else
                moments(false);
        } else {
            moments(false);
        }
        // The moment ring now owns the original data. Only three-region
        // classification needs to revisit pixels, and it never reduces.
        if (reduce && y % 2) {
            downsample(pa - w, pa, a + ((y - begin) / 2) * (w / 2), w);
            downsample(pb - w, pb, b + ((y - begin) / 2) * (w / 2), w);
        }
        if (y < 10 || (y % 2 == 0 && y + 1 < h))
            continue;
        // Adjacent vertical filters use ten of the same inputs. Finish
        // both before reusing the ring, then reduce in scanline order.
        const Size first_y = y - (y % 2);
        double* lines[12];
        for (Size i = 0; i < 12; ++i)
            lines[i] = rows + ((first_y - 10 + i) % 12) * 4 * stride;
        // Each output can replace its oldest input. The second filter
        // starts at line 1, so it never reads the overwritten line 0.
        for (Size i = 0; i < 4 * stride; i += lanes) {
            const auto v = [&](int j) { return load<D>(lines[j] + i); };
            store(gaussian(v), lines[0] + i);
            if (y != first_y)
                store(gaussian([&](int j) { return v(j + 1); }), lines[1] + i);
        }
        for (Size out = first_y; out <= y; ++out) {
            const double* temp = lines[out - first_y];
            for (Size x = 0; x < w - 10; x += lanes) {
                const auto moment = [&](Size k) { return horizontal(temp + k * stride + x); };
                const auto l = moment(0), r = moment(1);
                const auto m = l * l + r * r;
                const auto twice = 2.0 * l * r;
                const auto cs = (2.0 * moment(3) - twice + c2) / (moment(2) - m + c2);
                const Size n = std::min(lanes, w - 10 - x);
                if constexpr (!three) {
                    if (reduce)
                        contrast = add(contrast, cs, n);
                }
                if constexpr (full) {
                    const auto score = (twice + c1) / (m + c1) * cs;
                    if constexpr (three) {
                        const auto grad = [&](const float* base) {
                            const auto* p = base + x + 5;
                            return sobel<Half>(p + ((out - 6) % 8) * w, p + ((out - 5) % 8) * w,
                                               p + ((out - 4) % 8) * w);
                        };
                        const auto left = grad(a), right = grad(b);
                        const Half groups = ((left > right ? left : right) > peak * .0144f)
                                                ? Half{}
                                                : (left < peak * .0036f ? Half{} + 1.f : Half{} + 2.f);
                        double values[doubles];
                        float group[doubles];
                        store(score, values);
                        store(groups, group);
                        for (Size i = 0; i < n; ++i) {
                            const auto index = static_cast<unsigned>(group[i]);
                            sums[index] += values[i];
                            ++counts[index];
                        }
                    } else {
                        sums[0] = add(sums[0], score, n);
                    }
                }
            }
        }
    }
    if constexpr (!three) {
        const double size = static_cast<double>((w - 10) * (h - 10));
        scale.sum = sums[0];
        scale.cs = contrast;
        return {sums[0] / size, contrast / size};
    }
    double score = 0, weights = 0;
    for (int i = 0; i < 3; ++i) {
        if (!counts[i])
            continue;
        const double weight = i == 0 ? 2 : 1;
        score += weight * (sums[i] / static_cast<double>(counts[i]));
        weights += weight;
    }
    return {score / weights, contrast / static_cast<double>((w - 10) * (h - 10))};
}

StructuralScores score(const StructuralOptions& o, const std::uint8_t* a, const std::uint8_t* b, Size w, Size h,
                       StructuralScratch& s) {
    StructuralScores result;
    const Size count = w * h;
    const auto* tables = (o.psnr || o.ssim || o.multi) ? &structural::tables() : nullptr;
    double error = 0;
    std::array<StructuralYuv, 2> gray;
    if (o.gray16) {
        for (Size i = 0; i < 2; ++i) {
            gray[i].data[0] = i ? b : a;
            gray[i].pitch[0] = static_cast<std::ptrdiff_t>(2 * w);
            gray[i].gray16 = gray[i].wide = gray[i].full = true;
        }
    }
    const Input input{a,
                      b,
                      tables,
                      Weights(o.primaries),
                      o.psnr ? &error : nullptr,
                      o.matrix,
                      o.test_matrix ? o.test_matrix : o.matrix,
                      o.gray16 ? gray.data() : o.yuv ? o.yuv->data() : nullptr};
    Scale scales[5]{};
    if (o.three || o.ssim || o.multi) {
        Size space = 0;
        for (int i = 0; i < (o.multi ? 5 : 1); ++i) {
            scales[i].offset = space;
            scales[i].height = strip >> i;
            space += 48 * row_stride(w >> i);
        }
        s.rows.resize(space + 8);
        const Size size = std::max<Size>(o.three ? 8 * w : 0, (o.multi ? (w / 2) * (strip / 2) : 0) + 2 * w) + 16;
        s.a.resize(size);
        s.b.resize(size);
    }
    if (o.three) {
        result.three = windows<true, true, false>(s, w, h, input, false, scales[0], 0).ssim;
    }
    if (o.ssim || o.multi) {
        // Keep vertical history at each level. The current strip is reduced
        // in place, leaving the same row order as a full-frame pyramid.
        for (Size start = 0; start < h; start += strip) {
            scales[0].mean = o.ssim ? windows<false, true, true>(s, w, h, input, o.multi, scales[0], start)
                                    : windows<false, false, true>(s, w, h, input, true, scales[0], start);
            if (o.multi)
                for (int i = 1; i <= 4; ++i) {
                    auto& level = scales[i];
                    level.mean = i == 4
                                     ? windows<false, true, false>(s, w >> i, h >> i, input, false, level, start >> i)
                                     : windows<false, false, false>(s, w >> i, h >> i, input, true, level, start >> i);
                }
        }
        if (o.ssim)
            result.ssim = scales[0].mean.ssim;
        if (o.multi) {
            constexpr double powers[] = {.0448, .2856, .3001, .2363, .1333};
            result.multi = 1;
            for (int i = 0; i < 5; ++i) {
                const double term = i == 4 ? scales[i].mean.ssim : scales[i].mean.cs;
                result.multi *= std::pow(std::max(0., term), powers[i]);
            }
        }
    } else if (o.psnr && input.planes) {
        s.a.resize(w);
        s.b.resize(w);
        for (Size row = 0; row < h; ++row) {
            read_row(a, input.planes, row, w, h, s.a.data(), tables, input.weights);
            read_row(b, input.planes + 1, row, w, h, s.b.data(), tables, input.weights);
            for (Size x = 0; x < w; x += doubles) {
                D delta = promote(load<Half>(s.a.data() + x)) - promote(load<Half>(s.b.data() + x));
                error = add(error, square(delta), doubles);
            }
        }
    } else if (o.psnr)
        error = psnr_only(a, b, count, *tables, input.weights);
    if (o.psnr)
        result.psnr = error == 0 ? 120 : std::min(120., 10 * std::log10(65536. * static_cast<double>(count) / error));
    return result;
}
