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
__attribute__((always_inline)) inline F pu21_from_linear(F y, const Tables& lut) {
    const I bits = __builtin_bit_cast(I, y > .005f ? y : F{} + .005f);
    const I index = (bits >> 13) - Tables::base;
    const F part = __builtin_convertvector(bits & 8191, F) * (1.f / 8192);
#if VML_WIDTH == 16 && defined(__aarch64__)
    const auto* pu = lut.pu.data();
    // Read both knots for each pixel, then unzip low and high endpoints.
    F low, high;
    __asm__(
        "ldr d0,[%2]\n\tld1 {v0.d}[1],[%3]\n\tldr d1,[%4]\n\tld1 {v1.d}[1],[%5]\n\t"
        "uzp1 %0.4s,v0.4s,v1.4s\n\tuzp2 %1.4s,v0.4s,v1.4s"
        : "=w"(low), "=w"(high)
        : "r"(pu + index[0]), "r"(pu + index[1]), "r"(pu + index[2]), "r"(pu + index[3]), "m"(lut.pu)
        : "v0", "v1");
#else
    const F low = lookup(lut.pu, index), high = lookup(lut.pu, index, 1);
#endif
    return y > .005f ? low + (high - low) * part : F{};
}
__attribute__((always_inline)) inline F channels(I ri, I gi, I bi, const Tables* lut, float red, float blue) {
    const auto channel = [&](I index) { return lut ? lookup(lut->pq, index) : __builtin_convertvector(index, F); };
    const F g = channel(gi);
    const F y = g + (channel(ri) - g) * red + (channel(bi) - g) * blue;
    if (!lut)
        return y * (255.f / 65535);
    return pu21_from_linear(y, *lut);
}
__attribute__((always_inline)) inline F luminance(const std::uint8_t* rgb, const Tables* lut, float red, float blue) {
#if VML_WIDTH == 32
    if (lut) {
        // Read 16-bit RGB directly into PQ table lookups, skipping vector deinterleave and gathers.
        std::uint16_t p[24];
        std::memcpy(p, rgb, sizeof(p));
        const float* pq = lut->pq.data();
        const F r{pq[p[0]], pq[p[3]], pq[p[6]], pq[p[9]], pq[p[12]], pq[p[15]], pq[p[18]], pq[p[21]]};
        const F g{pq[p[1]], pq[p[4]], pq[p[7]], pq[p[10]], pq[p[13]], pq[p[16]], pq[p[19]], pq[p[22]]};
        const F b{pq[p[2]], pq[p[5]], pq[p[8]], pq[p[11]], pq[p[14]], pq[p[17]], pq[p[20]], pq[p[23]]};
        return pu21_from_linear(g + (r - g) * red + (b - g) * blue, *lut);
    }
#endif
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
#if VML_WIDTH
template <class Sample>
inline I read_samples(const std::uint8_t* p, Size i) {
    using Bytes = std::uint8_t __attribute__((vector_size(VML_WIDTH / 4)));
    using Words = std::uint16_t __attribute__((vector_size(VML_WIDTH / 2)));
    using Samples = std::conditional_t<sizeof(Sample) == 1, Bytes, Words>;
    return __builtin_convertvector(load<Samples>(p + i * sizeof(Sample)), I);
}
#endif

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
#if VML_WIDTH == 32
    const auto load_chroma = [](const std::uint8_t* p, Size i) -> __m128i {
        if constexpr (sizeof(Sample) == 1)
            return _mm_cvtepu8_epi16(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(p + i)));
        else
            return _mm_loadu_si128(reinterpret_cast<const __m128i*>(p + i * 2));
    };
    const __m256i t01 = _mm256_set1_epi32((static_cast<int>(static_cast<std::uint16_t>(taps[1])) << 16) |
                                          static_cast<int>(static_cast<std::uint16_t>(taps[0])));
    const __m256i t23 = _mm256_set1_epi32((static_cast<int>(static_cast<std::uint16_t>(taps[3])) << 16) |
                                          static_cast<int>(static_cast<std::uint16_t>(taps[2])));
    for (; x + 2 * floats <= width; x += 2 * floats) {
        const Size cx = x / 2;
        const auto filter = [&](const std::uint8_t* const p[4]) -> I {
            const __m128i s0 = load_chroma(p[0], cx), s1 = load_chroma(p[1], cx);
            const __m128i s2 = load_chroma(p[2], cx), s3 = load_chroma(p[3], cx);
            const __m256i s01 = _mm256_set_m128i(_mm_unpackhi_epi16(s0, s1), _mm_unpacklo_epi16(s0, s1));
            const __m256i s23 = _mm256_set_m128i(_mm_unpackhi_epi16(s2, s3), _mm_unpacklo_epi16(s2, s3));
            const __m256i sum = _mm256_add_epi32(_mm256_madd_epi16(s01, t01), _mm256_madd_epi16(s23, t23));
            return (reinterpret_cast<I>(sum) >> shift) - 65536;
        };
        const I cb = filter(u), cr = filter(v);
        const I r = cr * coeff[0], g = cb * coeff[2] + cr * coeff[3], b = cb * coeff[1];
        const auto pixel = [&](auto half) {
            const Size at = x + half.value * floats;
            const I y = (read_samples<Sample>(luma, at) << (12 - shift)) * gain + bias;
            const auto clip = [&](I z) {
                const auto repeat = [&]<Size... k>(std::index_sequence<k...>) {
                    return __builtin_shufflevector(z, z, (half.value * floats / 2 + k / 2)...);
                };
                const __m256i t = reinterpret_cast<__m256i>(
                    ((y + repeat(std::make_index_sequence<floats>{})) >> 14) + 32768);
                return reinterpret_cast<I>(_mm256_min_epi32(_mm256_max_epi32(t, _mm256_setzero_si256()),
                                                            _mm256_set1_epi32(65535)));
            };
            store(channels(clip(r), clip(g), clip(b), lut, c.red, c.blue), out + at);
        };
        pixel(std::integral_constant<Size, 0>{});
        pixel(std::integral_constant<Size, 1>{});
    }
#elif VML_WIDTH
    for (; x + 2 * floats <= width; x += 2 * floats) {
        const auto filter = [&](const auto& p) {
            I sum{};
            for (int j = 0; j < 4; ++j)
                sum += read_samples<Sample>(p[j], x / 2) * taps[j];
            return (sum >> shift) - 65536;
        };
        I cb = filter(u), cr = filter(v);
        I r = cr * coeff[0], g = cb * coeff[2] + cr * coeff[3], b = cb * coeff[1];
        const auto pixel = [&](auto half) {
            const Size at = x + half.value * floats;
            const I y = (read_samples<Sample>(luma, at) << (12 - shift)) * gain + bias;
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
#if defined(__clang__) || defined(__GNUC__)
#define VML_INLINE __attribute__((always_inline)) inline
#else
#define VML_INLINE __forceinline
#endif
#if VML_WIDTH == 16 && defined(__x86_64__)
__attribute__((noinline)) F fused_lanes(F a, F b, F c) {
    F result{};
    for (Size i = 0; i < floats; ++i) result[i] = std::fma(a[i], b[i], c[i]);
    return result;
}
#endif
VML_INLINE F fmadd_f(F a, F b, F c) {
#if VML_WIDTH == 32
    return reinterpret_cast<F>(
        _mm256_fmadd_ps(reinterpret_cast<__m256>(a), reinterpret_cast<__m256>(b), reinterpret_cast<__m256>(c)));
#elif VML_WIDTH == 64
    return reinterpret_cast<F>(
        _mm512_fmadd_ps(reinterpret_cast<__m512>(a), reinterpret_cast<__m512>(b), reinterpret_cast<__m512>(c)));
#elif VML_WIDTH == 16 && defined(__aarch64__)
    return reinterpret_cast<F>(vfmaq_f32(reinterpret_cast<float32x4_t>(c), reinterpret_cast<float32x4_t>(a),
                                         reinterpret_cast<float32x4_t>(b)));
#elif VML_WIDTH == 0
    // Match the single rounding used by AVX and NEON. Separate operations
    // lose precision when the Gaussian moments nearly cancel.
    return std::fma(a, b, c);
#else
    // SSE2 has no FMA. A float product fits exactly in double (48 bits).
    // Rounding the sum twice can only matter at a float midpoint. Check
    // the 29 extra fraction bits before narrowing, and let fma handle
    // ties and the irregular spacing at the underflow boundary.
    const auto low = [](F x) { return promote(__builtin_shufflevector(x, x, 0, 1)); };
    const auto high = [](F x) { return promote(__builtin_shufflevector(x, x, 2, 3)); };
    const D lo = low(a) * low(b) + low(c);
    const D hi = high(a) * high(b) + high(c);
    const I bits = __builtin_shufflevector(__builtin_bit_cast(I, lo), __builtin_bit_cast(I, hi), 0, 2, 4, 6);
    const I midpoint = (bits & 0x1fffffff) == 0x10000000;
    const Half first = __builtin_convertvector(lo, Half);
    const Half last = __builtin_convertvector(hi, Half);
    const F result = __builtin_shufflevector(first, last, 0, 1, 2, 3);
    const I upper = __builtin_shufflevector(__builtin_bit_cast(I, lo), __builtin_bit_cast(I, hi), 1, 3, 5, 7);
    const I magnitude = upper & 0x7fffffff;
    // 0x38100000 is the high word of the smallest normal float widened to double.
    const I tiny = (magnitude > 0) & (magnitude < 0x38100000);
    if (_mm_movemask_ps(reinterpret_cast<__m128>(midpoint | tiny)))
        return fused_lanes(a, b, c);
    return result;
#endif
}
inline double add_f(double total, F v, Size n) {
    float lanes[floats];
    store(v, lanes);
    if (n == floats) {
        for (float x : lanes)
            total += static_cast<double>(x);
    } else
        for (Size i = 0; i < n; ++i)
            total += static_cast<double>(lanes[i]);
    return total;
}
VML_INLINE D fmadd_d(D a, D b, D c) {
#if VML_WIDTH == 32
    return reinterpret_cast<D>(
        _mm256_fmadd_pd(reinterpret_cast<__m256d>(a), reinterpret_cast<__m256d>(b), reinterpret_cast<__m256d>(c)));
#elif VML_WIDTH == 64
    return reinterpret_cast<D>(
        _mm512_fmadd_pd(reinterpret_cast<__m512d>(a), reinterpret_cast<__m512d>(b), reinterpret_cast<__m512d>(c)));
#elif VML_WIDTH == 16 && defined(__aarch64__)
    return reinterpret_cast<D>(vfmaq_f64(reinterpret_cast<float64x2_t>(c), reinterpret_cast<float64x2_t>(a),
                                         reinterpret_cast<float64x2_t>(b)));
#else
    return a * b + c;
#endif
}
double psnr_only(const std::uint8_t* a, const std::uint8_t* b, Size w, Size h, const Tables& tables, Weights c) {
    double error = 0;
    for (Size row = 0; row < h; ++row) {
        const std::uint8_t* ra = a + 6 * row * w;
        const std::uint8_t* rb = b + 6 * row * w;
        Size i = 0;
        D acc{};
#if VML_WIDTH
        for (; i + floats <= w; i += floats) {
            const F l = luminance(ra + 6 * i, &tables, c.red, c.blue),
                    r = luminance(rb + 6 * i, &tables, c.red, c.blue);
            Half x[2], y[2];
            store(l, x);
            store(r, y);
            for (int j = 0; j < 2; ++j) {
                const D d = promote(x[j]) - promote(y[j]);
                acc = fmadd_d(d, d, acc);
            }
        }
#endif
        // The shared pass reduces one row at a time in groups of doubles.
        // A final group can still fit after the last full RGB conversion.
        // On the scalar path this loop handles the whole row.
        for (; i + doubles <= w; i += doubles) {
            float left[doubles], right[doubles];
            for (Size j = 0; j < doubles; ++j) {
                left[j] = scalar::luminance(ra + 6 * (i + j), &tables, c.red, c.blue);
                right[j] = scalar::luminance(rb + 6 * (i + j), &tables, c.red, c.blue);
            }
            const D d = promote(load<Half>(left)) - promote(load<Half>(right));
            acc = fmadd_d(d, d, acc);
        }
        error = add(error, acc, doubles);
        for (; i < w; ++i) {
            const double l = scalar::luminance(ra + 6 * i, &tables, c.red, c.blue);
            const double r = scalar::luminance(rb + 6 * i, &tables, c.red, c.blue);
            error += (l - r) * (l - r);
        }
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
// Single-pass 16-wide integer Sobel max-gradient for native 8-bit/10-bit YUV (excludes gray16).
// Whenever a 16-pixel block reaches within 64 integer units of best_int, evaluates exact float
// Sobel in SIMD so peak is bit-identical to the float pass with zero second pass over the frame.
#if VML_WIDTH == 32
template <class Sample>
float max_gradient_yuv_avx2(const StructuralYuv& f, Size w, Size h) {
    const int lo_clip = f.full ? 0 : (sizeof(Sample) == 2 ? 64 : 16);
    const int hi_clip = f.full ? (sizeof(Sample) == 2 ? 1023 : 255) : (sizeof(Sample) == 2 ? 940 : 235);
    const float black = static_cast<float>(lo_clip);
    const float gain = 255.f / static_cast<float>(hi_clip - lo_clip);
    const __m256i vlo = _mm256_set1_epi16(static_cast<short>(lo_clip));
    const __m256i vhi = _mm256_set1_epi16(static_cast<short>(hi_clip));
    const __m256 vblack = _mm256_set1_ps(black);
    const __m256 vgain = _mm256_set1_ps(gain);
    const __m256 vzero = _mm256_setzero_ps();
    const __m256 v255 = _mm256_set1_ps(255.f);
    const auto load16 = [&](const std::uint8_t* p) -> __m256i {
        __m256i v;
        if constexpr (sizeof(Sample) == 1)
            v = _mm256_cvtepu8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p)));
        else
            v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p));
        return _mm256_min_epi16(_mm256_max_epi16(v, vlo), vhi);
    };
    const auto load8f = [&](const std::uint8_t* p) -> __m256 {
        __m256i vi;
        if constexpr (sizeof(Sample) == 1)
            vi = _mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(p)));
        else
            vi = _mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p)));
        const __m256 y = _mm256_mul_ps(_mm256_sub_ps(_mm256_cvtepi32_ps(vi), vblack), vgain);
        return _mm256_min_ps(_mm256_max_ps(y, vzero), v255);
    };
    const auto exact_sobel8 = [&](const std::uint8_t* t, const std::uint8_t* m, const std::uint8_t* b) -> __m256 {
        const __m256 d1 = _mm256_sub_ps(load8f(b + sizeof(Sample)), load8f(t - sizeof(Sample)));
        const __m256 d2 = _mm256_sub_ps(load8f(t + sizeof(Sample)), load8f(b - sizeof(Sample)));
        const __m256 dx = _mm256_sub_ps(load8f(m + sizeof(Sample)), load8f(m - sizeof(Sample)));
        const __m256 dy = _mm256_sub_ps(load8f(b), load8f(t));
        const __m256 gx = _mm256_add_ps(_mm256_add_ps(d1, d2), _mm256_add_ps(dx, dx));
        const __m256 gy = _mm256_add_ps(_mm256_sub_ps(d1, d2), _mm256_add_ps(dy, dy));
        return _mm256_add_ps(_mm256_mul_ps(gx, gx), _mm256_mul_ps(gy, gy));
    };
    const auto sample_i = [&](const std::uint8_t* p, Size x) -> int {
        return std::clamp(static_cast<int>(load<Sample>(p + x * sizeof(Sample))), lo_clip, hi_clip);
    };
    const auto exact_sobel1 = [&](const std::uint8_t* t, const std::uint8_t* m, const std::uint8_t* b,
                                  Size x) -> float {
        const auto norm = [&](const std::uint8_t* r, Size col) {
            return std::clamp((static_cast<float>(load<Sample>(r + col * sizeof(Sample))) - black) * gain, 0.f, 255.f);
        };
        const float d1 = norm(b, x + 1) - norm(t, x - 1);
        const float d2 = norm(t, x + 1) - norm(b, x - 1);
        const float dx = norm(m, x + 1) - norm(m, x - 1);
        const float dy = norm(b, x) - norm(t, x);
        const float gx = d1 + d2 + (dx + dx), gy = d1 - d2 + (dy + dy);
        return gx * gx + gy * gy;
    };

    int best_int = 0;
    __m256i vthresh = _mm256_set1_epi32(0);  // strict > 0 initially
    __m256 vpeak = _mm256_setzero_ps();
    float scalar_peak = 0.f;
    const bool exact_int_only = (sizeof(Sample) == 1 && f.full);
    __m256i vmax_i = _mm256_setzero_si256();
    for (Size y = 1; y + 1 < h; ++y) {
        const auto* t = f.data[0] + static_cast<std::ptrdiff_t>(y - 1) * f.pitch[0];
        const auto* m = f.data[0] + static_cast<std::ptrdiff_t>(y) * f.pitch[0];
        const auto* b = f.data[0] + static_cast<std::ptrdiff_t>(y + 1) * f.pitch[0];
        Size x = 1;
        for (; x + 16 + 1 <= w; x += 16) {
            const Size off = x * sizeof(Sample);
            const __m256i d1 = _mm256_sub_epi16(load16(b + off + sizeof(Sample)), load16(t + off - sizeof(Sample)));
            const __m256i d2 = _mm256_sub_epi16(load16(t + off + sizeof(Sample)), load16(b + off - sizeof(Sample)));
            const __m256i dx = _mm256_sub_epi16(load16(m + off + sizeof(Sample)), load16(m + off - sizeof(Sample)));
            const __m256i dy = _mm256_sub_epi16(load16(b + off), load16(t + off));
            const __m256i gx = _mm256_add_epi16(_mm256_add_epi16(d1, d2), _mm256_add_epi16(dx, dx));
            const __m256i gy = _mm256_add_epi16(_mm256_sub_epi16(d1, d2), _mm256_add_epi16(dy, dy));
            const __m256i lo = _mm256_unpacklo_epi16(gx, gy);
            const __m256i hi = _mm256_unpackhi_epi16(gx, gy);
            const __m256i g2_lo = _mm256_madd_epi16(lo, lo);
            const __m256i g2_hi = _mm256_madd_epi16(hi, hi);
            const __m256i g2_max = _mm256_max_epi32(g2_lo, g2_hi);
            if (exact_int_only) {
                vmax_i = _mm256_max_epi32(vmax_i, g2_max);
            } else {
                const __m256i hit = _mm256_cmpgt_epi32(g2_max, vthresh);
                if (!_mm256_testz_si256(hit, hit)) {
                    alignas(32) int lanes[8];
                    _mm256_store_si256(reinterpret_cast<__m256i*>(lanes), g2_max);
                    int block_max = best_int;
                    for (int v : lanes)
                        block_max = std::max(block_max, v);
                    if (block_max > best_int) {
                        best_int = block_max;
                        vthresh = _mm256_set1_epi32(std::max(0, best_int - 65));
                    }
                    vpeak = _mm256_max_ps(vpeak, exact_sobel8(t + off, m + off, b + off));
                    vpeak = _mm256_max_ps(vpeak, exact_sobel8(t + off + 8 * sizeof(Sample),
                                                              m + off + 8 * sizeof(Sample),
                                                              b + off + 8 * sizeof(Sample)));
                }
            }
        }
        for (; x + 1 < w; ++x) {
            const int d1 = sample_i(b, x + 1) - sample_i(t, x - 1);
            const int d2 = sample_i(t, x + 1) - sample_i(b, x - 1);
            const int dx = sample_i(m, x + 1) - sample_i(m, x - 1);
            const int dy = sample_i(b, x) - sample_i(t, x);
            const int gx = d1 + d2 + 2 * dx, gy = d1 - d2 + 2 * dy;
            const int g2 = gx * gx + gy * gy;
            if (g2 > best_int) {
                best_int = g2;
                vthresh = _mm256_set1_epi32(std::max(0, best_int - 65));
            }
            if (g2 > 0 && g2 >= best_int - 64) {
                scalar_peak = std::max(scalar_peak, exact_int_only ? static_cast<float>(g2) : exact_sobel1(t, m, b, x));
            }
        }
    }
    if (exact_int_only) {
        alignas(32) int lanes[8];
        _mm256_store_si256(reinterpret_cast<__m256i*>(lanes), vmax_i);
        int int_max = best_int;
        for (int v : lanes)
            int_max = std::max(int_max, v);
        return static_cast<float>(int_max);
    }
    alignas(32) float p[8];
    _mm256_store_ps(p, vpeak);
    for (float v : p)
        scalar_peak = std::max(scalar_peak, v);
    return scalar_peak;
}
#endif

float max_gradient(const std::uint8_t* rgb, const StructuralYuv* planes, Weights weights, float* image, Size w,
                   Size h) {
#if VML_WIDTH == 32
    if (planes && !planes->gray16) {
        return planes->wide ? max_gradient_yuv_avx2<std::uint16_t>(*planes, w, h)
                            : max_gradient_yuv_avx2<std::uint8_t>(*planes, w, h);
    }
#endif
    F peak{};
    float tail_peak = 0.f;
    for (Size y = 0; y < h; ++y) {
        read_row(rgb, planes, y, w, h, image + (y % 3) * w, nullptr, weights);
        if (y < 2)
            continue;
        const auto* top = image + ((y - 2) % 3) * w;
        const auto* middle = image + ((y - 1) % 3) * w;
        const auto* bottom = image + (y % 3) * w;
        Size x = 1;
        for (; x + floats <= w - 1; x += floats) {
            const auto v = sobel<F>(top + x, middle + x, bottom + x);
            peak = v > peak ? v : peak;
        }
        for (; x + 1 < w; ++x) {
            const float d1 = bottom[x + 1] - top[x - 1];
            const float d2 = top[x + 1] - bottom[x - 1];
            const float dx = middle[x + 1] - middle[x - 1];
            const float dy = bottom[x] - top[x];
            const float gx = d1 + d2 + (dx + dx), gy = d1 - d2 + (dy + dy);
            tail_peak = std::max(tail_peak, gx * gx + gy * gy);
        }
    }
    float values[floats];
    store(peak, values);
    return std::max(tail_peak, *std::max_element(values, values + floats));
}
// Symmetric 11-tap convolution in float32 using balanced 3-chain FMA tree.
template <class Load>
VML_INLINE F gaussian_f(Load read) {
    const F s5 = read(5);
    const F s0 = read(0) + read(10);
    const F s1 = read(1) + read(9);
    const F s2 = read(2) + read(8);
    const F s3 = read(3) + read(7);
    const F s4 = read(4) + read(6);
    const F a = fmadd_f(s0, F{} + .00102838008447911f, s5 * .26601172486179436f);
    const F b = fmadd_f(s1, F{} + .007598758135239184f, s2 * .03600077212843083f);
    const F c = fmadd_f(s3, F{} + .10936068950970002f, s4 * .2130055377112537f);
    return (a + b) + c;
}
// Horizontal 11-tap convolution in float32 using balanced FMA tree.
VML_INLINE F horizontal_f(const float* row) {
    return gaussian_f([&](int j) { return load<F>(row + j); });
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
    const Size half = w / 2;
    Size x = 0;
#if VML_WIDTH == 32
    for (; x + 8 <= half; x += 8) {
        const __m256 t0 = _mm256_loadu_ps(top + 2 * x);
        const __m256 t1 = _mm256_loadu_ps(top + 2 * x + 8);
        const __m256 b0 = _mm256_loadu_ps(bottom + 2 * x);
        const __m256 b1 = _mm256_loadu_ps(bottom + 2 * x + 8);
        const __m256 sum = _mm256_mul_ps(_mm256_add_ps(_mm256_hadd_ps(t0, t1), _mm256_hadd_ps(b0, b1)),
                                         _mm256_set1_ps(.25f));
        const __m256 ordered = _mm256_castpd_ps(_mm256_permute4x64_pd(_mm256_castps_pd(sum), 0xD8));
        _mm256_storeu_ps(out + x, ordered);
    }
#endif
    for (; x < half; ++x) {
        out[x] = ((top[2 * x] + top[2 * x + 1]) + (bottom[2 * x] + bottom[2 * x + 1])) * .25f;
    }
}

constexpr Size strip = structural_strip_rows;  // multiple of the 16-row decimation period
Size row_stride(Size width) { return (width + 15) / 16 * 16 + 16; }
struct Scale {
    Size offset = 0, height = strip;
    double sum = 0, cs = 0;
    float bias_a = 0, bias_b = 0;
    Means mean{};
};
template <bool three, bool full, bool first>
Means windows(StructuralScratch& scratch, Size w, Size h, const Input& input, bool reduce, Scale& scale, Size begin) {
    constexpr Size lanes = floats;
    // Stagger row starts across cache sets even for power-of-two widths.
    const Size stride = row_stride(w);
    auto* rows = reinterpret_cast<float*>(scratch.rows.data()) + scale.offset;
    float* a = scratch.a.data();
    float* b = scratch.b.data();
    const Size offset = reduce ? (w / 2) * (strip / 2) : 0;
    // Find the reference peak with three rows. Reconvert during the
    // window scan, keeping eight rows for the delayed Sobel centers.
    const float peak = three ? max_gradient(input.a, input.planes, Weights(input.matrix), a, w, h) : 0;
    const float range = three ? 255.f : 256.f;
    const float c1 = .0001f * range * range;
    const float c2 = .0009f * range * range;
    double sums[3]{scale.sum}, contrast = scale.cs;
    Size counts[3]{};
    const Size end = three ? h : std::min(h, begin + scale.height);
    for (Size y = begin; y < end; ++y) {
        float* row = rows + (y % 12) * 4 * stride;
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
        if (y == 0) {
            scale.bias_a = pa[w / 2];
            scale.bias_b = pb[w / 2];
        }
        const F vba = F{} + scale.bias_a;
        const F vbb = F{} + scale.bias_b;
        const auto moments = [&](bool psnr) {
            if (psnr) {
                D acc{};
                Size x = 0;
                for (; x + doubles <= w; x += doubles) {
                    const D l = promote(load<Half>(pa + x));
                    const D r = promote(load<Half>(pb + x));
                    const D d = l - r;
                    acc = fmadd_d(d, d, acc);
                }
                *input.error = add(*input.error, acc, doubles);
                for (; x < w; ++x) {
                    const double d = static_cast<double>(pa[x]) - static_cast<double>(pb[x]);
                    *input.error += d * d;
                }
            }
            Size x = 0;
            for (; x + lanes <= w; x += lanes) {
                const F l = load<F>(pa + x) - vba;
                const F r = load<F>(pb + x) - vbb;
                store(l, row + x);
                store(r, row + stride + x);
                store(fmadd_f(l, l, r * r), row + 2 * stride + x);
                store(l * r, row + 3 * stride + x);
            }
            for (; x < w; ++x) {
                const float l = pa[x] - scale.bias_a;
                const float r = pb[x] - scale.bias_b;
                row[x] = l;
                row[stride + x] = r;
                row[2 * stride + x] = l * l + r * r;
                row[3 * stride + x] = l * r;
            }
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
        // Adjacent vertical filters share ten inputs. Finish both in place
        // (overwriting expired rows 0 and 1), then run horizontal pass in float32.
        const Size first_y = y - (y % 2);
        const bool two_rows = (y != first_y);
        float* lines[12];
        for (Size i = 0; i < 12; ++i)
            lines[i] = rows + ((first_y - 10 + i) % 12) * 4 * stride;
        for (Size i = 0; i < 4 * stride; i += lanes) {
            const auto v = [&](int j) { return load<F>(lines[j] + i); };
            store(gaussian_f(v), lines[0] + i);
            if (two_rows)
                store(gaussian_f([&](int j) { return v(j + 1); }), lines[1] + i);
        }
        const Size valid_w = w - 10;
        const float thresh_edge = peak * .0144f;
        const float thresh_smooth = peak * .0036f;
        F vec_sum0{}, vec_cs{};
#if VML_WIDTH == 32 || VML_WIDTH == 64
        F vec_sum1{}, vec_sum2{};
        (void)vec_sum1;
        (void)vec_sum2;
#endif
        (void)vec_sum0;
        (void)vec_cs;
        for (Size u = 0; u <= static_cast<Size>(two_rows); ++u) {
            const Size out = first_y + u;
            const float* temp = lines[u];
            const float* a_top = a + ((out - 6) % 8) * w + 5;
            const float* a_mid = a + ((out - 5) % 8) * w + 5;
            const float* a_bot = a + ((out - 4) % 8) * w + 5;
            const float* b_top = b + ((out - 6) % 8) * w + 5;
            const float* b_mid = b + ((out - 5) % 8) * w + 5;
            const float* b_bot = b + ((out - 4) % 8) * w + 5;
            Size cx = 0;
            for (; cx + lanes <= valid_w; cx += lanes) {
                const F dl = horizontal_f(temp + cx);
                const F dr = horizontal_f(temp + stride + cx);
                const F dm = fmadd_f(dl, dl, dr * dr);
                const F dtwice = 2.0f * dl * dr;
                const F cs = (2.0f * horizontal_f(temp + 3 * stride + cx) - dtwice + c2) /
                             (horizontal_f(temp + 2 * stride + cx) - dm + c2);
                if constexpr (!three) {
                    if (reduce)
                        vec_cs += cs;
                }
                if constexpr (full) {
                    const F l = dl + vba;
                    const F r = dr + vbb;
                    const F m = fmadd_f(l, l, r * r);
                    const F twice = 2.0f * l * r;
                    const F score = (twice + c1) / (m + c1) * cs;
                    if constexpr (three) {
                        const F left = sobel<F>(a_top + cx, a_mid + cx, a_bot + cx);
                        const F right = sobel<F>(b_top + cx, b_mid + cx, b_bot + cx);
#if VML_WIDTH == 32
                        const __m256 lg = reinterpret_cast<__m256>(left);
                        const __m256 rg = reinterpret_cast<__m256>(right);
                        const __m256 m_edge = _mm256_cmp_ps(_mm256_max_ps(lg, rg), _mm256_set1_ps(thresh_edge),
                                                            _CMP_GT_OQ);
                        const __m256 m_smooth = _mm256_andnot_ps(
                            m_edge, _mm256_cmp_ps(lg, _mm256_set1_ps(thresh_smooth), _CMP_LT_OQ));
                        const __m256 m_tex =
                            _mm256_andnot_ps(_mm256_or_ps(m_edge, m_smooth), _mm256_castsi256_ps(_mm256_set1_epi32(-1)));
                        const __m256 sc = reinterpret_cast<__m256>(score);
                        vec_sum0 = reinterpret_cast<F>(_mm256_add_ps(reinterpret_cast<__m256>(vec_sum0),
                                                                     _mm256_and_ps(sc, m_edge)));
                        vec_sum1 = reinterpret_cast<F>(_mm256_add_ps(reinterpret_cast<__m256>(vec_sum1),
                                                                     _mm256_and_ps(sc, m_smooth)));
                        vec_sum2 = reinterpret_cast<F>(_mm256_add_ps(reinterpret_cast<__m256>(vec_sum2),
                                                                     _mm256_and_ps(sc, m_tex)));
                        const unsigned me = static_cast<unsigned>(_mm256_movemask_ps(m_edge));
                        const unsigned ms = static_cast<unsigned>(_mm256_movemask_ps(m_smooth));
                        const Size ce = static_cast<Size>(std::popcount(me));
                        const Size cs_cnt = static_cast<Size>(std::popcount(ms));
                        counts[0] += ce;
                        counts[1] += cs_cnt;
                        counts[2] += 8 - ce - cs_cnt;
#elif VML_WIDTH == 64
                        const __m512 lg = reinterpret_cast<__m512>(left);
                        const __m512 rg = reinterpret_cast<__m512>(right);
                        const __mmask16 me = _mm512_cmp_ps_mask(_mm512_max_ps(lg, rg), _mm512_set1_ps(thresh_edge),
                                                                _CMP_GT_OQ);
                        const __mmask16 ms = static_cast<__mmask16>(
                            (~me) & _mm512_cmp_ps_mask(lg, _mm512_set1_ps(thresh_smooth), _CMP_LT_OQ));
                        const __mmask16 mt = static_cast<__mmask16>(~(me | ms));
                        const __m512 sc = reinterpret_cast<__m512>(score);
                        vec_sum0 = reinterpret_cast<F>(_mm512_mask_add_ps(
                            reinterpret_cast<__m512>(vec_sum0), me, reinterpret_cast<__m512>(vec_sum0), sc));
                        vec_sum1 = reinterpret_cast<F>(_mm512_mask_add_ps(
                            reinterpret_cast<__m512>(vec_sum1), ms, reinterpret_cast<__m512>(vec_sum1), sc));
                        vec_sum2 = reinterpret_cast<F>(_mm512_mask_add_ps(
                            reinterpret_cast<__m512>(vec_sum2), mt, reinterpret_cast<__m512>(vec_sum2), sc));
                        const Size ce = static_cast<Size>(std::popcount(static_cast<unsigned>(me)));
                        const Size cs_cnt = static_cast<Size>(std::popcount(static_cast<unsigned>(ms)));
                        counts[0] += ce;
                        counts[1] += cs_cnt;
                        counts[2] += 16 - ce - cs_cnt;
#else
                        const F groups = ((left > right ? left : right) > thresh_edge)
                                             ? F{}
                                             : (left < thresh_smooth ? F{} + 1.f : F{} + 2.f);
                        float values[floats];
                        float group[floats];
                        store(score, values);
                        store(groups, group);
                        for (Size i = 0; i < lanes; ++i) {
                            const auto index = static_cast<unsigned>(group[i]);
                            sums[index] += static_cast<double>(values[i]);
                            ++counts[index];
                        }
#endif
                    } else {
                        vec_sum0 += score;
                    }
                }
            }
            if (cx < valid_w) {
                const Size n = valid_w - cx;
                const F dl = horizontal_f(temp + cx);
                const F dr = horizontal_f(temp + stride + cx);
                const F dm = fmadd_f(dl, dl, dr * dr);
                const F dtwice = 2.0f * dl * dr;
                const F cs = (2.0f * horizontal_f(temp + 3 * stride + cx) - dtwice + c2) /
                             (horizontal_f(temp + 2 * stride + cx) - dm + c2);
                if constexpr (!three) {
                    if (reduce)
                        contrast = add_f(contrast, cs, n);
                }
                if constexpr (full) {
                    const F l = dl + vba;
                    const F r = dr + vbb;
                    const F m = fmadd_f(l, l, r * r);
                    const F twice = 2.0f * l * r;
                    const F score = (twice + c1) / (m + c1) * cs;
                    if constexpr (three) {
                        const F left = sobel<F>(a_top + cx, a_mid + cx, a_bot + cx);
                        const F right = sobel<F>(b_top + cx, b_mid + cx, b_bot + cx);
                        const F groups = ((left > right ? left : right) > thresh_edge)
                                             ? F{}
                                             : (left < thresh_smooth ? F{} + 1.f : F{} + 2.f);
                        float values[floats];
                        float group[floats];
                        store(score, values);
                        store(groups, group);
                        for (Size i = 0; i < n; ++i) {
                            const auto index = static_cast<unsigned>(group[i]);
                            sums[index] += static_cast<double>(values[i]);
                            ++counts[index];
                        }
                    } else {
                        sums[0] = add_f(sums[0], score, n);
                    }
                }
            }
        }
        if constexpr (!three) {
            if (reduce)
                contrast = add_f(contrast, vec_cs, floats);
            if constexpr (full)
                sums[0] = add_f(sums[0], vec_sum0, floats);
        } else {
#if VML_WIDTH == 32 || VML_WIDTH == 64
            sums[0] = add_f(sums[0], vec_sum0, floats);
            sums[1] = add_f(sums[1], vec_sum1, floats);
            sums[2] = add_f(sums[2], vec_sum2, floats);
#endif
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
    // Aligned for GCC's address checker: its stack frames are aligned to 32 bytes only, while GCC clears this with
    // 64-byte stores that need their own alignment (AVX-512).
    alignas(64) Scale scales[5]{};
    if (o.three || o.ssim || o.multi) {
        Size space = 0;
        for (int i = 0; i < (o.multi ? 5 : 1); ++i) {
            scales[i].offset = space;
            scales[i].height = strip >> i;
            space += 48 * row_stride(w >> i);
        }
        s.rows.resize((space + 1) / 2 + 8);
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
            D acc{};
            for (Size x = 0; x < w; x += doubles) {
                const D delta = promote(load<Half>(s.a.data() + x)) - promote(load<Half>(s.b.data() + x));
                acc = fmadd_d(delta, delta, acc);
            }
            error = add(error, acc, doubles);
        }
    } else if (o.psnr)
        error = psnr_only(a, b, w, h, *tables, input.weights);
    if (o.psnr)
        result.psnr = error == 0 ? 120 : std::min(120., 10 * std::log10(65536. * static_cast<double>(count) / error));
    return result;
}
#undef VML_INLINE
