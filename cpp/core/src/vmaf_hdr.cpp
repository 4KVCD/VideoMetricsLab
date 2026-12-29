#include "vml/vmaf_hdr.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <fstream>
#include <future>
#include <stdexcept>
#include <thread>
#include <utility>

#include "vml/app_log.h"
#include "vml/backend_probes.h"
#include "vml/colour.h"
#include "vml/gpu_frames.h"
#include "vml/gpu_vmaf.h"
#include "vml/host_frames.h"
#include "vml/libvmaf_cpu.h"
#include "vml/pair_pass.h"
#include "vml/platform/paths.h"
#include "vml/platform/system.h"
#include "vml/python_text.h"
#include "vml/threads.h"
#include "vml/vmaf_v1_gpu.h"

namespace vml {

namespace {

const app_log::Logger logger("vml.vmaf_hdr");

// Maps FFmpeg/libvmaf color tag names to libvmaf enum values.
template <typename Value>
using ColourNames = std::initializer_list<std::pair<std::string_view, Value>>;

constexpr ColourNames<VmafColorRange> range_names{{"limited", VMAF_COLOR_RANGE_LIMITED},
                                                  {"full", VMAF_COLOR_RANGE_FULL}};
constexpr ColourNames<VmafColorPrimaries> primaries_names{{"bt709", VMAF_COLOR_PRIMARIES_BT709},
                                                          {"bt2020", VMAF_COLOR_PRIMARIES_BT2020},
                                                          {"smpte432", VMAF_COLOR_PRIMARIES_SMPTE432}};
constexpr ColourNames<VmafColorTransferCharacteristic> transfer_names{{"bt709", VMAF_COLOR_TRC_BT709},
                                                                      {"smpte2084", VMAF_COLOR_TRC_SMPTE2084}};
constexpr ColourNames<VmafColorMatrixCoefficients> matrix_names{{"bt709", VMAF_COLOR_MATRIX_BT709},
                                                                {"bt2020nc", VMAF_COLOR_MATRIX_BT2020_NCL},
                                                                {"ictcp", VMAF_COLOR_MATRIX_ICTCP}};

// Looks up `name` in `names`, returning nullopt if not found.
template <typename Value>
std::optional<Value> named(ColourNames<Value> names, std::string_view name) {
    for (const auto& [listed, value] : names) {
        if (listed == name) {
            return value;
        }
    }
    return std::nullopt;
}

// Reads a color enum field from a model's JSON conversion_target, or throws LibvmafError.
template <typename Value>
Value model_colour(ColourNames<Value> names, const nlohmann::json& colourspace, const char* field) {
    const std::string name = colourspace.at(field).get<std::string>();
    if (const std::optional<Value> value = named(names, name)) {
        return *value;
    }
    throw LibvmafError(std::string("the model's ") + field + " is not one VideoMetricsLab reads: " + name);
}

// Parses a video color tag, returning `untagged` when empty/unspecified, or nullopt if unsupported.
template <typename Value>
std::optional<Value> tag_value(ColourNames<Value> names, const std::string& tag, Value untagged) {
    if (is_untagged_tag(tag)) {
        return untagged;
    }
    return named(names, ascii_lower(tag));
}

// Validates and resolves one video's HDR color metadata (`which`: "the source" / "the test video"),
// or returns a human-readable refusal message.
std::variant<VmafColor, std::string> video_colours(const VideoInfo& video, bool full_range, const char* which) {
    if (ascii_lower(video.color_transfer) != "smpte2084") {
        const std::string said = is_untagged_tag(video.color_transfer) ? "has no transfer tag"
                                                                        : "is " + video.color_transfer;
        return std::string("HDR VMAF scores PQ (HDR10) video only: ") + which + "'s transfer " + said + ".";
    }
    const std::optional<VmafColorMatrixCoefficients> matrix =
        tag_value(matrix_names, video.color_space, VMAF_COLOR_MATRIX_BT2020_NCL);
    if (!matrix || *matrix == VMAF_COLOR_MATRIX_ICTCP) {
        return std::string("HDR VMAF converts no video with the color matrix ") + video.color_space + " (" + which +
               ").";
    }
    const std::optional<VmafColorPrimaries> primaries =
        tag_value(primaries_names, video.color_primaries, VMAF_COLOR_PRIMARIES_BT2020);
    if (!primaries) {
        return std::string("HDR VMAF converts no video with the primaries ") + video.color_primaries + " (" + which +
               ").";
    }
    return VmafColor{full_range ? VMAF_COLOR_RANGE_FULL : VMAF_COLOR_RANGE_LIMITED, *primaries,
                     VMAF_COLOR_TRC_SMPTE2084, *matrix};
}

bool colour_equal(const VmafColor& a, const VmafColor& b) {
    return a.range == b.range && a.primaries == b.primaries && a.trc == b.trc && a.matrix == b.matrix;
}

// Computes target dimensions for a display short side of `display` (matching libvmaf's scaled_size).
std::pair<unsigned, unsigned> scaled_size(unsigned width, unsigned height, unsigned display) {
    if (width == 0 || height == 0) {
        throw std::invalid_argument("HDR VMAF cannot scale an empty picture.");
    }
    const bool portrait = height > width;
    const unsigned short_side = portrait ? width : height;
    const unsigned long_side = portrait ? height : width;
    if (short_side == display) {  // Already at target display height/width; keep exact dimensions.
        return {width, height};
    }
    // Scale the long side preserving aspect ratio, rounded to the nearest even integer.
    const unsigned long long scaled =
        (static_cast<unsigned long long>(long_side) * display + short_side) / (2ULL * short_side) * 2;
    if (scaled > 4ULL * display) {
        throw std::invalid_argument("HDR VMAF's model would scale " + std::to_string(width) + "x" +
                                    std::to_string(height) + " to a long side of " + std::to_string(scaled) +
                                    ", over its limit of " + std::to_string(4 * display) + ".");
    }
    const auto scaled_side = static_cast<unsigned>(scaled);
    return portrait ? std::pair(display, scaled_side) : std::pair(scaled_side, display);
}

// Selects the libvmaf resample filter (bicubic for upscale, Lanczos for downscale).
VmafResampleFilter resample_filter(unsigned width, unsigned height, unsigned to_width, unsigned to_height) {
    if (width == to_width && height == to_height) {
        return VMAF_RESAMPLE_DEFAULT;
    }
    return static_cast<unsigned long long>(width) * height < static_cast<unsigned long long>(to_width) * to_height
               ? VMAF_RESAMPLE_BICUBIC
               : VMAF_RESAMPLE_LANCZOS;
}

// Maximum pixel difference allowed between scaled sides due to even-rounding
// (e.g., 854x480 and 1280x720 scale to 1922 and 1920 at 1080p).
constexpr unsigned aspect_tolerance = 2;

bool within_tolerance(unsigned a, unsigned b) { return (a > b ? a - b : b - a) <= aspect_tolerance; }

// Worker thread and reusable picture buffers for one concurrent CPU HDR conversion slot.
// `given` holds input frames across calls (except when passed through unmodified); `converted`
// holds the converted output until handed to libvmaf.
struct Converter {
    explicit Converter(const Libvmaf& from) : library(from) {}
    ~Converter() {
        if (busy) {
            thread.wait_quietly();
        }
        for (VmafPicture* picture : {&given[0], &given[1], &converted[0], &converted[1]}) {
            if (picture->priv != nullptr) {
                library.picture_unref(picture);
            }
        }
        for (VmafPictureConvertContext* context : contexts) {
            if (context != nullptr) {
                library.picture_convert_context_close(context);
            }
        }
    }
    Converter(const Converter&) = delete;
    Converter& operator=(const Converter&) = delete;

    const Libvmaf& library;
    // Source and test conversion contexts, lazily initialized from each side's first frame.
    std::array<VmafPictureConvertContext*, 2> contexts{};
    std::array<VmafPicture, 2> given{};
    std::array<VmafPicture, 2> converted{};
    bool busy = false;  // Converting, or converted and awaiting feed().
    SideThread thread;  // Declared last so it joins before buffers/contexts are freed.
};

// RAII wrapper that unrefs a VmafPicture on destruction.
struct OwnedPicture {
    explicit OwnedPicture(const Libvmaf& from) : library(from) {}
    ~OwnedPicture() {
        if (picture.priv != nullptr) {
            library.picture_unref(&picture);
        }
    }
    OwnedPicture(const OwnedPicture&) = delete;
    OwnedPicture& operator=(const OwnedPicture&) = delete;

    const Libvmaf& library;
    VmafPicture picture{};
};

// Runs a one-shot CPU conversion of `input` to `target` via libvmaf.
std::unique_ptr<OwnedPicture> libvmaf_conversion(const Libvmaf& library, const VmafPicture& input,
                                                 const VmafPictureConvertTarget& target) {
    VmafPictureConvertContext* context = nullptr;
    check_libvmaf(library.picture_convert_context_init(&context, &input, &target),
                  "Readying the conversion of the pictures for HDR VMAF");
    auto converted = std::make_unique<OwnedPicture>(library);
    const int error = library.picture_convert(context, &converted->picture, &input);
    library.picture_convert_context_close(context);
    check_libvmaf(error, "Converting a picture for HDR VMAF");
    return converted;
}

// GPU conversion plan allocated by vmaf_picture_convert_gpu_plan.
using ConversionPlan = std::unique_ptr<std::uint32_t, decltype(&::vmaf_picture_convert_gpu_plan_free)>;

// Source and test GPU conversion plans passed to V1Scorer::convert_on_gpu.
struct ConversionPlans {
    std::vector<ConversionPlan> plans;
    std::array<std::span<const std::uint32_t>, 2> words;
};

// Fills a 16-bit picture with every luma code in order and coprime-scrambled chroma codes
// so GPU vs CPU conversion self-testing exercises all code values and combinations.
void fill_every_code(VmafPicture& picture) {
    const unsigned codes = 1u << picture.bpc;
    constexpr std::array<unsigned, 3> multipliers{1, 37, 101};
    for (std::size_t plane = 0; plane < 3; ++plane) {
        for (unsigned y = 0; y < picture.h[plane]; ++y) {
            auto* const row = reinterpret_cast<std::uint16_t*>(static_cast<std::uint8_t*>(picture.data[plane]) +
                                                               static_cast<std::ptrdiff_t>(y) * picture.stride[plane]);
            for (unsigned x = 0; x < picture.w[plane]; ++x) {
                const unsigned index = y * picture.w[plane] + x;
                row[x] = static_cast<std::uint16_t>(index * multipliers[plane] % codes);
            }
        }
    }
}

}  // namespace

HdrModelTarget hdr_model_target(const std::filesystem::path& file) {
    try {
        std::ifstream stream(file, std::ios::binary);
        const nlohmann::json data = nlohmann::json::parse(stream);
        const nlohmann::json& target = data.at("model_dict").at("conversion_target");
        const nlohmann::json& colourspace = target.at("colorspace");
        HdrModelTarget model;
        model.colour = {model_colour(range_names, colourspace, "range"),
                        model_colour(primaries_names, colourspace, "primaries"),
                        model_colour(transfer_names, colourspace, "trc"),
                        model_colour(matrix_names, colourspace, "matrix")};
        if (target.at("pixel_format").get<std::string>() != "420") {
            throw LibvmafError("the model's pixel format is not 4:2:0");
        }
        model.pixel_format = VMAF_PIX_FMT_YUV420P;
        model.bit_depth = target.at("bit_depth").get<unsigned>();
        model.display = target.at("resolution").at("display").get<unsigned>();
        if (model.display != 1080 && model.display != 2160) {
            throw LibvmafError("the model's display size is not 1080 or 2160 lines");
        }
        return model;
    } catch (const nlohmann::json::exception& error) {
        throw LibvmafError(platform::path_text(file.filename()) + " is not an HDR VMAF model: " + error.what());
    } catch (const LibvmafError& error) {
        throw LibvmafError(platform::path_text(file.filename()) + ": " + error.what());
    }
}

std::optional<std::string> hdr_colour_error(const VideoInfo& source, const VideoInfo& test) {
    const auto colours = hdr_colours(source, test);
    if (const auto* reason = std::get_if<std::string>(&colours)) return *reason;
    return std::nullopt;
}

std::variant<HdrColours, std::string> hdr_colours(VideoInfo source, VideoInfo distorted) {
    // Default untagged color matrix to BT.2020 NCL before with_shared_colours() runs
    // (otherwise it would guess SDR BT.709/BT.601). Non-PQ videos are rejected below.
    if (is_untagged_tag(source.color_space) && is_untagged_tag(distorted.color_space)) {
        source.color_space = distorted.color_space = "bt2020nc";
    }
    const auto [shared_source, shared_distorted] = with_shared_colours(source, distorted);
    const bool full_range = shared_source.full_range();
    std::variant<VmafColor, std::string> source_colour = video_colours(shared_source, full_range, "the source");
    if (auto* refusal = std::get_if<std::string>(&source_colour)) {
        return std::move(*refusal);
    }
    std::variant<VmafColor, std::string> distorted_colour =
        video_colours(shared_distorted, full_range, "the test video");
    if (auto* refusal = std::get_if<std::string>(&distorted_colour)) {
        return std::move(*refusal);
    }
    return HdrColours{std::get<VmafColor>(source_colour), std::get<VmafColor>(distorted_colour)};
}

std::array<VmafPictureConvertTarget, 2> hdr_targets(unsigned source_width, unsigned source_height,
                                                    unsigned distorted_width, unsigned distorted_height,
                                                    const HdrModelTarget& model) {
    // 4:2:0 chroma covers two pixels each way, and libvmaf's conversion (zimg) takes no picture with half of one.
    for (const auto& [across, down] : {std::pair(source_width, source_height),
                                       std::pair(distorted_width, distorted_height)}) {
        if (across % 2 != 0 || down % 2 != 0) {
            throw std::invalid_argument("HDR VMAF needs an even width and height, but the pictures compared are " +
                                        std::to_string(across) + "x" + std::to_string(down) + ".");
        }
    }
    const auto [width, height] = scaled_size(source_width, source_height, model.display);
    const auto [distorted_to_width, distorted_to_height] =
        scaled_size(distorted_width, distorted_height, model.display);
    // Reject landscape/portrait mismatches even if scaled dimensions are close; squares match either.
    const bool mixed_orientation = (source_width > source_height && distorted_height > distorted_width) ||
                                   (source_height > source_width && distorted_width > distorted_height);
    if (mixed_orientation || !within_tolerance(width, distorted_to_width) ||
        !within_tolerance(height, distorted_to_height)) {
        throw std::invalid_argument("HDR VMAF cannot scale the source (" + std::to_string(source_width) + "x" +
                                    std::to_string(source_height) + ") and the test video (" +
                                    std::to_string(distorted_width) + "x" + std::to_string(distorted_height) +
                                    ") to one size: their shapes differ.");
    }
    VmafPictureConvertTarget source_target{};
    source_target.pix_fmt = model.pixel_format;
    source_target.bpc = model.bit_depth;
    source_target.w = width;
    source_target.h = height;
    source_target.color = model.colour;
    VmafPictureConvertTarget distorted_target = source_target;
    source_target.resample_filter = resample_filter(source_width, source_height, width, height);
    distorted_target.resample_filter = resample_filter(distorted_width, distorted_height, width, height);
    return {source_target, distorted_target};
}

bool picture_matches(const VmafPicture& picture, const VmafPictureConvertTarget& target) {
    return colour_equal(picture.color, target.color) &&
           (target.pix_fmt == VMAF_PIX_FMT_UNKNOWN || picture.pix_fmt == target.pix_fmt) &&
           (target.bpc == 0 || picture.bpc == target.bpc) && (target.w == 0 || picture.w[0] == target.w) &&
           (target.h == 0 || picture.h[0] == target.h);
}

int hdr_conversion_threads(unsigned cores, bool features_on_gpu, int asked) {
    // With the features on the GPU, the CPU is dedicated solely to conversion.
    const int automatic = features_on_gpu ? std::clamp(static_cast<int>(cores * 2 / 3), 1, 16)
                                          : std::clamp(static_cast<int>(cores / 3), 1, 12);
    return asked > 0 ? std::min(automatic, asked) : automatic;
}

// ---------------------------------------------------------------- HdrScorer

struct HdrScorer::State {
    State(const Libvmaf& from) : library(from), handles(from) {}

    // Converts both frames in `converter` on its worker thread.
    void convert(Converter& converter) const;

    // Submits `converter`'s converted pair to the GPU or CPU feature scorer as frame `fed`.
    void feed(Converter& converter);

    // Creates the Vulkan feature scorer, or returns nullptr (logging why). `share` enables
    // direct decoder-to-GPU handover; `converts` enables GPU-side picture conversion.
    std::unique_ptr<V1Scorer> make_gpu_scorer(GpuFrameStream* share = nullptr, bool converts = false) const;
    // Initializes libvmaf's CPU feature extractors (`handles`).
    void start_cpu_features();
    // Allocates CPU conversion worker slots.
    void start_converters();
    // Builds libvmaf GPU conversion plans for both sides, or returns nullopt and sets `why`.
    std::optional<ConversionPlans> conversion_plans(std::string& why) const;
    // Enables GPU conversion using `plans` if supported; otherwise logs `why` and keeps CPU conversion.
    void start_gpu_conversion(const std::optional<ConversionPlans>& plans, std::string why);
    // Compares GPU vs CPU conversion of `input` on `side`; returns first mismatch text or empty.
    std::string conversion_difference(std::size_t side, const VmafPicture& given, const VmafPicture& cpu) const;
    // Verifies GPU conversion matches libvmaf bit-for-bit on the first frame pair and a full-code
    // synthetic image; falls back to CPU conversion on any mismatch.
    void check_gpu_conversion(const FramePlanes& reference, const FramePlanes& distorted);
    void report_place() const;

    // GpuPlan::on_gpu_metrics, kept because a failed check can move the features to the CPU.
    GpuMetricsReport on_gpu_metrics;
    const Libvmaf& library;
    std::filesystem::path model_file;
    int n_subsample = 1;
    int threads = 1;
    int asked_threads = 0;  // HdrPart::asked_threads
    std::optional<int> device;  // Target GPU index (-1 = auto), or nullopt for CPU
    bool gpu_speed = true;      // Whether SpEED also runs on GPU
    // Staging buffer for downloaded decoder frames (first pair for self-test, or all pairs if no handover).
    std::vector<std::uint8_t> downloaded;
    // Vulkan V1Scorer for HDR features (null when falling back to CPU `handles`).
    std::unique_ptr<V1Scorer> gpu;
    // True when `gpu` also performs picture conversion, eliminating CPU converters.
    bool gpu_converts = false;
    LibvmafHandles handles;
    std::array<VmafPictureConvertTarget, 2> targets{};
    HdrColours colours;
    int width = 0;
    int height = 0;
    unsigned bit_depth = 8;
    PackedFrame packed;
    unsigned step = 1;
    unsigned given = 0;  // Pairs submitted by caller
    unsigned fed = 0;    // Pairs forwarded to feature scorer
    // Round-robin pool of converters; pair n uses converters[n % size] to preserve frame order.
    std::vector<std::unique_ptr<Converter>> converters;
};

void HdrScorer::State::convert(Converter& converter) const {
    for (std::size_t side = 0; side < 2; ++side) {
        VmafPicture& given_picture = converter.given[side];
        const VmafPictureConvertTarget& target = targets[side];
        if (picture_matches(given_picture, target)) {
            // Input already matches target; pass it straight through and reallocate on next frame.
            converter.converted[side] = given_picture;
            given_picture = VmafPicture{};
            continue;
        }
        VmafPictureConvertContext*& context = converter.contexts[side];
        if (context == nullptr) {
            check_libvmaf(library.picture_convert_context_init(&context, &given_picture, &target),
                          "Readying the conversion of the pictures for HDR VMAF");
        }
        check_libvmaf(library.picture_convert(context, &converter.converted[side], &given_picture),
                      "Converting a picture for HDR VMAF");
    }
}

void HdrScorer::State::feed(Converter& converter) {
    if (gpu) {
        // GPU scorer copies planes synchronously, so unref the converted pictures right after.
        const auto planes = [](const VmafPicture& picture) {
            FramePlanes planes;
            for (std::size_t plane = 0; plane < planes.size(); ++plane) {
                planes[plane] = {static_cast<const std::uint8_t*>(picture.data[plane]), picture.stride[plane]};
            }
            return planes;
        };
        ++fed;
        gpu->add_planes(planes(converter.converted[0]), planes(converter.converted[1]));
        for (VmafPicture& picture : converter.converted) {
            library.picture_unref(&picture);
            picture = VmafPicture{};
        }
        return;
    }
    // Transfer ownership of both pictures to libvmaf regardless of return code.
    VmafPicture reference = std::exchange(converter.converted[0], VmafPicture{});
    VmafPicture distorted = std::exchange(converter.converted[1], VmafPicture{});
    const unsigned frame = fed++;
    const int error = library.read_pictures(handles.context, &reference, &distorted, frame);
    if (error != 0) {
        check_libvmaf(error, "Giving libvmaf frame " + std::to_string(frame) + " for HDR VMAF");
    }
}

HdrScorer::HdrScorer(int width, int height, int bit_depth, const HdrPart& how, int n_subsample,
                     GpuFrameStream* shared)
    : state_(std::make_unique<State>(libvmaf())) {
    State& s = *state_;
    // Convert from UTF-8 explicitly; std::filesystem::path(std::string) uses the Windows ACP.
    s.model_file = platform::path_from_text(how.model_file);
    const HdrModelTarget model = hdr_model_target(s.model_file);
    s.targets = hdr_targets(static_cast<unsigned>(width), static_cast<unsigned>(height),
                            static_cast<unsigned>(width), static_cast<unsigned>(height), model);
    s.colours = how.colours;
    s.width = width;
    s.height = height;
    s.bit_depth = static_cast<unsigned>(bit_depth);
    s.packed = PackedFrame(width, height, bit_depth);
    s.step = static_cast<unsigned>(std::max(1, n_subsample));
    s.n_subsample = n_subsample;
    s.threads = std::max(1, how.threads);
    s.asked_threads = how.asked_threads;
    s.device = how.gpu;
    s.gpu_speed = !how.speed_on_cpu;
    std::string why;
    const std::optional<ConversionPlans> plans = s.device ? s.conversion_plans(why) : std::nullopt;
    // Share decoder GPU memory only when GPU conversion is active and input fits inside
    // the converted-picture buffers (i.e., not downscaling).
    const bool share = shared != nullptr && plans && static_cast<unsigned>(width) <= s.targets[0].w &&
                       static_cast<unsigned>(height) <= s.targets[0].h;
    s.gpu = s.make_gpu_scorer(share ? shared : nullptr, plans.has_value());
    if (s.gpu) {
        s.start_gpu_conversion(plans, std::move(why));
        if (s.gpu && s.gpu->shares_decoders() && !s.gpu_converts) {
            // GPU conversion was rejected; recreate scorer without decoder sharing (freeing VRAM first).
            s.gpu.reset();
            s.gpu = s.make_gpu_scorer();
            if (!s.gpu) {
                s.start_cpu_features();
            }
        }
    } else {
        s.start_cpu_features();
    }
    if (!s.gpu_converts) {
        s.start_converters();
    } else if (s.gpu->shares_decoders()) {
        logger.info("HDR VMAF's pictures copied into the GPU's memory by the decoders");
    }
}

std::unique_ptr<V1Scorer> HdrScorer::State::make_gpu_scorer(GpuFrameStream* share, bool converts) const {
    if (!device) {
        return nullptr;
    }
    // Run converted-picture features on Vulkan via V1Scorer (including CAMBI/SpEED).
    // Every frame is submitted (motion needs consecutive frames); subsampling matches libvmaf.
    const VmafPictureConvertTarget& converted = targets[0];
    try {
        auto scorer = std::make_unique<V1Scorer>(
            static_cast<int>(converted.w), static_cast<int>(converted.h), static_cast<int>(converted.bpc), model_file,
            V1ScorerOptions{.n_subsample = n_subsample,
                            .device = *device >= 0 ? device : std::nullopt,
                            .threads = threads,
                            .name = "vmaf_hdr",
                            .shared = share,
                            .gpu_speed = gpu_speed,
                            .converts = converts});
        logger.info("HDR VMAF's features on the GPU (Vulkan)");
        return scorer;
    } catch (const LibvmafError& error) {
        if (share != nullptr) {  // Retry via host memory if decoder/Vulkan memory sharing fails.
            logger.info(std::string("HDR VMAF's pictures read in system memory: ") + error.what());
            return make_gpu_scorer(nullptr, converts);
        }
        logger.info(std::string("HDR VMAF's features on the CPU: ") + error.what());
        return nullptr;
    }
}

void HdrScorer::State::start_cpu_features() {
    handles.start(threads, n_subsample);
    handles.load_model(model_file);
    check_libvmaf(library.use_features_from_model(handles.context, handles.model), "Readying HDR VMAF's features");
    // Preallocate a tiny dummy pool so libvmaf doesn't auto-allocate a full-resolution pool
    // we never use (converters supply their own pictures).
    check_libvmaf(library.preallocate_pictures(handles.context,
                                               VmafPictureConfiguration{{64, 64, 8, VMAF_PIX_FMT_YUV400P}, 2}),
                  "Readying HDR VMAF's pictures");
}

void HdrScorer::State::start_converters() {
    const int count = hdr_conversion_threads(std::thread::hardware_concurrency(), gpu != nullptr, asked_threads);
    for (int i = 0; i < count; ++i) {
        converters.push_back(std::make_unique<Converter>(library));
    }
}

std::optional<ConversionPlans> HdrScorer::State::conversion_plans(std::string& why) const {
    if (bit_depth <= 8) {
        why = "the GPU converts 10- and 12-bit pictures";
        return std::nullopt;
    }
    // Generate each side's GPU conversion plan from a descriptor picture (format, size, color).
    const std::array<VmafColor, 2> given_colours{colours.source, colours.distorted};
    ConversionPlans made;
    for (std::size_t side = 0; side < 2; ++side) {
        OwnedPicture input(library);
        check_libvmaf(library.picture_alloc(&input.picture, VMAF_PIX_FMT_YUV420P, bit_depth,
                                            static_cast<unsigned>(width), static_cast<unsigned>(height)),
                      "Making a picture for HDR VMAF");
        input.picture.color = given_colours[side];
        std::uint32_t* plan = nullptr;
        std::size_t count = 0;
        if (const int error = library.picture_convert_gpu_plan(&input.picture, &targets[side], &plan, &count);
            error != 0) {
            why = "libvmaf has no plan of this conversion for the GPU (" + std::to_string(error) + ")";
            return std::nullopt;
        }
        made.plans.emplace_back(plan, library.picture_convert_gpu_plan_free);
        made.words[side] = {plan, count};
    }
    return made;
}

void HdrScorer::State::start_gpu_conversion(const std::optional<ConversionPlans>& plans, std::string why) {
    if (plans && gpu->can_convert_on_gpu(why)) {
        if (gpu->convert_on_gpu(plans->words, why)) {
            gpu_converts = true;
            logger.info("HDR VMAF's pictures converted on the GPU (to be checked against libvmaf's on the "
                        "first frame)");
            return;
        }
        // Engine rejected the plan; recreate a clean scorer after releasing old GPU memory.
        gpu.reset();
        gpu = make_gpu_scorer();
        if (!gpu) {
            start_cpu_features();
        }
    }
    logger.info("HDR VMAF's pictures converted on the CPU: " + why);
}

std::string HdrScorer::State::conversion_difference(std::size_t side, const VmafPicture& input,
                                                   const VmafPicture& cpu) const {
    std::array<std::vector<std::uint16_t>, 3> out;
    std::array<std::uint16_t*, 3> out_planes{};
    std::array<std::ptrdiff_t, 3> out_strides{};
    std::array<const std::uint16_t*, 3> planes{};
    std::array<std::ptrdiff_t, 3> strides{};
    for (std::size_t plane = 0; plane < 3; ++plane) {
        out[plane].resize(static_cast<std::size_t>(cpu.w[plane]) * cpu.h[plane]);
        out_planes[plane] = out[plane].data();
        out_strides[plane] = static_cast<std::ptrdiff_t>(cpu.w[plane]) * 2;
        planes[plane] = static_cast<const std::uint16_t*>(input.data[plane]);
        strides[plane] = input.stride[plane];
    }
    gpu->test_convert(static_cast<int>(side), planes, strides, out_planes, out_strides);
    for (std::size_t plane = 0; plane < 3; ++plane) {
        for (unsigned y = 0; y < cpu.h[plane]; ++y) {
            const auto* const row = reinterpret_cast<const std::uint16_t*>(
                static_cast<const std::uint8_t*>(cpu.data[plane]) + static_cast<std::ptrdiff_t>(y) * cpu.stride[plane]);
            const std::uint16_t* const gpu_row = out[plane].data() + static_cast<std::size_t>(y) * cpu.w[plane];
            for (unsigned x = 0; x < cpu.w[plane]; ++x) {
                if (row[x] != gpu_row[x]) {
                    return "plane " + std::to_string(plane) + " sample (" + std::to_string(x) + ", " +
                           std::to_string(y) + "): libvmaf " + std::to_string(row[x]) + ", the GPU " +
                           std::to_string(gpu_row[x]);
                }
            }
        }
    }
    return {};
}

void HdrScorer::State::check_gpu_conversion(const FramePlanes& reference, const FramePlanes& distorted) {
    const std::size_t sample = bytes_per_sample(static_cast<int>(bit_depth));
    const std::array<const FramePlanes*, 2> frames{&reference, &distorted};
    const std::array<VmafColor, 2> given_colours{colours.source, colours.distorted};
    const std::array<const char*, 2> sides{"the source's", "the test video's"};
    // Run all 4 single-threaded CPU conversions concurrently (first frame + full-code image
    // per side), comparing each against GPU output as it completes.
    struct Case {
        std::size_t side = 0;
        bool made = false;  // True for synthetic full-code image, false for first video frame
        std::unique_ptr<OwnedPicture> input;
        std::future<std::unique_ptr<OwnedPicture>> cpu;  // Declared last so it finishes before `input` is freed.
    };
    std::string difference;
    try {
        std::vector<Case> cases;
        cases.reserve(4);
        for (std::size_t side = 0; side < 2; ++side) {
            for (const bool made : {false, true}) {
                auto input = std::make_unique<OwnedPicture>(library);
                VmafPicture& picture = input->picture;
                check_libvmaf(library.picture_alloc(&picture, VMAF_PIX_FMT_YUV420P, bit_depth,
                                                    static_cast<unsigned>(width), static_cast<unsigned>(height)),
                              "Making a picture for HDR VMAF");
                picture.color = given_colours[side];
                if (made) {
                    fill_every_code(picture);
                } else {
                    fill_picture(picture, *frames[side], sample, {0, 1, 2});
                }
                std::future<std::unique_ptr<OwnedPicture>> cpu =
                    std::async(std::launch::async,
                               [this, side, &picture] { return libvmaf_conversion(library, picture, targets[side]); });
                cases.push_back({side, made, std::move(input), std::move(cpu)});
            }
        }
        for (Case& checked : cases) {
            const std::unique_ptr<OwnedPicture> cpu = checked.cpu.get();
            if (difference.empty()) {
                if (std::string at = conversion_difference(checked.side, checked.input->picture, cpu->picture);
                    !at.empty()) {
                    difference = std::string(sides[checked.side]) +
                                 (checked.made ? " picture of every code" : " first frame") + " differs at " + at;
                }
            }
        }
    } catch (const std::exception& error) {
        difference = error.what();
    }
    if (difference.empty()) {
        logger.info("HDR VMAF's pictures converted on the GPU: the first frame and a picture of every code came out "
                    "as libvmaf's");
        return;
    }
    logger.warning("HDR VMAF's pictures converted on the CPU: the GPU's conversion is not libvmaf's (" + difference +
                   ")");
    gpu_converts = false;
    gpu.reset();  // Release VRAM before constructing the replacement scorer.
    gpu = make_gpu_scorer();
    if (!gpu) {
        start_cpu_features();
        report_place();
    }
    start_converters();

}

HdrScorer::~HdrScorer() = default;

std::size_t HdrScorer::frame_bytes() const { return state_->packed.bytes(); }

void HdrScorer::add(std::span<const std::uint8_t> reference, std::span<const std::uint8_t> distorted) {
    add_planes(state_->packed.planes(reference.data()), state_->packed.planes(distorted.data()));
}

void HdrScorer::add_planes(const FramePlanes& reference, const FramePlanes& distorted) {
    State& s = *state_;
    if (s.gpu_converts && s.given == 0) {
        s.check_gpu_conversion(reference, distorted);
    }
    if (s.gpu_converts) {  // Pass unconverted planes directly to GPU scorer.
        ++s.given;
        ++s.fed;
        s.gpu->add_planes(reference, distorted);
        return;
    }
    Converter& converter = *s.converters[s.given % s.converters.size()];
    if (converter.busy) {  // Drain the oldest in-flight pair in order before reusing this slot.
        converter.busy = false;
        converter.thread.wait();
        s.feed(converter);
    }
    const std::size_t sample = bytes_per_sample(static_cast<int>(s.bit_depth));
    const std::array<const FramePlanes*, 2> frames{&reference, &distorted};
    const std::array<VmafColor, 2> colours{s.colours.source, s.colours.distorted};
    for (std::size_t side = 0; side < 2; ++side) {
        VmafPicture& picture = converter.given[side];
        if (picture.priv == nullptr) {
            check_libvmaf(s.library.picture_alloc(&picture, VMAF_PIX_FMT_YUV420P, s.bit_depth,
                                                  static_cast<unsigned>(s.width), static_cast<unsigned>(s.height)),
                          "Making a picture for HDR VMAF");
            picture.color = colours[side];
        }
        fill_picture(picture, *frames[side], sample, {0, 1, 2});
    }
    ++s.given;
    converter.busy = true;
    converter.thread.run([&s, &converter] { s.convert(converter); });
}

bool HdrScorer::takes_decoded() const {
    const State& s = *state_;
    return s.gpu_converts && s.gpu->shares_decoders();
}

void HdrScorer::add_decoded(GpuFrameStream& reference, int reference_slot, GpuFrameStream& test, int test_slot) {
    State& s = *state_;
    if (!takes_decoded() || s.given == 0) {
        // Download frames on the first pair (for conversion self-test) or whenever not sharing GPU memory.
        const std::size_t bytes = s.packed.bytes();
        s.downloaded.resize(2 * bytes);
        reference.download(reference_slot, {s.downloaded.data(), bytes});
        test.download(test_slot, {s.downloaded.data() + bytes, bytes});
        const FramePlanes reference_planes = s.packed.planes(s.downloaded.data());
        const FramePlanes test_planes = s.packed.planes(s.downloaded.data() + bytes);
        if (takes_decoded()) {
            s.check_gpu_conversion(reference_planes, test_planes);
        }
        if (!takes_decoded()) {  // Self-test disabled GPU conversion, or handover was never active.
            add_planes(reference_planes, test_planes);
            return;
        }
    }
    ++s.given;
    ++s.fed;
    s.gpu->add_decoded(reference, reference_slot, test, test_slot);
}

void HdrScorer::report_place(GpuMetricsReport on_gpu_metrics) {
    state_->on_gpu_metrics = std::move(on_gpu_metrics);
    state_->report_place();
}

void HdrScorer::State::report_place() const {
    if (on_gpu_metrics) {
        const std::vector<std::string> hdr{"vmaf_hdr"};
        on_gpu_metrics(hdr, gpu ? hdr : std::vector<std::string>{});
    }
}

PairScores HdrScorer::finish() {
    State& s = *state_;
    while (s.fed < s.given) {
        Converter& converter = *s.converters[s.fed % s.converters.size()];
        converter.busy = false;
        converter.thread.wait();
        s.feed(converter);
    }
    if (s.gpu) {
        PairScores scores = s.gpu->finish();  // Reported under "vmaf_hdr", rounded to 6 decimals.
        scores.features_on_gpu.emplace_back("vmaf_hdr");
        return scores;
    }
    check_libvmaf(s.library.read_pictures(s.handles.context, nullptr, nullptr, 0), "Finishing HDR VMAF");
    PairScores scores;
    std::vector<double> values;
    for (unsigned frame = 0; frame < s.given; frame += s.step) {
        double score = 0.0;
        const int error = s.library.score_at_index(s.handles.context, s.handles.model, &score, frame);
        if (error != 0) {
            check_libvmaf(error, "Predicting HDR VMAF of frame " + std::to_string(frame));
        }
        scores.frames.push_back(frame);
        values.push_back(to_6_decimals(score));
    }
    scores.by_metric.emplace_back("vmaf_hdr", std::move(values));
    return scores;
}

// ------------------------------------------------------- In-process decoded pass

PairScores score_decoded_hdr(const PairRequest& request, const GpuPlan& plan) {
    const PassRequirements req = pass_requirements(request, plan);
    std::vector<DecodePlan> plans = pair_plans(request, !req.needs_420_chroma);
    // Use vvdec-vulkan for VVC if requested. AMD hands frames over on GPU only when no
    // alongside CPU metrics need host access (pass_may_hand_over); NVIDIA always hands over.
    const StreamChoice choice = plain_streams(plans, request.want_vvdec, req.may_hand_over);
    PairStreams streams(request, std::move(plans), choice);
    GpuFrameStream& test = streams.test();
    GpuFrameStream& reference = streams.reference();
    // Declared after streams so scorers destroy first. Share GPU memory with Vulkan when both
    // decoders share memory (vvdec-vulkan does not).
    const bool may_share = !choice.vvdec.any() && test.shares_gpu_memory_with(reference);
    HdrScorer scorer(plan.width, plan.height, plan.bit_depth, plan.hdr, request.n_subsample,
                     may_share ? &test : nullptr);
    scorer.report_place(plan.on_gpu_metrics);
    const bool in_memory = !scorer.takes_decoded();
    std::optional<BesideScorer> beside;  // Alongside CPU and side scorers sharing the same decoded frames.
    start_beside(beside, plan, request.n_subsample);
    start_side_scorers(beside, request, reference, test, in_memory);
    run_shared_pass(streams, scorer, beside, in_memory, [&](int test_slot, int reference_slot) {
        scorer.add_decoded(reference, reference_slot, test, test_slot);
    });
    PairScores scores = scorer.finish();
    add_beside(scores, beside);
    return scores;
}

}  // namespace vml
