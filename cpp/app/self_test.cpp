#include "self_test.h"

#include <QImageReader>
#include <QSslSocket>
#include <QStyle>

#include <algorithm>
#include <cstdio>
#include <filesystem>
#include <optional>
#include <tuple>

#include "app_dialog.h"
#include "vml/backend_probes.h"
#include "vml/cancel.h"
#include "vml/ffmpeg_tools.h"
#include "vml/gpu_checks.h"
#include "vml/gpu_decoders.h"
#include "vml/gpu_frames.h"
#include "vml/isolated.h"
#include "vml/platform/system.h"
#include "vml/python_text.h"
#include "vml/resources.h"
#include "vml/settings.h"
#include "vml/temp_files.h"
#include "vml/vship.h"
#ifdef VML_NATIVE_PLAYBACK
#include "ffmpeg_api.h"
#include "native_dav1d.h"
#include "native_codec.h"
#include "ffmpeg_runtime.h"
#include "native_device.h"
#include "native_presentation.h"
#endif

namespace vml::app {

std::string SelfTestReport::text() const {
    std::string joined;
    for (const std::string& line : lines_) {
        if (!joined.empty()) {
            joined += "\n";
        }
        joined += line;
    }
    return joined;
}

namespace {

// True when running from a packaged release bundle rather than a build directory.
bool packaged() { return packaged_resource_folder().has_value(); }

// Verifies FFmpeg/ffprobe availability and optional zscale filter support.
void check_ffmpeg(SelfTestReport& report, const Settings& settings) {
    const ToolsStatus tools = check_tools(settings);
    if (tools.ok()) {
        report.ok("ffmpeg " + format_version(tools.ffmpeg.version) + " and ffprobe");
        // zscale is only needed for HDR-to-SDR preview stills and FFmpeg playback, not scoring.
        if (ffmpeg_has_zscale(tools.ffmpeg.path) == false) {
            report.warn(missing_zscale_text() + " (" + tools.ffmpeg.path + ")");
        }
    } else {
        for (const std::string& problem : tools.problems()) {
            report.fail(problem);
        }
    }
}

// Verifies Video Compare's native playback libraries, GPU decoders, and presenter.
void check_native_playback(SelfTestReport& report) {
    // Fallback program name (e.g. ffmpeg.exe on Windows).
    const std::string ffmpeg_program = platform::executable_name("ffmpeg");
#ifdef VML_NATIVE_PLAYBACK
    const std::string drawing = NativePresentation::backend();
    const std::string presenter = NativePresentation::module();
    if (const std::optional<std::string> problem = load_ffmpeg_libraries()) {
        report.warn("Native playback unavailable, videos play through " + ffmpeg_program + ": " + *problem);
    } else {
        report.ok("FFmpeg's libraries for native playback (tools/ffmpeg)");
        try {
            const auto device = NativeDevice::shared();
            const std::string decoding = device->hardware() ? native_codec(*device->hardware()).label : drawing;
            const std::vector<std::string> decoders = device->gpu_decoders();
            if (decoders.empty()) {
                report.warn("no " + decoding + " GPU decoders; video decodes in software");
            } else {
                report.ok("GPU decoders on this machine (" + decoding + "): " + join(decoders, ", "));
            }
        } catch (const std::exception& error) {
            report.warn("no " + drawing + " device, videos play through " + ffmpeg_program + ": " + error.what());
        }
        // VVC H.274 film grain synthesis requires libvvdec in the bundled FFmpeg libraries.
        if (avcodec_find_decoder_by_name("libvvdec") == nullptr) {
            report.warn("Video Compare shows VVC videos without their H.274 film grain: these FFmpeg libraries "
                        "have no VVdeC (libvvdec)");
        } else {
            report.ok("VVC film grain in Video Compare (VVdeC, FFmpeg's libvvdec)");
        }
        if (const std::optional<QString> no_dav1d = Dav1dVideo::unavailable()) {
            report.warn("Video Compare cannot decode AV1 in software (" + no_dav1d->toStdString() +
                        "): on a GPU without an AV1 decoder, AV1 videos play through " + ffmpeg_program);
        } else {
            report.ok("AV1 in software in Video Compare, where the GPU has no AV1 decoder (dav1d)");
        }
        if (const std::optional<QString> no_splot = SplotVideo::unavailable()) {
            report.warn("Video Compare cannot decode AV2 (" + no_splot->toStdString() + "): AV2 videos do not play");
        } else {
            report.ok("AV2 in Video Compare (splot)");
        }
    }
    if (const std::optional<QString> problem = NativePresentation::unavailable()) {
        report.warn("Native playback's presenter absent or out of date; videos play through FFmpeg");
    } else {
        report.ok("Native playback's presenter and HDR shader (" + presenter + ")");
    }
#else
    report.warn("Native playback is not built on this system; videos play through " + ffmpeg_program);
#endif
}

void check_qt(SelfTestReport& report, const QApplication& app) {
    // Report loaded Qt platform plugin, style, and image formats to catch missing plugins
    // in trimmed packaged builds.
    std::vector<std::string> formats;
    for (const QByteArray& format : QImageReader::supportedImageFormats()) {
        formats.push_back(format.toStdString());
    }
    std::sort(formats.begin(), formats.end());
    report.ok(std::string("Qt ") + qVersion() + " on '" + QGuiApplication::platformName().toStdString() +
              "', style '" + app.style()->name().toStdString() + "', images: " + join(formats, ", "));
    // Update checks require a Qt TLS backend to reach GitHub over HTTPS.
    if (const QString backend = QSslSocket::activeBackend(); !backend.isEmpty() && QSslSocket::supportsSsl()) {
        report.ok("HTTPS for the update check (Qt's TLS backend '" + backend.toStdString() + "')");
    } else {
        report.warn("no TLS backend in Qt's plugins: the update check cannot ask GitHub");
    }
}

// Verifies in-process GPU and software frame-decoder shared libraries.
void check_frame_decoders(SelfTestReport& report) {
#ifdef _WIN32
    for (const std::string_view backend : {nvidia_decoder, intel_decoder, amd_decoder}) {
        const std::string maker(maker_name(gpu_decoder(backend).vendor));
        const std::string name = platform::shared_library_name(std::string(gpu_decoder(backend).library));
        if (const std::optional<std::string> why = decoder_unavailable_reason(backend)) {
            report.warn(maker + " frame decoder unavailable (" + *why +
                        "); FFmpeg decodes the GPU metrics' videos");
        } else {
            report.ok(maker + " frame decoder for the GPU metrics (" + name + ")");
        }
    }
    // Windows-only vvdec-vulkan GPU VVC decoder.
    if (const std::optional<std::string> why = decoder_unavailable_reason(vvdec_decoder)) {
        report.warn("VVC decoder on the GPU unavailable (" + *why + "); VVdeC decodes VVC on the CPU");
    } else {
        report.ok("VVC decoder on the GPU (vvdec-vulkan, " +
                  platform::shared_library_name(std::string(gpu_decoder(vvdec_decoder).library)) + ")");
    }
#endif
#ifdef __APPLE__
    // VideoToolbox decoding via the bundled FFmpeg and software_frames libraries.
    if (const auto [codecs, why] = decoder_codecs(apple_decoder); !codecs.empty()) {
        report.ok("Apple frame decoder for the GPU metrics (VideoToolbox, " +
                  platform::shared_library_name("software_frames") + "): " + join(codecs, ", "));
    } else {
        report.warn("Apple frame decoder unavailable (" + why + "); FFmpeg's pipes carry VideoToolbox's pictures");
    }
#endif
    // software_frames links against bundled FFmpeg and dav1d, so its codec list verifies all of them.
    const std::string software = platform::shared_library_name("software_frames");
    const auto [codecs, why] = software_codecs();
    if (!codecs.empty()) {
        report.ok("software frame decoder (" + software + "): " + join(codecs, ", "));
    } else {
        report.warn("software frame decoder absent (" + software + ": " + why +
                    "); FFmpeg's pipes carry the videos it decodes in software");
    }
}

void check_isolation(SelfTestReport& report) {
    // Verify isolated subprocess spawning (used to sandbox GPU libraries).
    try {
        const CancelToken cancel;
        const nlohmann::json child = run_isolated("process-id", "a child process", nlohmann::json::object(),
                                                  [](const nlohmann::json&) {}, cancel);
        report.ok("GPU libraries run in a process of their own (started process " + child.dump() + ")");
    } catch (const std::exception& error) {
        report.fail(std::string("no process for the GPU libraries could be started: ") + error.what());
    }
}

// Probes bundled Vship builds, GPU VMAF, and GPU VMAF v1 backends.
void check_gpu_metrics(SelfTestReport& report) {
    // Bypass cached probe results so self-test always reflects the live GPU state.
    forget_gpu_checks();
    // Only probe HIP on AMD GPUs and CUDA on NVIDIA GPUs.
    std::optional<GpuVendor> maker;
    std::optional<VshipBuild> fallback;
    for (const VshipBuild build : bundled_vship_builds()) {
        if (fallback == build) continue;  // The automatic probe already ran this engine.
        if ((build == VshipBuild::hip && maker != GpuVendor::amd) ||
            (build == VshipBuild::cuda && maker != GpuVendor::nvidia)) {
            continue;
        }
        const auto [vship_device, vship_reason] = detect_vship_device(build, gpu_probes_token());
        if (vship_device) {
            maker = vship_device->vendor;
            const auto actual = vship_device->build;
            if (actual != build) fallback = actual;
            report.ok(vship_build_name(*vship_device) + " GPU metrics (" + vship_build_api(actual) + ": " +
                      vship_device->name + ")");
        } else {
            report.warn(std::string(vship_build_label(build)) + " " + vship_build_api(build) +
                        " unavailable (" + vship_reason + ")");
        }
    }

    const GpuVmafBackend vmaf = gpu_vmaf_backend(gpu_probes_token());
    if (vmaf.backend != GpuApi::none) {
        report.ok("VMAF on the GPU (" + vmaf.text + ")");
    } else {
        report.warn("VMAF on the GPU unavailable; the CPU is used (" + vmaf.text + ")");
    }
    const V1Probe v1 = v1_available(gpu_probes_token());
    if (v1.available) {
        report.ok("VMAF v1 with the GPU (" + v1.text + ")");
    } else {
        report.warn("VMAF v1 with the GPU unavailable; the CPU is used (" + v1.text + ")");
    }
}

}  // namespace

SelfTestReport self_test(const QApplication& app, const Settings& settings) {
    SelfTestReport report(std::string("VideoMetricsLab ") + VML_VERSION + " self-test (C++, Qt " + qVersion() + ")");
    report.note(std::string("packaged build: ") + (packaged() ? "yes" : "no, running from the build folder"));

    check_ffmpeg(report, settings);
    check_native_playback(report);
    check_qt(report, app);
    check_frame_decoders(report);
    check_isolation(report);
    check_gpu_metrics(report);
    return report;
}

int run_self_test(const QApplication& app, const Settings& settings, bool quiet) {
    const SelfTestReport report = self_test(app, settings);
    // Print to stdout and save to file (GUI-subsystem builds have no console; CI runs with --quiet).
    std::fputs((report.text() + "\n").c_str(), stdout);
    std::optional<std::filesystem::path> destination = Settings::file().parent_path() / "self-test.txt";
    try {
        // Include trailing newline for clean terminal output on macOS/Linux.
        write_file_whole(*destination, report.text() + "\n");
    } catch (const std::runtime_error&) {
        destination.reset();
    }
    if (!quiet) {
        Message message;
        message.kind = report.failed() ? MessageKind::failure : MessageKind::information;
        message.title = QStringLiteral("Self-test");
        message.text = QString::fromStdString(report.text()) +
                       (destination ? QStringLiteral("\n\nSaved to %1").arg(QString::fromStdString(platform::path_text(*destination)))
                                    : QString());
        show_message(nullptr, message);
    }
    return report.failed() ? 1 : 0;
}

}  // namespace vml::app
