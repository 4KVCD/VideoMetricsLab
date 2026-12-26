// Appended to tests/app/native_pool_test.cpp on the Mac, for one local build only.
#include <CoreVideo/CoreVideo.h>

#include <QCryptographicHash>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <fstream>
#include <iterator>
#include <map>

#include "ffmpeg_api.h"
#include "native_decoder.h"
#include "native_device.h"
#include "vml/ffprobe.h"

namespace vml::app {
static QString pixels(NativeDevice&, const NativeFrame& f) {
    CVPixelBufferLockBaseAddress(f.picture, kCVPixelBufferLock_ReadOnly);
    QCryptographicHash hash(QCryptographicHash::Sha256);
    for (std::size_t plane = 0; plane < CVPixelBufferGetPlaneCount(f.picture); ++plane) {
        const auto* base = static_cast<const char*>(CVPixelBufferGetBaseAddressOfPlane(f.picture, plane));
        const std::size_t pitch = CVPixelBufferGetBytesPerRowOfPlane(f.picture, plane);
        const std::size_t bytes = static_cast<std::size_t>(f.width) * (f.ten_bit ? 2 : 1);
        for (int y = 0; y < f.height / (plane == 0 ? 1 : 2); ++y) {
            hash.addData(QByteArrayView(base + static_cast<std::size_t>(y) * pitch, static_cast<qsizetype>(bytes)));
        }
    }
    CVPixelBufferUnlockBaseAddress(f.picture, kCVPixelBufferLock_ReadOnly);
    return QString::fromLatin1(hash.result().toHex());
}
// One video (SEEK_CLIP, described by SEEK_CLIP.json). SEEK_VERIFY: every sought picture and the three after it have the
// pixels and time of the same picture decoded from the start in order. Else: times each jump.
TEST(Seeking, Clip) {
    const auto err = load_ffmpeg_libraries();
    ASSERT_FALSE(err) << err.value_or("");
    auto device = NativeDevice::shared();
    using Clock = std::chrono::steady_clock;
    const std::string path = qEnvironmentVariable("SEEK_CLIP").toStdString();
    const bool verify = qEnvironmentVariableIsSet("SEEK_VERIFY");
    const int count = qEnvironmentVariableIntValue("SEEK_FRAMES");
    std::ifstream in(path + ".json");
    std::string json((std::istreambuf_iterator<char>(in)), {});
    FrameComparison c;
    c.frame_count = count;
    c.source_info = video_info_from_probe(path, json);
    if (qEnvironmentVariableIsSet("CHECK_CPU")) c.source_info.monochrome_h264 = true;
    c.distorted_info = c.source_info;
    c.fps = c.source_info.fps;
    const auto at = [&](int n) { return int(std::llround(n * 1000. / c.fps)); };
    const auto number = [&](const NativeFramePtr& f) { return int(std::llround(f->time_ns * c.fps / 1e9)); };
    const auto next = [&](FfmpegNativeVideo& v, int least) {
        NativeFramePtr f;
        const auto until = Clock::now() + std::chrono::seconds(6);
        while (!f && Clock::now() < until) {
            if (!v.seeking()) {
                f = v.try_pull();
                if (f && number(f) < least) f = nullptr;
            }
            if (!f) QThread::yieldCurrentThread();
        }
        return f;
    };
    std::map<int, std::pair<std::int64_t, QString>> truth;
    if (verify) {
        FfmpegNativeVideo all(device, c, FrameSide::source, {}, 0);
        all.start();
        for (int n = 0; n < count; ++n) {
            auto f = next(all, n);
            ASSERT_TRUE(f) << n << all.poll().error.value_or("").toStdString();
            ASSERT_EQ(number(f), n);
            truth[n] = {f->time_ns, pixels(*device, *f)};
        }
        all.cancel();
        all.wait();
    }
    FfmpegNativeVideo video(device, c, FrameSide::source, {}, 0);
    video.start();
    ASSERT_TRUE(next(video, 0));
    std::vector<int> targets;
    for (int i = 0; i < (verify ? 120 : 40); ++i) targets.push_back((i * 137 + 61) % (count - 4));
    int compared = 0;
    double total = 0;
    std::vector<double> times;
    for (std::size_t i = 0; i < targets.size(); ++i) {
        const int target = targets[i];
        if (verify && i % 3 == 1) {
            // A seek further on that this one interrupts, at varying moments of its decoding.
            video.seek(at(std::min(count - 1, target + 25)));
            const auto until = Clock::now() + std::chrono::microseconds(300 * (i % 40));
            while (Clock::now() < until) QThread::yieldCurrentThread();
        }
        const auto begin = Clock::now();
        video.seek(at(target));
        auto f = next(video, 0);
        times.push_back(std::chrono::duration<double, std::milli>(Clock::now() - begin).count());
        total += times.back();
        ASSERT_TRUE(f) << target << video.poll().error.value_or("").toStdString();
        ASSERT_EQ(number(f), target);
        if (!verify) continue;
        for (int n = target; n < target + 4; ++n) {
            if (n > target) f = next(video, n);
            ASSERT_TRUE(f) << n;
            ASSERT_EQ(number(f), n);
            ASSERT_EQ(f->time_ns, truth.at(n).first) << target << " " << n;
            ASSERT_EQ(pixels(*device, *f), truth.at(n).second) << target << " " << n;
            ++compared;
        }
    }
    const auto end = video.poll();
    if (end.decoding) printf("DECODER %s %s\n", qPrintable(end.decoding->decoder), qPrintable(end.decoding->gpu.value_or("cpu")));
    std::sort(times.begin(), times.end());
    printf("RESULT %s compared %d mean %.2f ms median %.2f ms slowest %.2f ms\n", path.substr(path.rfind('/') + 1).c_str(),
           compared, total / times.size(), times[times.size() / 2], times.back());
    video.cancel();
    video.wait();
}
}
