// Probe the render node belonging to the selected Vulkan adapter. A driver
// advertising an encoder for a profile does not necessarily decode it.
#include "vml/decoder_capabilities.h"

#include <fcntl.h>
#include <unistd.h>
#include <va/va.h>
#include <va/va_drm.h>

#include <algorithm>

#include "vml/gpu_choice.h"
#include "vml/vulkan_loader.h"

namespace vml {
namespace {

class Display {
public:
    explicit Display(const std::string& path) : fd_(open(path.c_str(), O_RDWR | O_CLOEXEC)) {
        if (fd_ < 0) return;
        const auto display = vaGetDisplayDRM(fd_);
        int major = 0, minor = 0;
        if (display && vaInitialize(display, &major, &minor) == VA_STATUS_SUCCESS) display_ = display;
    }
    Display(const Display&) = delete;
    Display& operator=(const Display&) = delete;
    ~Display() {
        if (display_) vaTerminate(display_);
        if (fd_ >= 0) close(fd_);
    }

    void probe(VaapiDevice& device) const {
        if (!display_) return;
        const int size = vaMaxNumEntrypoints(display_);
        if (size <= 0) return;
        std::vector<VAEntrypoint> entries(static_cast<std::size_t>(size));
        const auto add = [&](VAProfile profile, const char* codec, int depth) {
            int count = 0;
            if (vaQueryConfigEntrypoints(display_, profile, entries.data(), &count) != VA_STATUS_SUCCESS ||
                count <= 0 || count > size) return;
            const auto end = entries.begin() + count;
            if (std::find(entries.begin(), end, VAEntrypointVLD) == end) return;
            VAConfigAttrib formats{VAConfigAttribRTFormat, 0};
            if (vaGetConfigAttributes(display_, profile, VAEntrypointVLD, &formats, 1) != VA_STATUS_SUCCESS ||
                formats.value == VA_ATTRIB_NOT_SUPPORTED) return;
            const unsigned mask = depth == 10 ? VA_RT_FORMAT_YUV420_10 : VA_RT_FORMAT_YUV420;
            if (formats.value & mask) device.formats.emplace(codec, depth);
        };
        add(VAProfileH264High, "h264", 8);
        add(VAProfileHEVCMain, "hevc", 8);
        add(VAProfileHEVCMain10, "hevc", 10);
        add(VAProfileVP9Profile0, "vp9", 8);
        add(VAProfileVP9Profile2, "vp9", 10);
        add(VAProfileAV1Profile0, "av1", 8);
        add(VAProfileAV1Profile0, "av1", 10);
    }

private:
    int fd_;
    VADisplay display_ = nullptr;
};

}  // namespace

void probe_vaapi(DecodingCapabilities& facts) {
    if (!facts.hwaccels.contains("vaapi")) return;
    const auto adapters = scoring_adapters();
    const auto names = adapter_names(adapters);
    const auto labels = gpu_choice_texts(names);
    const auto choice = chosen_gpu();
    const auto selected = choice ? chosen_among(names, *choice) : std::nullopt;
    for (std::size_t i = 0; i < adapters.size(); ++i) {
        if (choice && selected != i) continue;
        const auto vendor = vendor_of_pci_id(adapters[i].vendor_id);
        if (vendor != GpuVendor::intel && vendor != GpuVendor::amd) continue;
        const auto node = vulkan_render_node(labels[i]);
        if (!node) continue;
        VaapiDevice device{vendor, *node, {}};
        Display(*node).probe(device);
        if (!device.formats.empty()) facts.vaapi.push_back(std::move(device));
    }
}

}  // namespace vml
