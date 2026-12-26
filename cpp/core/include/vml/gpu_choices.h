// The GPU/CPU choices a user makes for the metrics: one row per choice in gpu_routes. Settings, options, run files,
// reports, the command line and the options panel all go by this table, so a new choice is a new row
// (docs/ADDING_A_METRIC.md).
#pragma once

#include <array>
#include <cstddef>
#include <string_view>

namespace vml {

// Which GPU/CPU choice a metric follows (MetricDefinition::route_choice).
enum class RouteChoice {
    vmaf, cambi, ciede2000, ms_ssim, structural, psnr, ssim, xpsnr, psnr_hvs, ssimulacra2, butteraugli
};

struct GpuRoute {
    RouteChoice choice;
    std::string_view name;  // "ms_ssim": default_ms_ssim_on_gpu in settings.json, --ms-ssim-on on the command line
    // Inherits VMAF's GPU/CPU choice unless explicitly overridden on the command line,
    // or when loading older settings that predated this route.
    bool follows_vmaf;
};

// In RouteChoice's order.
inline constexpr std::array gpu_routes{
    GpuRoute{RouteChoice::vmaf, "vmaf", true},  // VMAF v0.6.1, NEG, v1 and HDR
    GpuRoute{RouteChoice::cambi, "cambi", true},
    GpuRoute{RouteChoice::ciede2000, "ciede2000", true},
    GpuRoute{RouteChoice::ms_ssim, "ms_ssim", true},
    GpuRoute{RouteChoice::structural, "structural", false},  // 3-SSIM and the HDR (PU21) metrics
    GpuRoute{RouteChoice::psnr, "psnr", true},
    GpuRoute{RouteChoice::ssim, "ssim", true},
    GpuRoute{RouteChoice::xpsnr, "xpsnr", true},
    GpuRoute{RouteChoice::psnr_hvs, "psnr_hvs", true},
    GpuRoute{RouteChoice::ssimulacra2, "ssimulacra2", false},
    GpuRoute{RouteChoice::butteraugli, "butteraugli", false},
};

static_assert(
    [] {
        for (std::size_t i = 0; i < gpu_routes.size(); ++i) {
            if (gpu_routes[i].choice != static_cast<RouteChoice>(i)) {
                return false;
            }
        }
        return true;
    }(),
    "gpu_routes is not in RouteChoice's order");

// One value for each choice.
template <typename Value>
class PerRoute {
public:
    constexpr Value& operator[](RouteChoice choice) { return values_[static_cast<std::size_t>(choice)]; }
    constexpr const Value& operator[](RouteChoice choice) const { return values_[static_cast<std::size_t>(choice)]; }

    bool operator==(const PerRoute&) const = default;

private:
    std::array<Value, gpu_routes.size()> values_{};
};

// Whether each choice is the GPU, as it is by default.
struct GpuChoices : PerRoute<bool> {
    constexpr GpuChoices() {
        for (const GpuRoute& route : gpu_routes) {
            (*this)[route.choice] = true;
        }
    }

    bool operator==(const GpuChoices&) const = default;
};

}  // namespace vml
