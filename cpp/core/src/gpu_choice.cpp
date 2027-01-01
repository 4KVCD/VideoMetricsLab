#include "vml/gpu_choice.h"

#include <algorithm>
#include <utility>

#include "vml/app_log.h"
#include "vml/vulkan_loader.h"
#include "vml/platform/system.h"
#include "vml/python_text.h"

namespace vml {

std::string display_adapter_name(std::string_view name) {
    constexpr std::string_view prefix = "Microsoft Direct3D12 (";
    if (name.starts_with(prefix) && name.ends_with(')') && name.size() > prefix.size() + 1) {
        name.remove_prefix(prefix.size());
        name.remove_suffix(1);
    }
    return std::string(name);
}

std::vector<platform::GpuAdapter> scoring_adapters() {
#ifdef __linux__
    // Settings take effect on the next launch. Keep a single inventory for
    // that process, including CUDA-only machines without a Vulkan ICD.
    static const auto adapters = [] {
        auto result = vulkan_adapters();
        if (std::ranges::none_of(result, [](const auto& d) { return d.vendor_id == platform::nvidia_pci_vendor; })) {
            for (const auto& cuda : visible_cuda_gpus()) {
                if (!cuda.name.empty()) {
                    result.push_back({static_cast<unsigned>(result.size()), platform::nvidia_pci_vendor, cuda.name});
                }
            }
        }
        return result;
    }();
    return adapters;
#else
    return platform::gpu_adapters();
#endif
}

std::vector<std::string> adapter_names(const std::vector<platform::GpuAdapter>& adapters) {
    std::vector<std::string> names;
    names.reserve(adapters.size());
    for (const auto& adapter : adapters) names.push_back(adapter.name);
    return names;
}

std::optional<std::string> chosen_gpu() {
    const std::string name(python_strip(platform::environment_variable(gpu_variable).value_or("")));
    return name.empty() ? std::nullopt : std::optional(name);
}

void choose_gpu(const std::optional<std::string>& name) {
    platform::set_environment_variable(gpu_variable, name ? std::string(python_strip(*name)) : std::string());
}

namespace {

// Indices of entries in `names` matching lower-case `name`.
std::vector<std::size_t> gpus_of_name(const std::vector<std::string>& names, const std::string& name) {
    std::vector<std::size_t> found;
    for (std::size_t index = 0; index < names.size(); ++index) {
        if (ascii_lower(display_adapter_name(names[index])) == name) {
            found.push_back(index);
        }
    }
    return found;
}

// Parses "name #k" (1-based index); returns nullopt if not in that form.
std::optional<std::pair<std::string, std::size_t>> name_and_place(const std::string& text) {
    const std::size_t mark = text.rfind(" #");
    if (mark == std::string::npos || mark + 2 == text.size() || text.size() - mark - 2 > 3) {
        return std::nullopt;
    }
    std::size_t place = 0;
    for (std::size_t at = mark + 2; at < text.size(); ++at) {
        if (text[at] < '0' || text[at] > '9') {
            return std::nullopt;
        }
        place = place * 10 + static_cast<std::size_t>(text[at] - '0');
    }
    return place == 0 ? std::nullopt : std::optional(std::pair(text.substr(0, mark), place));
}

}  // namespace

std::vector<std::string> gpu_choice_texts(const std::vector<std::string>& names) {
    std::vector<std::string> texts;
    for (std::size_t index = 0; index < names.size(); ++index) {
        const std::vector<std::size_t> same = gpus_of_name(names, ascii_lower(names[index]));
        if (same.size() < 2) {
            texts.push_back(names[index]);
        } else {
            const auto place = std::find(same.begin(), same.end(), index) - same.begin() + 1;
            texts.push_back(names[index] + " #" + std::to_string(place));
        }
    }
    return texts;
}

std::vector<std::size_t> gpus_named(const std::vector<std::string>& names, std::string_view chosen) {
    const std::string wanted = ascii_lower(display_adapter_name(python_strip(std::string(chosen))));
    if (wanted.empty()) {
        return {};
    }
    if (const std::vector<std::size_t> same = gpus_of_name(names, wanted); !same.empty()) {
        return {same.front()};
    }
    if (const auto numbered = name_and_place(wanted)) {
        const std::vector<std::size_t> same = gpus_of_name(names, numbered->first);
        if (!same.empty()) {
            return numbered->second <= same.size() ? std::vector<std::size_t>{same[numbered->second - 1]}
                                                   : std::vector<std::size_t>{};
        }
    }
    std::vector<std::size_t> found;
    for (std::size_t index = 0; index < names.size(); ++index) {
        if (ascii_lower(names[index]).find(wanted) != std::string::npos) {
            found.push_back(index);
        }
    }
    return found;
}

std::optional<std::size_t> chosen_among(const std::vector<std::string>& names, std::string_view chosen) {
    const std::vector<std::size_t> found = gpus_named(names, chosen);
    return found.size() == 1 ? std::optional(found.front()) : std::nullopt;
}

std::uint64_t numbered_adapter_luid(const std::string& chosen,
                                    const std::function<std::vector<platform::GpuAdapter>()>& adapters) {
    if (!name_and_place(chosen)) return 0;
    const auto system = adapters();
    const auto index = chosen_among(adapter_names(system), chosen);
    return index ? system[*index].luid : 0;
}

std::optional<std::size_t> chosen_device_among(const std::vector<std::string>& names, std::string_view chosen,
                                               std::uint64_t luid, const std::function<std::uint64_t(std::size_t)>& id_at) {
    if (luid != 0) {
        bool has_ids = false;
        for (std::size_t i = 0; i < names.size(); ++i) {
            const auto id = id_at(i);
            if (id == luid) return i;
            if (id != 0) has_ids = true;
        }
        if (has_ids) return std::nullopt;
    }
    return chosen_among(names, chosen);
}

std::string scoring_gpu(const std::optional<std::string>& chosen, const std::vector<std::string>& names) {
    if (chosen) {
        if (names.empty()) {
            return *chosen;
        }
        const std::optional<std::size_t> index = chosen_among(names, *chosen);
        return index ? names[*index] : std::string();
    }
    std::vector<std::string> sorted = names;  // DirectX lists the main display's first
    std::sort(sorted.begin(), sorted.end());
    return join(sorted, " + ");
}

void resolve_chosen_gpu() {
    const std::optional<std::string> chosen = chosen_gpu();
    if (!chosen) {
        return;
    }
    const auto names = adapter_names(scoring_adapters());
    const std::vector<std::size_t> found = gpus_named(names, *chosen);
    if (found.size() == 1) {
        choose_gpu(gpu_choice_texts(names)[found.front()]);
    } else if (found.size() > 1) {
        app_log::write(app_log::Level::warning, "vml.gpu_choice",
                       "The GPU chosen, " + *chosen +
                           ", is part of more than one GPU's name: no GPU is used for the GPU metrics");
    } else if (!names.empty()) {
        app_log::write(app_log::Level::warning, "vml.gpu_choice",
                       "The GPU chosen, " + *chosen + ", is not one here: no GPU is used for the GPU metrics");
    }
}

std::optional<int> chosen_cuda_device_among(const std::optional<std::string>& chosen,
                                            const std::vector<platform::GpuAdapter>& adapters,
                                            const std::function<std::vector<CudaGpu>()>& cuda_gpus) {
    if (!chosen) {
        return 0;
    }
    std::uint64_t luid = 0;
    if (!adapters.empty()) {
        const auto nvidia = std::ranges::count(adapters, platform::nvidia_pci_vendor, &platform::GpuAdapter::vendor_id);
        const auto index = chosen_among(adapter_names(adapters), *chosen);
        if (!index || adapters[*index].vendor_id != platform::nvidia_pci_vendor || nvidia < 2) {
            return 0;
        }
        luid = adapters[*index].luid;
    }
    const std::vector<CudaGpu> gpus = cuda_gpus();
    std::vector<std::string> names;
    for (const CudaGpu& gpu : gpus) {
        names.push_back(gpu.name);
    }
    const auto id_at = [&](std::size_t i) { return gpus[i].luid; };
    if (const auto found = chosen_device_among(names, *chosen, luid, id_at)) {
        return static_cast<int>(*found);
    }
    return adapters.empty() ? std::optional(0) : std::nullopt;
}

}  // namespace vml
