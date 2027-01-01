// Probe input bytes and GPU selection from simulated device lists.
#include "vml/vmaf_vulkan.h"

#include <gtest/gtest.h>

#include <array>
#include <optional>
#include <string>

#include "reference.h"
#include "test_scopes.h"
#include "vml/gpu_choice.h"
#include "vml/sha256.h"

namespace vml {
namespace {

using Json = nlohmann::json;

std::string sha256_of(const std::vector<std::uint8_t>& bytes) {
    Sha256 digest;
    digest.update(bytes.data(), bytes.size());
    return digest.hexdigest();
}

// The probe's frames are vulkan.json's, byte for byte, at each size and depth.
TEST(VmafVulkan, ProbeFramesAreThePythonApps) {
    const Json reference = test::load_reference("vulkan.json");
    test::check_rows(reference, "cases", 3, [](const Json& expected) {
        const int width = expected.at("width").get<int>(), height = expected.at("height").get<int>();
        const int bits = expected.at("bits").get<int>();
        SCOPED_TRACE(std::to_string(width) + "x" + std::to_string(height) + ", " + std::to_string(bits) + "-bit");
        const int count = expected.at("count").get<int>();
        ASSERT_GT(count, 0);
        const auto size = static_cast<std::size_t>(count);
        const auto& originals = expected.at("reference");
        const auto& distorted = expected.at("distorted");
        ASSERT_EQ(originals.size(), size);
        ASSERT_EQ(distorted.size(), size);
        const VulkanProbeFrames frames = vulkan_probe_frames(bits, count, width, height);
        ASSERT_EQ(frames.reference.size(), size);
        ASSERT_EQ(frames.distorted.size(), size);
        for (std::size_t i = 0; i < frames.reference.size(); ++i) {
            EXPECT_EQ(sha256_of(frames.reference[i]), originals.at(i).get<std::string>()) << "frame " << i;
            EXPECT_EQ(sha256_of(frames.distorted[i]), distorted.at(i).get<std::string>()) << "frame " << i;
        }
    });
}

std::optional<int> selected_index(const std::vector<VulkanDevice>& found, const std::optional<std::string>& name) {
    // A numeric override takes priority over the saved choice.
    const test::ScopedVariable override_index("VML_VMAF_VULKAN_DEVICE", "");
    const test::ScopedVariable previous(gpu_variable, "previous selection");
    choose_gpu(name);
    const auto no_adapters = [] { return std::vector<platform::GpuAdapter>{}; };
    if (const auto device = chosen_vulkan_device(found, [](int) { return 0; }, no_adapters)) return device->index;
    return std::nullopt;
}

// The GPU chosen (gpu_choice.h) is found by its whole name or a part of one,
// in any case, a whole name first; VMAF runs on it, and on no GPU (the CPU)
// when Vulkan lists none of that name or cannot use it: not on another GPU,
// which the choice may keep free.
TEST(VmafVulkan, VmafRunsOnTheGpuChosen) {
    EXPECT_EQ(chosen_among({"AMD Radeon(TM) Graphics", "NVIDIA GeForce RTX 5090"}, "nvidia geforce rtx 5090"), 1u);
    EXPECT_EQ(chosen_among({"AMD Radeon(TM) Graphics", "NVIDIA GeForce RTX 5090"}, " radeon "), 0u);
    EXPECT_EQ(chosen_among({"Intel(R) Arc(TM) Graphics 2", "Intel(R) Arc(TM) Graphics"}, "Intel(R) Arc(TM) Graphics"),
              1u);
    EXPECT_EQ(chosen_among({"AMD Radeon(TM) Graphics"}, "titan"), std::nullopt);
    EXPECT_EQ(chosen_among({"AMD Radeon(TM) Graphics"}, ""), std::nullopt);

    const std::vector<VulkanDevice> found{{0, "llvmpipe", 0x10005, 4, true},
                                          {1, "AMD Radeon(TM) Graphics", 0x1002, 1, true},
                                          {2, "NVIDIA GeForce RTX 5090", 0x10DE, 2, true},
                                          {3, "Intel(R) UHD Graphics 770", 0x8086, 1, false}};
    EXPECT_EQ(selected_index(found, std::nullopt), 2);  // Prefer the discrete card even when listed later.
    EXPECT_EQ(selected_index(found, "Radeon"), 1);
    EXPECT_EQ(selected_index(found, "titan"), std::nullopt);
    EXPECT_EQ(selected_index(found, "Intel(R) UHD Graphics 770"), std::nullopt);  // Unusable.
}

// A part of a name that two GPUs have names neither: each API lists the GPUs
// in its own order (DirectX's, Vulkan's, Vship's discrete-first), and the
// first of each that has it could be a different GPU (D3D11VA decoding on the
// Radeon iGPU while VMAF scores on the Radeon card). A whole name still names
// its GPU.
TEST(VmafVulkan, APartOfTwoGpusNamesNamesNeither) {
    const std::vector<std::string> directx{"AMD Radeon RX 7900 XTX", "AMD Radeon(TM) Graphics"};
    EXPECT_EQ(gpus_named(directx, "radeon"), (std::vector<std::size_t>{0, 1}));
    EXPECT_EQ(chosen_among(directx, "radeon"), std::nullopt);
    EXPECT_EQ(chosen_among(directx, "amd radeon(tm) graphics"), 1u);
    EXPECT_EQ(chosen_among(directx, "7900"), 0u);

    const std::vector<VulkanDevice> found{{0, "AMD Radeon(TM) Graphics", 0x1002, 1, true},
                                          {1, "AMD Radeon RX 7900 XTX", 0x1002, 2, true}};
    EXPECT_EQ(selected_index(found, "radeon"), std::nullopt);
}

// NVIDIA's decoder and libvmaf's CUDA code use the NVIDIA GPU chosen, by
// CUDA's number for it, where there are two: they took CUDA's first GPU
// whatever was chosen. With one NVIDIA GPU, or none chosen, or another
// maker's GPU chosen, CUDA's first, as before, without asking CUDA; an
// NVIDIA GPU CUDA does not list (CUDA_VISIBLE_DEVICES) is no CUDA GPU at all.
TEST(VmafVulkan, WslDeviceNamesMatchAcrossCudaAndVulkan) {
    const std::string wrapped = "Microsoft Direct3D12 (NVIDIA GeForce RTX 5090)";
    const std::string card = "NVIDIA GeForce RTX 5090";
    EXPECT_EQ(chosen_among({wrapped, "Intel(R) Graphics"}, card), 0);
    EXPECT_EQ(chosen_among({"Other", card}, wrapped), 1);
    EXPECT_EQ(chosen_among({wrapped, wrapped}, card + " #2"), 1);
    EXPECT_EQ(display_adapter_name("Intel(R) Graphics"), "Intel(R) Graphics");
    EXPECT_FALSE(chosen_among({"Other"}, wrapped));
}

TEST(VmafVulkan, NvidiasDecoderAndCudaUseTheNvidiaGpuChosen) {
    const std::vector<platform::GpuAdapter> two{{0, 0x10DE, "NVIDIA GeForce RTX 5090"},
                                                {1, 0x1002, "AMD Radeon(TM) Graphics"},
                                                {2, 0x10DE, "NVIDIA GeForce RTX 3070"}};
    int asked = 0;
    const auto cuda = [&asked] {
        ++asked;
        return std::vector<CudaGpu>{{"NVIDIA GeForce RTX 5090"}, {"NVIDIA GeForce RTX 3070"}};
    };
    EXPECT_EQ(chosen_cuda_device_among("NVIDIA GeForce RTX 3070", two, cuda), 1);
    EXPECT_EQ(chosen_cuda_device_among("NVIDIA GeForce RTX 5090", two, cuda), 0);
    EXPECT_EQ(asked, 2);
    EXPECT_EQ(chosen_cuda_device_among(std::nullopt, two, cuda), 0);
    EXPECT_EQ(chosen_cuda_device_among("AMD Radeon(TM) Graphics", two, cuda), 0);
    const std::vector<platform::GpuAdapter> one{{0, 0x1002, "AMD Radeon(TM) Graphics"},
                                                {1, 0x10DE, "NVIDIA GeForce RTX 3070"}};
    EXPECT_EQ(chosen_cuda_device_among("NVIDIA GeForce RTX 3070", one, cuda), 0);
    EXPECT_EQ(asked, 2);  // CUDA not started for these
    // Two of one name: the place among them, in CUDA's order
    const std::vector<platform::GpuAdapter> same{{0, 0x10DE, "NVIDIA GeForce RTX 3070"},
                                                 {1, 0x10DE, "NVIDIA GeForce RTX 3070"}};
    const auto both = [] { return std::vector<CudaGpu>{{"NVIDIA GeForce RTX 3070"}, {"NVIDIA GeForce RTX 3070"}}; };
    EXPECT_EQ(chosen_cuda_device_among("NVIDIA GeForce RTX 3070 #2", same, both), 1);
    EXPECT_EQ(chosen_cuda_device_among("NVIDIA GeForce RTX 3070 #1", same, both), 0);
    // Hidden from CUDA: none, not CUDA's first
    const auto hidden = [] { return std::vector<CudaGpu>{{"NVIDIA GeForce RTX 5090"}}; };
    EXPECT_EQ(chosen_cuda_device_among("NVIDIA GeForce RTX 3070", two, hidden), std::nullopt);
    // No system list (Linux): CUDA's own, else its first
    EXPECT_EQ(chosen_cuda_device_among("rtx 3070", {}, cuda), 1);
    EXPECT_EQ(chosen_cuda_device_among("radeon", {}, cuda), 0);
}

// Two NVIDIA cards of one name: "#2" is DirectX's second, and CUDA, which
// lists the one it takes for the fastest first, may list it first. Matched
// by the card's LUID, the decoder and CUDA VMAF use that very card, the one
// DirectX and Vulkan VMAF use (#215's review); by the place among the name
// only where the driver says no LUIDs.
TEST(VmafVulkan, CudaFindsTheCardChosenByItsLuid) {
    const std::vector<platform::GpuAdapter> same{{0, 0x10DE, "NVIDIA GeForce RTX 3070", 0x1111},
                                                 {1, 0x10DE, "NVIDIA GeForce RTX 3070", 0x2222}};
    const auto swapped = [] {
        return std::vector<CudaGpu>{{"NVIDIA GeForce RTX 3070", 0x2222}, {"NVIDIA GeForce RTX 3070", 0x1111}};
    };
    EXPECT_EQ(chosen_cuda_device_among("NVIDIA GeForce RTX 3070 #2", same, swapped), 0);
    EXPECT_EQ(chosen_cuda_device_among("NVIDIA GeForce RTX 3070 #1", same, swapped), 1);
    // The card chosen hidden from CUDA (CUDA_VISIBLE_DEVICES): none, not the other of its name.
    const auto other = [] { return std::vector<CudaGpu>{{"NVIDIA GeForce RTX 3070", 0x2222}}; };
    EXPECT_EQ(chosen_cuda_device_among("NVIDIA GeForce RTX 3070 #1", same, other), std::nullopt);
    // No LUIDs from the driver: by the place among the name, as before.
    const auto unsaid = [] { return std::vector<CudaGpu>{{"NVIDIA GeForce RTX 3070"}, {"NVIDIA GeForce RTX 3070"}}; };
    EXPECT_EQ(chosen_cuda_device_among("NVIDIA GeForce RTX 3070 #2", same, unsaid), 1);
}

TEST(VmafVulkan, NumberedCardsKeepTheirIdentityWhenVulkanReordersThem) {
    const test::ScopedVariable override_index("VML_VMAF_VULKAN_DEVICE", "");
    const test::ScopedVariable choice(gpu_variable, "Radeon #2");
    const auto settings = [] {
        return std::vector<platform::GpuAdapter>{{0, 0x1002, "Radeon", 11}, {1, 0x1002, "Radeon", 22}};
    };
    std::vector<VulkanDevice> devices{{0, "Radeon", 0x1002, 2, true}, {1, "Radeon", 0x1002, 2, true}};
    std::array<std::uint64_t, 2> ids{22, 11};
    const auto selected = [&] {
        const auto card = chosen_vulkan_device(devices, [&](int i) { return ids.at(static_cast<std::size_t>(i)); }, settings);
        return card ? card->index : -1;
    };
    EXPECT_EQ(selected(), 0);
    devices[0].usable = false;
    EXPECT_EQ(selected(), -1);
    devices[0].usable = true;
    ids[0] = 0;  // The requested adapter is hidden, but another adapter reports an ID.
    EXPECT_EQ(selected(), -1);
    ids[1] = 0;  // No driver IDs. Preserve the existing ordinal fallback.
    EXPECT_EQ(selected(), 1);
    ids = {22, 11};
    {
        const test::ScopedVariable plain(gpu_variable, "Radeon");
        EXPECT_EQ(selected(), 0);
    }
    const test::ScopedVariable forced("VML_VMAF_VULKAN_DEVICE", "1");
    EXPECT_EQ(selected(), 1);
}

// Of two GPUs of one name (two RTX 3070s), the second can be chosen: the
// choice saved is the name and its place among them. Without adapter IDs,
// match the place in the local list. A name alone is the first of that name, as it was.
TEST(VmafVulkan, TheSecondOfTwoGpusOfOneNameCanBeChosen) {
    const std::vector<std::string> directx{"NVIDIA GeForce RTX 3070", "AMD Radeon(TM) Graphics",
                                           "NVIDIA GeForce RTX 3070"};
    EXPECT_EQ(gpu_choice_texts(directx), (std::vector<std::string>{"NVIDIA GeForce RTX 3070 #1",
                                                                   "AMD Radeon(TM) Graphics",
                                                                   "NVIDIA GeForce RTX 3070 #2"}));
    EXPECT_EQ(chosen_among(directx, "nvidia geforce rtx 3070 #2"), 2u);
    EXPECT_EQ(chosen_among(directx, "NVIDIA GeForce RTX 3070 #1"), 0u);
    EXPECT_EQ(chosen_among(directx, "NVIDIA GeForce RTX 3070"), 0u);
    EXPECT_EQ(chosen_among(directx, "NVIDIA GeForce RTX 3070 #3"), std::nullopt);
    EXPECT_EQ(chosen_among(directx, "rtx 3070"), std::nullopt);  // a part of two names
    EXPECT_EQ(chosen_among({"NVIDIA GeForce RTX 3070"}, "NVIDIA GeForce RTX 3070 #1"), 0u);

    std::vector<VulkanDevice> found{{0, "NVIDIA GeForce RTX 3070", 0x10DE, 2, true},
                                    {1, "AMD Radeon(TM) Graphics", 0x1002, 1, true},
                                    {2, "NVIDIA GeForce RTX 3070", 0x10DE, 2, true}};
    EXPECT_EQ(selected_index(found, "NVIDIA GeForce RTX 3070 #2"), 2);
    found[0].usable = false;  // Still #1, so the other card keeps its number.
    EXPECT_EQ(selected_index(found, "NVIDIA GeForce RTX 3070 #2"), 2);
    EXPECT_EQ(selected_index(found, "NVIDIA GeForce RTX 3070 #1"), std::nullopt);
}

}  // namespace
}  // namespace vml
