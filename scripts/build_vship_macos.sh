#!/bin/bash
# Builds what the GPU metrics run on, on macOS (arm64): Vulkan on Metal and
# Vship's Vulkan build for it, as scripts/build_vship_vulkan.ps1 builds
# Windows' Vship. Into resources/tools:
#
#   vulkan/libvulkan.1.dylib     Khronos' Vulkan loader, built from its SDK tag
#   vulkan/libMoltenVK.dylib     MoltenVK, Khronos' Vulkan on Metal (its release)
#   vulkan/MoltenVK_icd.json     the loader's manifest for it
#   vulkan/licenses/             their licences (Apache 2.0)
#   vship/vulkan/libvship.dylib  Vship-fast, linked to the loader
#   vship/vship51/libvship.dylib stock Vship 5.1.2, patched for MoltenVK: the
#                                app's second try when Vship-fast fails on
#                                the GPU, before the CPU
#
# The app points the loader at MoltenVK (VK_DRIVER_FILES) before Vship loads
# it (cpp/core/src/vulkan_loader.cpp). macOS has no Vulkan of its own, and MoltenVK
# is a portability driver, which Vship asks for (its instance enables
# VK_KHR_portability_enumeration on Apple), so the loader is needed: MoltenVK
# alone does not have that extension.
#
# Vship-fast's SPIR-V is the committed libvshipSpvShaders, as on Windows: it
# runs on MoltenVK as it is (its shaders avoid what SPIRV-Cross, which
# MoltenVK turns SPIR-V into Metal with, mistranslates, and it rewrites them
# for Metal as they load; Vship-fast's README, "Apple GPUs (MoltenVK)").
#
# Stock Vship 5.1.2 does not run on MoltenVK as it is: SPIRV-Cross mistranslates
# a byte pointer plus an offset taken as another type's pointer in two of its
# shaders, so no pipeline could be made ("reinterpret_cast from 'uchar' to
# 'ulong' is not allowed"). scripts/patches/vship-moltenvk-addresses.patch
# does that arithmetic on the address as an integer instead (the same memory),
# and those two are compiled again with Slang's release compiler: the build
# macOS shipped before Vship-fast (v2.2's 327e118). Its notice is v5.1.2's own
# LICENSE (resources/tools/vship/licenses/LICENSE.vship-5.1.2.txt): Vship's
# MIT NON-AI licence as it was then, without the later clauses 1a and 1b
# (VshipAPI.h, VshipColor.h and compiled binaries exempt from clause 1).
#
# Not committed (.gitignore): the release script runs this.
#
#     scripts/build_vship_macos.sh
#
# Needs git, curl, CMake, Ninja and the Command Line Tools' clang.
set -euo pipefail
. "$(dirname "$0")/tools.sh"

vship_url="$(pin vship_fast_url)"
vship_commit="$(pin vship_fast_commit)"
vship51_commit="$(pin vship51_commit)"
slang_url="$(pin macos_slang_url)"
slang_sha256="$(pin macos_slang_sha256)"
vulkan_headers_url="$(pin vulkan_headers_url)"
vulkan_headers_commit="$(pin vulkan_headers_commit)"
vulkan_loader_url="$(pin macos_vulkan_loader_url)"
vulkan_loader_commit="$(pin macos_vulkan_loader_commit)"
moltenvk_version="$(pin macos_moltenvk_version)"
moltenvk_url="$(pin macos_moltenvk_url)"
moltenvk_sha256="$(pin macos_moltenvk_sha256)"

vulkan_out="$project/resources/tools/vulkan"
vship_out="$project/resources/tools/vship/vulkan"
vship51_out="$project/resources/tools/vship/vship51"
work="$(mktemp -d "${TMPDIR:-/tmp}/vship-macos-XXXXXX")"
trap 'rm -rf "$work"' EXIT

without_files=(--filter=blob:none --no-checkout)
checkout "$vship_url" "$vship_commit" "$work/Vship" "${without_files[@]}"
# Vship-fast's history holds stock v5.1.2 (its perf-metrics branch grew from
# it), so both come from GitHub: codeberg.org, Vship's own home, can be gone
# from DNS (2026-11-18), which stopped the package build.
checkout "$vship_url" "$vship51_commit" "$work/Vship51" "${without_files[@]}"
checkout "$vulkan_headers_url" "$vulkan_headers_commit" "$work/Vulkan-Headers" "${without_files[@]}"
checkout "$vulkan_loader_url" "$vulkan_loader_commit" "$work/Vulkan-Loader" "${without_files[@]}"
fetch "$moltenvk_url" "$moltenvk_sha256" "$work/MoltenVK-macos.tar"
tar -xf "$work/MoltenVK-macos.tar" -C "$work"
fetch "$slang_url" "$slang_sha256" "$work/slang.tar.gz"
mkdir -p "$work/slang" && tar -xzf "$work/slang.tar.gz" -C "$work/slang"

# The loader.
cmake -S "$work/Vulkan-Headers" -B "$work/headers" -G Ninja -DCMAKE_INSTALL_PREFIX="$work/prefix" > /dev/null
cmake --install "$work/headers" > /dev/null
cmake -S "$work/Vulkan-Loader" -B "$work/loader" -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH="$work/prefix" \
    -DCMAKE_OSX_ARCHITECTURES=arm64 -DCMAKE_OSX_DEPLOYMENT_TARGET="$deployment_target" -DBUILD_TESTS=OFF \
    > "$work/loader.log" || { tail -30 "$work/loader.log" >&2; exit 1; }
cmake --build "$work/loader" > "$work/loader-build.log" || { tail -30 "$work/loader-build.log" >&2; exit 1; }

# Only the dylib of vship51: Windows' libvship.dll, committed, shares the
# folder.
rm -rf "$vulkan_out"
rm -f "$vship51_out/libvship.dylib"
mkdir -p "$vulkan_out/licenses" "$vship_out" "$vship51_out"
cp "$(find "$work/loader/loader" -name 'libvulkan.1.*.dylib' -type f | head -1)" "$vulkan_out/libvulkan.1.dylib"
install_name_tool -id @rpath/libvulkan.1.dylib "$vulkan_out/libvulkan.1.dylib" 2>/dev/null
# MoltenVK's universal build, its Apple silicon half.
lipo -thin arm64 "$work/MoltenVK/MoltenVK/dynamic/dylib/macOS/libMoltenVK.dylib" -output "$vulkan_out/libMoltenVK.dylib"
cat > "$vulkan_out/MoltenVK_icd.json" <<'EOF'
{
    "file_format_version": "1.0.0",
    "ICD": {
        "library_path": "./libMoltenVK.dylib",
        "api_version": "1.4.0",
        "is_portability_driver": true
    }
}
EOF
cp "$work/MoltenVK/LICENSE" "$vulkan_out/licenses/LICENSE.moltenvk.txt"
cp "$work/Vulkan-Loader/LICENSE.txt" "$vulkan_out/licenses/LICENSE.vulkan-loader.txt"

# Vship-fast, its shaders embedded as the Makefile embeds them.
cd "$work/Vship"
clang++ src/Vulkan/spvFileToCppHeader.cpp -std=c++17 -O2 -o shaderEmbedder
./shaderEmbedder libvshipSpvShaders include/libvshipSpvShaders.hpp
version=()
for part in MAJOR MINOR MINORMINOR; do
    version+=("$(sed -n "s/^VSHIP_VERSION_$part=\([0-9]*\)/\1/p" Makefile)")
done
# The Makefile's Vulkan flags, its -ffp-contract=off among them.
clang++ src/VshipLib.cpp -DVSHIP_VERSION_MAJOR="${version[0]}" -DVSHIP_VERSION_MINOR="${version[1]}" \
    -DVSHIP_VERSION_MINORMINOR="${version[2]}" -std=c++17 -I include -I "$work/Vulkan-Headers/include" -DNDEBUG -O3 \
    -DVULKANBUILD -w -arch arm64 -mmacosx-version-min="$deployment_target" -ffp-contract=off -fPIC -shared \
    "$vulkan_out/libvulkan.1.dylib" -install_name @rpath/libvship.dylib -Wl,-rpath,@loader_path/../../vulkan \
    -o "$vship_out/libvship.dylib"

# Stock Vship 5.1.2, its two shaders compiled again from the patched source.
cd "$work/Vship51"
if ! cmp -s LICENSE "$project/resources/tools/vship/licenses/LICENSE.vship-5.1.2.txt"; then
    echo "Vship 5.1.2's LICENSE differs from resources/tools/vship/licenses/LICENSE.vship-5.1.2.txt" >&2
    exit 1
fi
git apply "$project/scripts/patches/vship-moltenvk-addresses.patch"
slangc="$work/slang/bin/slangc"
"$slangc" src/Vulkan/util/shaders/Planed.slang -O2 -target spirv -profile spirv_1_3 -emit-spirv-directly \
    -fvk-use-entrypoint-name -entry StrideEliminator -entry StrideAdder -o libvshipSpvShaders/Planed.spv
"$slangc" src/Vulkan/gpuColorToLinear/shaders/anyDepthToFloat.slang -O2 -target spirv -profile spirv_1_3 \
    -emit-spirv-directly -fvk-use-entrypoint-name -entry convertToFloatPlane -o libvshipSpvShaders/anyDepthToFloat.spv
clang++ src/Vulkan/spvFileToCppHeader.cpp -std=c++17 -O2 -o shaderEmbedder
./shaderEmbedder libvshipSpvShaders include/libvshipSpvShaders.hpp
version51=()
for part in MAJOR MINOR MINORMINOR; do
    version51+=("$(sed -n "s/^VSHIP_VERSION_$part=\([0-9]*\)/\1/p" Makefile)")
done
clang++ src/VshipLib.cpp -DVSHIP_VERSION_MAJOR="${version51[0]}" -DVSHIP_VERSION_MINOR="${version51[1]}" \
    -DVSHIP_VERSION_MINORMINOR="${version51[2]}" -std=c++17 -I include -I "$work/Vulkan-Headers/include" -DNDEBUG -O3 \
    -DVULKANBUILD -w -arch arm64 -mmacosx-version-min="$deployment_target" -ffp-contract=off -fPIC -shared \
    "$vulkan_out/libvulkan.1.dylib" -install_name @rpath/libvship.dylib -Wl,-rpath,@loader_path/../../vulkan \
    -o "$vship51_out/libvship.dylib"

for file in "$vulkan_out/libvulkan.1.dylib" "$vulkan_out/libMoltenVK.dylib" "$vship_out/libvship.dylib" \
    "$vship51_out/libvship.dylib"; do
    codesign --force --sign - "$file" 2>/dev/null
    if otool -L "$file" | tail -n +2 | awk '{print $1}' | grep -v -E '^(@rpath/|/usr/lib/|/System/Library/)'; then
        echo "$(basename "$file") links a library that is neither bundled nor the system's" >&2
        exit 1
    fi
done
echo "Vulkan (loader $vulkan_loader_commit, MoltenVK $moltenvk_version) in $vulkan_out"
echo "Vship-fast ${version[0]}.${version[1]}.${version[2]} (commit ${vship_commit:0:7}) in $vship_out"
echo "Vship ${version51[0]}.${version51[1]}.${version51[2]} (commit ${vship51_commit:0:7}, patched for MoltenVK) in $vship51_out"
shasum -a 256 "$vulkan_out"/*.dylib "$vship_out/libvship.dylib" "$vship51_out/libvship.dylib"
