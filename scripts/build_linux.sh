#!/usr/bin/env bash
# Build private x86-64 Linux engines in a fresh directory outside the checkout.
# Requires the desktop build dependencies plus Ninja, Meson, NASM, autotools,
# patchelf, zimg, Vulkan, glslc, EGL, libdrm, libplacebo 7, VA-API, ffnvcodec and SDL2 development files, slangc
# and Rust. CUDA 13 on PATH adds NVIDIA engines. ROCm 7 adds a HIP package.
# Source directories are pinned even when using local git mirrors.
set -euo pipefail
. "$(dirname "$0")/tools.sh"
root="$(mktemp -d "${TMPDIR:-/tmp}/vml-linux.XXXXXXXX")"
echo "Staging in $root"
cd "$root"

source_at() {
    local url=$1 revision=$2 dir=$3
    git -c gc.auto=0 -c maintenance.auto=false init -q "$dir"
    git -c gc.auto=0 -c maintenance.auto=false -C "$dir" fetch -q --depth=1 "$url" "$revision"
    git -c gc.auto=0 -c maintenance.auto=false -C "$dir" checkout -q --detach FETCH_HEAD
    test "$(git -C "$dir" rev-parse HEAD)" = "$revision"
}

commit="$(python3 -c 'import json,sys;print(json.load(open(sys.argv[1]))["commit"])' \
    "$project/resources/tools/libvmaf/libvmaf-fast.json")"
source_at "$(pin libvmaf_fast_url)" "$commit" vmaf
source_at "$(pin vship_fast_url)" "$(pin vship_fast_commit)" vship
source_at "$(pin vship_fast_url)" "$(pin vship51_commit)" stock
source_at "$(pin splot_url)" "$(pin splot_commit)" splot
source_at "$(pin macos_zimg_url)" "$(pin macos_zimg_commit)" zimg
source_at https://github.com/4KVCD/vvdec-vulkan.git "$(pin vvdec_vulkan_commit)" vvdev
source_at "$(pin vvdec_url)" "$(pin vvdec_commit)" vvdec
# Carry the exact Linux commits from both forks until their public pins
# include external fd support. Refuse to apply either to a different base.
for fork in vvdev vmaf; do
    patch="$project/scripts/patches/linux/$fork.patch"
    read -r _ revision _ _ _ parent < "$patch"
    test "$(git -C "$fork" rev-parse HEAD)" = "$parent"
    git -c gc.auto=0 -c maintenance.auto=false -C "$fork" apply --index "$patch"
    if [[ $fork == vmaf ]]; then vulkan_commit=$revision; fi
done
fetch "$(pin dav1d_url)" "$(pin dav1d_sha256)" dav1d.tar.xz
fetch "$(pin ffmpeg_url)" "$(pin ffmpeg_sha256)" ffmpeg.tar.xz

mkdir -p dav1d ffmpeg runtime/libvmaf engine
tar xf dav1d.tar.xz -C dav1d --strip-components=1
tar xf ffmpeg.tar.xz -C ffmpeg --strip-components=1
meson setup dav-build dav1d --prefix "$root/dav-install" --libdir lib --buildtype release -Denable_tools=false -Denable_tests=false
ninja -C dav-build install
(
    cd zimg
    sh autogen.sh
    ./configure --prefix="$root/zimg-install" --disable-shared --enable-static --with-pic
    make -j"$(nproc)" install
)
cuda=false
if command -v nvcc >/dev/null; then
    cuda=true
    # Meson's nvcc check links a static runtime before we build Vship.
    # NVIDIA's redistributable tarballs put it in lib instead of lib64.
    cuda_root="$(dirname "$(readlink -f "$(command -v nvcc)")")/.."
    if [[ -f "$cuda_root/lib/libcudart_static.a" ]]; then
        export LIBRARY_PATH="$cuda_root/lib${LIBRARY_PATH:+:$LIBRARY_PATH}"
    fi
    # Same headers as the fork's Windows CUDA build. Distribution headers
    # may lack cuStreamCreateWithPriority and cuCtxSynchronize.
    headers=$(sed -n "s/.*NvCodecHeadersCommit = '\\([[:xdigit:]]*\\)'.*/\\1/p" vmaf/fast/scripts/build_libvmaf_cuda.ps1)
    test -n "$headers"
    source_at https://github.com/FFmpeg/nv-codec-headers.git "$headers" nv-headers
    export CPATH="$root/nv-headers/include${CPATH:+:$CPATH}"
fi
PKG_CONFIG_PATH="$root/zimg-install/lib/pkgconfig" meson setup vmaf-build vmaf/libvmaf \
    --buildtype release --default-library=shared -Dzimg_source_dir="$root/zimg" \
    -Denable_cuda="$cuda" -Denable_nvcc="$cuda" -Denable_tools=false -Denable_float=true -Denable_tests=false \
    -Denable_docs=false -Dbuilt_in_models=true -Denable_zimg=true
ninja -C vmaf-build
cp -L vmaf-build/src/libvmaf.so runtime/libvmaf/
python3 vmaf/fast/scripts/build_vmaf_vulkan_shaders.py --cache "$root/spv" "$(command -v slangc)" "$root/engine"
cmake -G Ninja -S "$project/scripts/linux_engines" -B engine-build -Droot="$root" -Dcommit="$vulkan_commit" -DCMAKE_BUILD_TYPE=Release
cmake --build engine-build --parallel

# Keep the v2 baseline and runtime AVX2 dispatch used by the compatible Windows build.
(
    cd splot
    tr -d '\r' < "$project/scripts/patches/splot/v2-dispatch.patch" | git -c gc.auto=0 -c maintenance.auto=false apply -
    CARGO_TARGET_DIR="$root/rust" RUSTFLAGS="-Ctarget-cpu=x86-64-v2 --remap-path-prefix=$root=build" \
        cargo build --locked --release -p splot-capi
)

if $cuda; then
    mkdir -p runtime/vship/cuda
    (
        cd stock
        mapfile -t versions < <(tr -d '\r' < Makefile | sed -n '/^VSHIP_VERSION_[A-Z]*=[0-9]*$/s/^/-D/p')
        test "${#versions[@]}" = 3
        nvcc --threads 0 -x cu -std=c++17 -Iinclude "${versions[@]}" -DNDEBUG -O3 -Xcompiler -fPIC -shared \
            '-gencode=arch=compute_75,code=[sm_75,compute_75]' -gencode=arch=compute_86,code=sm_86 \
            -gencode=arch=compute_89,code=sm_89 -gencode=arch=compute_120,code=sm_120 \
            -cudart=static src/VshipLib.cpp -o "$root/runtime/vship/cuda/libvship.so"
    )
fi

if command -v hipcc >/dev/null; then
    mkdir -p runtime/vship/hip
    (
        cd stock
        read -ra targets <<< "${VML_HIP_TARGETS:-gfx1030 gfx1031 gfx1032 gfx1035 gfx1100 gfx1101 gfx1102 gfx1103 gfx1150 gfx1151 gfx1200 gfx1201}"
        hipcc -x hip -std=c++17 -Iinclude -DNDEBUG -O3 -fPIC -shared -Wno-ignored-attributes \
            "${targets[@]/#/--offload-arch=}" -Wl,-z,defs src/VshipLib.cpp -o "$root/runtime/vship/hip/libvship.so"
    )
fi

prefix=$root/ff
cmake -S vvdev -B vvdev-build -G Ninja -DCMAKE_BUILD_TYPE=Release -DVVDEC_ENABLE_VULKAN=ON \
    -DVVDEC_SLANGC="$(command -v slangc)" -DVVDEC_VULKAN_HEADERS=/usr/include \
    -DCMAKE_POSITION_INDEPENDENT_CODE=ON -DBUILD_SHARED_LIBS=OFF -DVVDEC_LIBRARY_ONLY=ON \
    -DVVDEC_ENABLE_LINK_TIME_OPT=OFF -DVVDEC_ENABLE_WERROR=OFF -DVVDEC_TOPLEVEL_OUTPUT_DIRS=OFF
cmake --build vvdev-build --parallel --target vvdec
cmake -S vvdec -B vvdec-build -G Ninja -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF -DCMAKE_POSITION_INDEPENDENT_CODE=ON -DVVDEC_LIBRARY_ONLY=ON -DVVDEC_ENABLE_LINK_TIME_OPT=OFF -DVVDEC_ENABLE_WERROR=OFF -DVVDEC_TOPLEVEL_OUTPUT_DIRS=OFF -DCMAKE_INSTALL_PREFIX="$root/vvdec-install"
cmake --build vvdec-build --parallel --target install
export PKG_CONFIG_PATH="$root/vvdec-install/lib/pkgconfig:$root/dav-install/lib/pkgconfig"
cd ffmpeg
if [[ ! -f libavcodec/libvvdec.c ]];then
  tr -d '\r' < "$project/scripts/patches/ffmpeg/libvvdec.patch" | git -c gc.auto=0 -c maintenance.auto=false apply -
  cp "$project/scripts/patches/ffmpeg/libvvdec.c" libavcodec/
fi
# FFmpeg 9.0.3 uses RET() on the line following the matrix copy.
# Keep the same upstream fix as the Windows build, omitting that context line.
tr -d '\r' < "$project/scripts/patches/ffmpeg/prores-vulkan-quant-matrix.patch" |
    sed '/^     err = ff_vk_exec_start/d' | git -c gc.auto=0 -c maintenance.auto=false apply --recount -
tr -d '\r' < "$project/scripts/patches/ffmpeg/prores-vulkan-clip.patch" |
    git -c gc.auto=0 -c maintenance.auto=false apply -
# The Vulkan decoder writes coefficients to the frame images before IDCT.
# Retain full edge blocks and match the two 10-bit software rounding steps.
git -c gc.auto=0 -c maintenance.auto=false apply "$project/scripts/patches/ffmpeg/vulkan-frame-free.patch"
for patch in edge int; do
    git -c gc.auto=0 -c maintenance.auto=false apply "$project/scripts/patches/ffmpeg/prores-vulkan-$patch.patch"
done
printf '#define LIBVVDEC_BUILD "VVdeC %s"\n' "$(git -C "$root/vvdec" rev-parse --short HEAD)" >libavcodec/libvvdec_build.h
./configure --prefix="$prefix" --disable-doc --disable-debug --disable-static --enable-shared --enable-pic --enable-libvvdec --enable-libdav1d --enable-libzimg --enable-libplacebo --enable-vaapi --enable-nvdec --enable-ffnvcodec --enable-vulkan --enable-sdl2 --extra-libs="-lstdc++ -lm -pthread"
grep -q '^#define CONFIG_PRORES_VULKAN_HWACCEL 1' config_components.h || {
    echo "The build requires FFmpeg's Vulkan ProRes decoder. Install glslc." >&2
    exit 1
}
make -j"$(nproc)" install

cd "$project/cpp"
export LD_LIBRARY_PATH="$prefix/lib:$root/dav-install/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
cmake --preset linux-desktop -DVML_LINUX_MEDIA_ROOT="$prefix" -DVML_LINUX_FFMPEG_DIR="$prefix/bin" \
    -DVML_LINUX_SPLOT="$root/rust/release/libsplot_capi.so" -DVML_LINUX_DAV1D="$root/dav-build/src/libdav1d.so" \
    -DVML_LINUX_VVDEC_ROOT="$root" -DVML_LINUX_METRICS_DIR="$root/runtime"
cmake --build --preset linux-desktop-release --parallel
# A bare build tree has no native modules or scoring libraries. Test
# against the installed layout so those cases cannot silently disappear.
cmake --install build/linux-desktop --config Release --prefix "$root/stage"
app="$root/stage/lib/videometricslab"
VML_RESOURCES="$app/resources" PATH="$app/tools:$PATH" LD_LIBRARY_PATH="$app/resources/tools/ffmpeg" \
    ctest --preset linux-desktop-release
(cd build/linux-desktop && cpack -C Release -G DEB)
