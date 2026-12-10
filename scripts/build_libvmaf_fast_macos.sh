#!/bin/bash
# Builds libvmaf-fast's libvmaf.dylib for macOS (arm64) from the commit the
# Windows libvmaf.dll is built from (resources/tools/libvmaf/libvmaf-fast.json:
# its release tag, or during development a commit of the fork's fast branch)
# and installs it into resources/tools/libvmaf. libvmaf-fast publishes Windows
# builds only; this is the build its CI makes on macOS. zimg (HDR VMAF's
# picture conversion) is built here from Windows' commit with
# scripts/patches/zimg (the same pictures in less CPU time), and linked in
# statically, as on Windows, so the dylib needs only the system's libraries.
#
#     scripts/build_libvmaf_fast_macos.sh
#
# Needs git, meson and ninja (brew install meson). The dylib is not
# committed (.gitignore): the release script runs this.
set -euo pipefail
. "$(dirname "$0")/tools.sh"

url="$(pin libvmaf_fast_url)"
zimg_version="$(pin macos_zimg_version)"
zimg_url="$(pin macos_zimg_url)"
zimg_commit="$(pin macos_zimg_commit)"
target="$project/resources/tools/libvmaf"
work="$(mktemp -d "${TMPDIR:-/tmp}/libvmaf-fast-XXXXXX")"
trap 'rm -rf "$work"' EXIT

pinned() {  # a field of libvmaf-fast.json
    sed -n "s/.*\"$1\": *\"\{0,1\}\([^\",]*\)\"\{0,1\}.*/\1/p" "$target/libvmaf-fast.json"
}
version="$(pinned version)"
commit_expected="$(pinned commit)"
# Not with tools.sh's checkout: libvmaf compiles in what `git describe` says,
# which a whole clone would change.
# Fetched into an empty repository: a shallow clone of an annotated tag
# (clone --depth 1 --branch) warns that the tag "is not a commit".
git init --quiet "$work/src"
if [[ "$(pinned release)" == "true" ]]; then
    ref="refs/tags/libvmaf-fast-$version"
    git -C "$work/src" fetch --quiet --depth 1 "$url" "$ref:$ref"
else
    git -C "$work/src" fetch --quiet --depth 1 "$url" "$commit_expected"
fi
git -C "$work/src" -c advice.detachedHead=false checkout --quiet FETCH_HEAD
commit="$(git -C "$work/src" rev-parse HEAD)"
if [[ "$commit" != "$commit_expected" ]]; then
    echo "libvmaf-fast $version is commit $commit, libvmaf-fast.json says $commit_expected" >&2
    exit 1
fi

export MACOSX_DEPLOYMENT_TARGET="$deployment_target"
# zimg as a static library: its sources but x86's, with the options its own
# build gives them (which needs autotools).
checkout "$zimg_url" "$zimg_commit" "$work/zimg"
git -C "$work/zimg" apply "$project/scripts/patches/zimg/neon-conversion.patch" || {
    echo "scripts/patches/zimg does not fit zimg $zimg_commit: carry the patch over, or drop it (same pictures, slower)" >&2
    exit 1
}
mkdir -p "$work/pkgconfig" "$work/zimg-objects"
(cd "$work/zimg/src/zimg" && find . -name '*.cpp' ! -path '*/x86/*' -print0 |
    xargs -0 -P "$(sysctl -n hw.ncpu)" -n 1 bash -c '
        object="${1#./}"
        clang++ -std=c++14 -O2 -DNDEBUG -DZIMG_ARM -arch arm64 -fvisibility=hidden -I. -c "$1" -o "$0/${object//\//_}.o" || exit 255
    ' "$work/zimg-objects") > "$work/zimg.log" 2>&1 || { tail -40 "$work/zimg.log" >&2; exit 1; }
libtool -static -o "$work/libzimg.a" "$work/zimg-objects"/*.o
cat > "$work/pkgconfig/zimg.pc" <<EOF
Name: zimg
Description: zimg, linked statically
Version: $zimg_version
Cflags: -I$work/zimg/src/zimg/api
Libs: $work/libzimg.a -lc++
EOF
export PKG_CONFIG_PATH="$work/pkgconfig${PKG_CONFIG_PATH:+:$PKG_CONFIG_PATH}"

# Built with Clang's own floating-point settings, as Homebrew builds FFmpeg's
# libvmaf: the app's PSNR, SSIM and XPSNR are then the user's FFmpeg's to the
# last digit, as the app's are Gyan's FFmpeg's on Windows, so that a score
# saved from either is the same. (With -ffp-contract=off, which stops Clang
# fusing a multiply and an add into one rounding on Apple's chips, SSIM is
# Windows' to the last digit instead, and differs from Homebrew's FFmpeg's
# on 3 frames in 24: LibvmafCpu.PsnrSsimAndXpsnrInTheAppAreFfmpegsOwnScores.)
meson setup "$work/src/libvmaf" "$work/build" --buildtype release -Denable_float=true \
    -Denable_tests=false -Denable_docs=false -Dbuilt_in_models=true -Denable_zimg=true \
    -Dc_args="-arch arm64" -Dcpp_args="-arch arm64" -Dc_link_args="-arch arm64" -Dcpp_link_args="-arch arm64" \
    > "$work/setup.log" || { cat "$work/setup.log" >&2; exit 1; }
ninja -C "$work/build" > "$work/build.log" || { tail -40 "$work/build.log" >&2; exit 1; }

built="$(find "$work/build/src" -name 'libvmaf.*.dylib' -type f | head -1)"
if [[ -z "$built" ]]; then
    echo "the build made no libvmaf dylib" >&2
    exit 1
fi
cp "$built" "$target/libvmaf.dylib"
chmod 644 "$target/libvmaf.dylib"
# The app loads it by its path (dlopen): its own name says where it is.
install_name_tool -id @loader_path/libvmaf.dylib "$target/libvmaf.dylib" 2>/dev/null
codesign --force --sign - "$target/libvmaf.dylib"

echo "libvmaf-fast $version ($commit) into $target"
otool -L "$target/libvmaf.dylib" | tail -n +2
shasum -a 256 "$target/libvmaf.dylib"
