#!/bin/bash
# Are the pictures the same with neon-conversion.patch as without it? Builds the pinned zimg both ways and sends
# random conversions through both, on every core. To run after the patch or zimg's commit changes (about a minute):
#
#     scripts/patches/zimg/compare_conversions.sh [first seed, 1 if left out]
set -euo pipefail
. "$(dirname "$0")/../../tools.sh"
zimg_url="$(pin macos_zimg_url)"
zimg_commit="$(pin macos_zimg_commit)"
here="$project/scripts/patches/zimg"
work="$(mktemp -d "${TMPDIR:-/tmp}/zimg-compare-XXXXXX")"
trap 'rm -rf "$work"' EXIT

checkout "$zimg_url" "$zimg_commit" "$work/original"
# zimg's own fault on Arm: of a filter of 15, 23... columns the last seven count twice, with numbers from past its
# table, so no picture is certain there. Corrected in both. (HDR VMAF's sizes never give such a filter.)
sed -i '' 's/floor_n(filter_width + 1, 8)/floor_n(filter_width, 8)/' "$work/original/src/zimg/resize/arm/resize_impl_neon.cpp"
cp -R "$work/original" "$work/patched"
git -C "$work/patched" apply "$here/neon-conversion.patch"
clang++ -std=c++20 -O2 -I"$work/original/src/zimg/api" -o "$work/compare" "$here/compare_conversions.cpp"
for build in original patched; do
    (cd "$work/$build/src/zimg" && find . -name '*.cpp' ! -path '*/x86/*' -print0 | xargs -0 \
        clang++ -std=c++14 -O2 -DNDEBUG -DZIMG_ARM -arch arm64 -I. -dynamiclib -o "$work/$build.dylib") &
done
wait
first="${1:-1}"
seq "$first" $((first + 9)) | xargs -P "$(sysctl -n hw.ncpu)" -I{} \
    "$work/compare" "$work/original.dylib" "$work/patched.dylib" {} 8000
