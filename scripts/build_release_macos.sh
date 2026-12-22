#!/bin/bash
# Builds the app's self-contained macOS distributable, VideoMetricsLab.app
# (arm64, macOS 14.4 or later), as scripts/build_release.ps1 builds
# Windows': the window (Contents/MacOS/VideoMetricsLab) and the command line
# (Contents/MacOS/VideoMetricsLab-cli), Qt in Contents/Frameworks and
# Contents/PlugIns, and the app's own files in Contents/Resources/resources
# (the VMAF models, the translations, the bundled tools), where the programs
# look for them (packaged_resource_folder() in cpp/core/src/model_select.cpp).
#
#     scripts/build_release_macos.sh [--qt QT_FOLDER] [--allow-local-libvmaf] [--keep-tools] [--tests]
#
# --allow-local-libvmaf makes a test package while libvmaf-fast.json names a
# commit that is not a release: the libvmaf.dylib already built is kept, and
# where there is none (a fresh checkout, as on CI) the pinned commit is built.
#
# --keep-tools (test packages, not releases) keeps each bundled tool built here
# before from the same script, pins, patches and compiler, its files unchanged
# since, and builds the others (libvmaf-fast too, if its pin has moved).
#
# --tests builds the tests with the programs, in one build that keeps every
# core busy, and runs them (in a profile of their own) while it packages.
#
# QT_FOLDER is Qt's macos folder (such as ~/Qt/6.12.0/macos), for a build
# folder not yet configured with it. Needs what building the app needs
# (cpp/README.md), git, meson and Ninja for libvmaf-fast, and ffmpeg and
# ffprobe (on the PATH, or Homebrew's ffmpeg-full) for the self-test. Output goes outside the
# repository, under ~/Library/Caches/VideoMetricsLab-build (or OUTPUT_ROOT).
set -euo pipefail
. "$(dirname "$0")/tools.sh"

qt_folder=""
allow_local_libvmaf=false
keep_tools=false
tests=false
while [[ $# -gt 0 ]]; do
    case "$1" in
        --qt) qt_folder="$2"; shift 2 ;;
        --allow-local-libvmaf) allow_local_libvmaf=true; shift ;;
        --keep-tools) keep_tools=true; shift ;;
        --tests) tests=true; shift ;;
        *) echo "unknown option: $1" >&2; exit 2 ;;
    esac
done

cpp="$project/cpp"
app_files="$project/resources"
output_root="${OUTPUT_ROOT:-$HOME/Library/Caches/VideoMetricsLab-build}"
step() { printf '\033[36m==> %s\033[0m\n' "$1"; }

# 0. A release takes a release of libvmaf-fast (docs/RELEASING.md), not a
#    local build of the fork; and the self-test needs FFmpeg.
if ! grep -q '"release": true' "$app_files/tools/libvmaf/libvmaf-fast.json" && ! $allow_local_libvmaf; then
    echo "libvmaf-fast is a local build: install its release (docs/RELEASING.md), or pass --allow-local-libvmaf to test" >&2
    exit 1
fi
# Homebrew's ffmpeg-full (with zscale) is keg-only: not on the PATH.
ffmpeg="$(command -v ffmpeg || true)"
if [[ -z "$ffmpeg" ]]; then
    for keg in /opt/homebrew/opt/ffmpeg-full/bin; do  # the arm64 build's Homebrew
        if [[ -x "$keg/ffmpeg" && -x "$keg/ffprobe" ]]; then
            ffmpeg="$keg/ffmpeg"
            break
        fi
    done
fi
if [[ -z "$ffmpeg" ]] || { [[ ! -x "$(dirname "$ffmpeg")/ffprobe" ]] && ! command -v ffprobe > /dev/null; }; then
    echo "The self-test needs ffmpeg and ffprobe: brew install ffmpeg-full" >&2
    exit 1
fi

# 1. The bundled tools, from their pinned releases' source: libvmaf-fast's
#    libvmaf.dylib, Video Compare's FFmpeg libraries,
#    dav1d and splot (a pinned commit: splot has no release yet), and the
#    software decoder the GPU metrics decode with in the app (not in git).
#    Each is a script of its own that needs none of the others, so they run
#    at once (splot's compiler keeps one core busy for minutes), each one's
#    output in a log, shown when it has ended.
tool_records="$cpp/build/macos-tools"  # by tool: what it was built from and its files' checksums; its log
mkdir -p "$tool_records"

# The files a tool's script makes (not in git).
tool_files() {
    case "$1" in
        libvmaf_fast) ls "$app_files/tools/libvmaf/libvmaf.dylib" ;;
        ffmpeg_decoders) ls "$app_files"/tools/ffmpeg/lib{avcodec,avformat,avutil,swresample,swscale}.*.dylib ;;
        dav1d) ls "$app_files/tools/ffmpeg/libdav1d.dylib" ;;
        splot) ls "$app_files/tools/ffmpeg/libsplot.dylib" ;;
        software_frames) ls "$app_files/native/software_frames.dylib" ;;
        vship) ls "$app_files"/tools/vulkan/{libMoltenVK,libvulkan.1}.dylib "$app_files"/tools/vulkan/MoltenVK_icd.json \
            "$app_files"/tools/vship/{vulkan,vship51}/libvship.dylib ;;
        vmaf_vulkan) ls "$app_files/tools/vmaf_vulkan/vmaf_vulkan.dylib" ;;
    esac
}

# What a tool was built from (its script and tools.sh, its own pins, the
# patches and native code any of them reads, the compilers) and the files it
# made; nothing where one is missing.
tool_record() {
    local files script="$project/scripts/build_$1_macos.sh"
    files="$(tool_files "$1" 2> /dev/null)" || return 0
    {
        clang --version
        if [[ "$1" == splot ]]; then rustc --version; fi
        cat "$script" "$project/scripts/tools.sh"
        for key in $(sed -n 's/.*"$(pin \([a-z0-9_]*\))".*/\1/p' "$script"); do pin "$key"; done
        case "$1" in
            splot) ;;  # Rust source is pinned. No VML source or patches.
            ffmpeg_decoders)
                find "$project/scripts/patches/ffmpeg" "$project/scripts/patches/vvdec" -type f |
                    LC_ALL=C sort | tr '\n' '\0' | xargs -0 shasum ;;
            *)
                cat "$app_files/tools/libvmaf/libvmaf-fast.json"
                find "$project/scripts/patches" "$project/native" -type f | LC_ALL=C sort | tr '\n' '\0' | xargs -0 shasum ;;
        esac
        tr '\n' '\0' <<< "$files" | xargs -0 shasum
    } 2>&1 | shasum | cut -d' ' -f1
}

build_tool() {
    rm -f "$tool_records/$1"
    "$project/scripts/build_$1_macos.sh" > "$tool_records/$1.log" 2>&1 || return 1
    tool_record "$1" > "$tool_records/$1"
}

tools=() tool_steps=() tool_jobs=()
start_tool() {  # its name (scripts/build_NAME_macos.sh) and its step's title
    if $keep_tools && [[ -s "$tool_records/$1" && "$(cat "$tool_records/$1")" == "$(tool_record "$1")" ]]; then
        step "Keeping $2"
        return
    fi
    set -m  # a process group of its own, so that all of it can be ended
    build_tool "$1" &
    set +m
    tools+=("$1") tool_steps+=("$2") tool_jobs+=($!)
}

# Waits for the tools given (or all), shows their logs and ends the script
# (and the others' builds) at the first that failed.
finish_tools() {
    local i
    for ((i = 0; i < ${#tools[@]}; ++i)); do
        if [[ -z "${tool_jobs[$i]}" ]] || { [[ $# -gt 0 ]] && [[ " $* " != *" ${tools[$i]} "* ]]; }; then
            continue
        fi
        local status=0
        wait "${tool_jobs[$i]}" || status=$?
        tool_jobs[$i]=""
        step "Built ${tool_steps[$i]}"
        sed 's/^/    /' "$tool_records/${tools[$i]}.log"
        if [[ $status -ne 0 ]]; then
            echo "scripts/build_${tools[$i]}_macos.sh failed (see above)" >&2
            exit 1
        fi
    done
}
# Ends the builds still running, with the compilers they started.
end_tools() {
    local job
    for job in ${tool_jobs[@]+"${tool_jobs[@]}"}; do
        if [[ -n "$job" ]]; then kill -- "-$job" 2> /dev/null || true; fi
    done
}
trap end_tools EXIT

step "Building the bundled tools"
if $allow_local_libvmaf && [[ -f "$app_files/tools/libvmaf/libvmaf.dylib" ]] && ! $keep_tools; then
    step "Keeping the local libvmaf-fast build"
else
    start_tool libvmaf_fast "libvmaf-fast"
fi
start_tool ffmpeg_decoders "FFmpeg's libraries for Video Compare"
start_tool dav1d "dav1d"
start_tool splot "splot"
start_tool software_frames "the software decoder for the GPU metrics"
start_tool vship "Vulkan (the loader and MoltenVK) and Vship for the GPU metrics"
start_tool vmaf_vulkan "libvmaf-fast's Vulkan engine for VMAF on the GPU"
finish_tools ffmpeg_decoders  # the app links them

# 2. The programs, in their Release build.
step "Building the C++ app"
configure=(--preset macos)
if [[ -n "$qt_folder" ]]; then
    configure+=("-DCMAKE_PREFIX_PATH=$qt_folder")
fi
targets=(--target VideoMetricsLab vml-cli)
if $tests; then
    targets=(--target all)
fi
(cd "$cpp" && cmake "${configure[@]}" > /dev/null && cmake --build --preset macos-release "${targets[@]}") \
    | sed 's/^/    /'
build="$cpp/build/macos"
built_app="$build/app/Release/VideoMetricsLab.app"
if [[ ! -d "$built_app" ]]; then
    echo "CMake built no window: it did not find Qt. Name its folder with --qt" >&2
    exit 1
fi
finish_tools
if $tests; then
    test_profile="$(mktemp -d "${TMPDIR:-/tmp}/vml-tests-XXXXXX")"
    (cd "$cpp" && HOME="$test_profile" VML_HOME="$test_profile/vml" QT_QPA_PLATFORM=offscreen \
        ctest --preset macos-release -j "$(sysctl -n hw.ncpu)") > "$tool_records/tests.log" 2>&1 &
    test_job=$!
fi
# Qt6_DIR is <Qt>/lib/cmake/Qt6.
qt_dir="$(sed -n 's/^Qt6_DIR:[A-Z]*=//p' "$build/CMakeCache.txt" | head -1)"
if [[ -z "$qt_dir" ]]; then
    echo "The build folder's CMakeCache.txt does not say where Qt is (Qt6_DIR): name its folder with --qt" >&2
    exit 1
fi
qt="$(cd "$qt_dir/../../.." && pwd)"

# 3. The bundle: the programs, Qt and the app's files.
step "Assembling"
rm -rf "$output_root/VideoMetricsLab.app"
mkdir -p "$output_root"
app="$output_root/VideoMetricsLab.app"
ditto "$built_app" "$app"
contents="$app/Contents"
# Named as the Windows package's command line is.
cp "$build/cli/Release/vml-cli" "$contents/MacOS/VideoMetricsLab-cli"

# Qt's frameworks and plugins (macdeployqt), less the plugins the app does
# not use, as on Windows: the TLS backends other than Apple's own (Secure
# Transport, which the update check uses; OpenSSL's needs an OpenSSL not
# bundled), the plugin that tells whether the Mac is online, and Qt's
# tools' own.
"$qt/bin/macdeployqt" "$app" -verbose=1 -executable="$contents/MacOS/VideoMetricsLab-cli" 2>&1 | sed 's/^/    /'
rm -rf "$contents/PlugIns/networkinformation" "$contents/PlugIns/tls/libqcertonlybackend.dylib" \
    "$contents/PlugIns/tls/libqopensslbackend.dylib"

# The bundle's Mach-O files: the programs, Qt's frameworks and plugins, and
# the bundled tools.
mach_o_files() {
    find "$contents" -type f \( -perm -u+x -o -name '*.dylib' \) | while IFS= read -r f; do
        if file -b "$f" | grep -q 'Mach-O'; then
            echo "$f"
        fi
    done
}
# Qt's are universal: only their Apple silicon half, as the app is.
while IFS= read -r file; do
    if lipo -archs "$file" | grep -qw x86_64; then
        lipo -thin arm64 "$file" -output "$file.arm64" && mv "$file.arm64" "$file"
    fi
done < <(mach_o_files)

# Qt's translations of its own dialogs and buttons, in the languages the
# window has and Qt has translated (cpp/app/CMakeLists.txt chooses them so
# on Windows), where qt.conf says they are.
mkdir -p "$contents/Resources/translations"
found_qm=false
for catalog in "$app_files"/translations/*.json; do
    code="$(basename "$catalog" .json)"
    if [[ -f "$qt/translations/qtbase_$code.qm" ]]; then
        cp "$qt/translations/qtbase_$code.qm" "$contents/Resources/translations/"
        found_qm=true
    fi
done
if ! $found_qm; then
    echo "Qt has no translations: install Qt's qttranslations with Qt" >&2
    exit 1
fi
cat > "$contents/Resources/qt.conf" <<'EOF'
[Paths]
Plugins = PlugIns
Translations = Resources/translations
EOF

# The app's files: the models, the window's catalogs, and macOS's tools
# (not Windows' .exe and .dll files, which share the folders).
resources="$contents/Resources/resources"
mkdir -p "$resources/translations" "$resources/tools/libvmaf" "$resources/tools/ffmpeg" \
    "$resources/tools/vship/vulkan" "$resources/tools/vship/vship51" "$resources/tools/vmaf_vulkan" "$resources/native"
ditto "$app_files/models" "$resources/models"
cp "$app_files"/translations/*.json "$resources/translations/"
cp "$app_files/tools/libvmaf/libvmaf.dylib" "$app_files/tools/libvmaf/libvmaf-fast.json" "$resources/tools/libvmaf/"
ditto "$app_files/tools/libvmaf/licenses" "$resources/tools/libvmaf/licenses"
cp "$app_files"/tools/ffmpeg/*.dylib "$resources/tools/ffmpeg/"
ditto "$app_files/tools/ffmpeg/licenses" "$resources/tools/ffmpeg/licenses"
cp "$app_files/native/software_frames.dylib" "$resources/native/"  # decodes with the libraries above
# The GPU metrics: Vulkan (Khronos' loader with MoltenVK), Vship and VMAF's engine.
ditto "$app_files/tools/vulkan" "$resources/tools/vulkan"
cp "$app_files/tools/vship/vulkan/libvship.dylib" "$resources/tools/vship/vulkan/"
cp "$app_files/tools/vship/vship51/libvship.dylib" "$resources/tools/vship/vship51/"  # stock 5.1.2, the fallback
ditto "$app_files/tools/vship/licenses" "$resources/tools/vship/licenses"
cp "$app_files/tools/vmaf_vulkan/vmaf_vulkan.dylib" "$resources/tools/vmaf_vulkan/"
ditto "$app_files/tools/vmaf_vulkan/licenses" "$resources/tools/vmaf_vulkan/licenses"
# The window finds them by @rpath in the bundle's tools/ffmpeg, where the app
# looks for them (native_device_mac.mm), as a build run from its folder finds
# the repository's. macdeployqt copied them into Frameworks and linked the
# window to its copies: the links go back to @rpath and the copies go. It
# also dropped the repository's run path, which would name the Mac that
# built it.
for library in "$app_files"/tools/ffmpeg/lib{avcodec,avformat,avutil,swresample,swscale}.*.dylib; do
    name="$(basename "$library")"
    install_name_tool -change "@loader_path/../Frameworks/$name" "@rpath/$name" "$contents/MacOS/VideoMetricsLab"
    rm -f "$contents/Frameworks/$name"
done
install_name_tool -delete_rpath "$cpp/../resources/tools/ffmpeg" "$contents/MacOS/VideoMetricsLab" 2>/dev/null || true
if otool -l "$contents/MacOS/VideoMetricsLab" | grep -A2 LC_RPATH | grep -q "$HOME"; then
    echo "The window still has a run path of this Mac's" >&2
    exit 1
fi

# The project's terms, the notices of what it bundles, Qt's licence, and the
# notices of nlohmann/json, miniz and Highway, compiled into both programs.
cp "$project/LICENSE" "$contents/Resources/LICENSE.txt"
cp "$project/docs/THIRD_PARTY.md" "$contents/Resources/THIRD_PARTY.md"
ditto "$cpp/packaging/licenses" "$contents/Resources/licenses"
cp "$cpp/third_party/nlohmann/LICENSE.MIT" "$contents/Resources/licenses/LICENSE.nlohmann-json.txt"
cp "$cpp/third_party/miniz/LICENSE" "$contents/Resources/licenses/LICENSE.miniz.txt"
cp "$cpp/third_party/highway/LICENSE" "$contents/Resources/licenses/LICENSE.highway.txt"
cp "$cpp/third_party/highway/LICENSE-BSD3" "$contents/Resources/licenses/LICENSE.highway-bsd3.txt"

# Everything each Mach-O file links must be in the bundle or be the
# system's. (A library's list starts with its own name, otool -D's.)
while IFS= read -r file; do
    own_name="$(otool -D "$file" | tail -n +2)"
    while IFS= read -r library; do
        [[ "$library" == "$own_name" ]] && continue
        case "$library" in
            /usr/lib/* | /System/Library/*) ;;
            @rpath/* | @loader_path/* | @executable_path/*)
                if [[ -z "$(find "$contents" -name "$(basename "$library")" -print -quit)" ]]; then
                    echo "$(basename "$file") links $library, which is not in the bundle" >&2
                    exit 1
                fi
                ;;
            *) echo "$(basename "$file") links $library, which is neither in the bundle nor the system's" >&2; exit 1 ;;
        esac
    done < <(otool -L "$file" | tail -n +2 | awk '{print $1}')
done < <(mach_o_files)

# Signed ad hoc: every Mach-O file inside first (after macdeployqt's
# install_name_tool and lipo, which void a signature), then the bundle.
step "Signing (ad hoc)"
while IFS= read -r file; do
    codesign --force --sign - --timestamp=none "$file"
done < <(mach_o_files)
find "$contents/Frameworks" -maxdepth 1 -name '*.framework' -exec codesign --force --sign - --timestamp=none {} \;
codesign --force --sign - --timestamp=none "$app"
codesign --verify --deep --strict "$app"
echo "    codesign --verify --deep --strict: valid"

# 4. Prove it runs and finds everything it contains, in a profile of its own
#    (not the user's settings), with nothing outside the bundle to lean on:
#    no Qt or resources folder named by the environment, and a PATH of the
#    system's folders and FFmpeg's.
step "Self-test"
profile="$(mktemp -d "${TMPDIR:-/tmp}/vml-self-test-XXXXXX")"
trap 'rm -rf "$profile" ${test_profile:+"$test_profile"}' EXIT  # (the tools' builds have all ended)
clean_env=(env -i HOME="$profile" PATH="/usr/bin:/bin:/usr/sbin:/sbin:$(dirname "$ffmpeg")" TMPDIR="${TMPDIR:-/tmp}")
status=0
"${clean_env[@]}" "$contents/MacOS/VideoMetricsLab" --self-test --quiet > /dev/null 2>&1 || status=$?
report="$profile/.videometricslab/self-test.txt"
if [[ ! -f "$report" ]]; then
    echo "The self-test wrote no report; the program did not get as far as running it" >&2
    exit 1
fi
sed 's/^/    /' "$report"
if [[ $status -ne 0 ]]; then
    echo "The self-test reported a failure (see above)" >&2
    exit 1
fi

# The command line: it must start, find FFmpeg and say what calculates each
# metric.
step "Command line"
"${clean_env[@]}" "$contents/MacOS/VideoMetricsLab-cli" devices 2>&1 | sed 's/^/    /'

# 5. Zip it, as the Finder would (ditto keeps the bundle's links and
#    signatures).
step "Packaging"
# The update check looks for this name among a release's files
# (package_name_here, cpp/core/src/update_check.cpp).
zip="$output_root/VideoMetricsLab-macos-arm64.zip"
rm -f "$zip"
ditto -c -k --keepParent "$app" "$zip"

if $tests; then
    step "Tests"
    test_status=0
    wait "$test_job" || test_status=$?
    rm -rf "$test_profile"
    sed 's/^/    /' "$tool_records/tests.log"
    if [[ $test_status -ne 0 ]]; then
        echo "The tests reported a failure (see above)" >&2
        exit 1
    fi
fi

echo
printf '\033[32mBuilt %s bundle, %s zip\033[0m\n' "$(du -sh "$app" | cut -f1)" "$(du -h "$zip" | cut -f1)"
echo "  $app"
echo "  $zip"
echo
printf '\033[33mFFmpeg itself (ffmpeg, ffprobe) is not bundled: brew install ffmpeg-full (its zscale converts HDR video to SDR).\033[0m\n'
