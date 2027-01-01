#!/bin/bash
# Both the build tree and the installed app load LCEVC beside libavutil.
set -eu
project="$1"
output="$2"
cp "$project/native/LCEVC/runtime/macos/liblcevc_dec_api.4.dylib" "$output/"
cp "$project/native/LCEVC/runtime/macos/liblcevc_dec_pipeline_cpu.1.dylib" "$output/"
ln -sf liblcevc_dec_pipeline_cpu.1.dylib "$output/liblcevc_dec_pipeline_cpu.dylib"
# The CLI has no FFmpeg run path. Resolve the SDK's original @rpath
# dependency relative to the API itself, in both the CLI and the GUI.
install_name_tool -add_rpath @loader_path "$output/liblcevc_dec_api.4.dylib"
# install_name_tool invalidates the original signature on Apple Silicon.
codesign --force --sign - --timestamp=none "$output/liblcevc_dec_api.4.dylib"
codesign --force --sign - --timestamp=none "$output/liblcevc_dec_pipeline_cpu.1.dylib"
