# vml_core: the engine. No Qt and no operating-system headers, so the same
# code runs under the command line and the window on every system.
add_library(vml_core
    src/structural_beside.cpp
    src/structural_gpu.cpp
    src/structural_gpu_run.cpp
    src/structural_native.cpp
    src/analysis_request.cpp
    src/app_log.cpp
    src/annex_b.cpp
    src/av2_probe.cpp
    src/av2_stream.cpp
    src/bd_rate.cpp
    src/bd_rate_report.cpp
    src/beside_scorer.cpp
    src/bitrate.cpp
    src/bitrate_stats.cpp
    src/bitrate_store.cpp
    src/black_bars_rule.cpp
    src/build_info.cpp
    src/cancel.cpp
    src/child_errors.cpp
    src/children_ahead.cpp
    src/colour.cpp
    src/aligner.cpp
    src/alignment.cpp
    src/alignment_matching.cpp
    src/alignment_reader.cpp
    src/sample_place.cpp
    src/output_names.cpp
    src/notification_message.cpp
    src/notification_sending.cpp
    src/notification_services.cpp
    src/film_keyframes.cpp
    src/keyframe_places.cpp
    src/small_reads.cpp
    src/stored_secrets.cpp
    src/rate_table.cpp
    src/scored_part.cpp
    src/job_result.cpp
    src/job_retry.cpp
    src/job_run.cpp
    src/job_run_finish.cpp
    src/planned_gpu_checks.cpp
    src/task_plan.cpp
    src/state_writer.cpp
    src/typical_speeds.cpp
    src/video_progress.cpp
    src/video_state.cpp
    src/yuv_scores.cpp
    src/saved_context.cpp
    src/saved_score_files.cpp
    src/score_validity.cpp
    src/cpu_pair_scorer.cpp
    src/crop_boxes.cpp
    src/crop_detect.cpp
    src/crop_keyframes.cpp
    src/crop_placement.cpp
    src/crop_previews.cpp
    src/crop_raw_previews.cpp
    src/crop_sampling.cpp
    src/csv_rows.cpp
    src/cvvdp.cpp
    src/dav1d_library.cpp
    src/decoder_library.cpp
    src/decode_facts.cpp
    src/decode_plan.cpp
    src/decoder_choice.cpp
    src/device_choices.cpp
    src/decoding_trust.cpp
    src/decode_fallback.cpp
    src/difference.cpp
    src/export_csv.cpp
    src/ffmpeg_commands.cpp
    src/ffmpeg_download.cpp
    src/ffmpeg_resample_run.cpp
    src/ffmpeg_run.cpp
    src/ffmpeg_log.cpp
    src/ffmpeg_process.cpp
    src/ffmpeg_tools.cpp
    src/ffprobe.cpp
    src/ffprobe_json.cpp
    src/file_fingerprint.cpp
    src/film_grain_detect.cpp
    src/film_grain_scoring.cpp
    src/frame_counts.cpp
    src/frame_extract.cpp
    src/still_pairs.cpp
    src/frame_pairing.cpp
    src/frame_range.cpp
    src/frame_sync.cpp
    src/geometry.cpp
    src/gpu_decoders.cpp
    src/gpu_frames.cpp
    src/gpu_attempt.cpp
    src/gpu_pass.cpp
    src/gpu_plan.cpp
    src/gpu_checks.cpp
    src/gpu_choice.cpp
    src/chroma_vmaf.cpp
    src/gpu_cpu_metrics.cpp
    src/gpu_share.cpp
    src/gpu_vmaf.cpp
    src/gpu_vmaf_backend.cpp
    src/grain_feed.cpp
    src/joining_thread.cpp
    src/keyframe_listing.cpp
    src/decoder_detection.cpp
    src/ffmpeg_decoder.cpp
    src/hardware_decoding.cpp
    src/host_frames.cpp
    src/isolated.cpp
    src/isolated_notes.cpp
    src/isolated_tasks.cpp
    src/keyframe_previews.cpp
    src/job_runner.cpp
    src/job_standby.cpp
    src/libvmaf.cpp
    src/libvmaf_cpu.cpp
    src/matroska.cpp
    src/memory_fit.cpp
    src/metric_cache.cpp
    src/metric_cache_load.cpp
    src/metric_cache_lookup.cpp
    src/folder_edit.cpp
    src/recorded_comparisons.cpp
    src/known_files.cpp
    src/saved_identity.cpp
    src/saved_video_records.cpp
    src/metric_cache_maintenance.cpp
    src/metrics.cpp
    src/metric_places.cpp
    src/metric_presentation.cpp
    src/model_select.cpp
    src/resources.cpp
    src/native_playback.cpp
    src/npz.cpp
    src/number_format.cpp
    src/options.cpp
    src/packet_listing.cpp
    src/packet_reader.cpp
    src/raw_packets.cpp
    src/pair_pass.cpp
    src/pair_transport.cpp
    src/pass_clock.cpp
    src/direct_metrics.cpp
    src/direct_builtin.cpp
    src/direct_builtin_filters.cpp
    src/direct_builtin_planes.cpp
    src/direct_routing.cpp
    src/picture_checks.cpp
    src/picture_placement.cpp
    src/plan_routing.cpp
    src/process_start.cpp
    src/python_json.cpp
    src/python_text.cpp
    src/range_seek.cpp
    src/range_seek_proof.cpp
    src/raw_keyframes.cpp
    src/raw_probe.cpp
    src/result_json.cpp
    src/results.cpp
    src/results_document.cpp
    src/results_summary.cpp
    src/row_pool.cpp
    src/run_checks.cpp
    src/run_errors.cpp
    src/run_file.cpp
    src/run_json.cpp
    src/video_view.cpp
    src/video_words.cpp
    src/wording.cpp
    src/run_record.cpp
    src/run_status.cpp
    src/saved_index.cpp
    src/saved_index_db.cpp
    src/saved_relocation.cpp
    src/saved_results.cpp
    src/saved_audit.cpp
    src/speed_history.cpp
    src/score_summary.cpp
    src/seek_timing.cpp
    src/score_logs.cpp
    src/segment_presets.cpp
    src/segment_profiles.cpp
    src/settings.cpp
    src/settings_transfer.cpp
    src/sha256.cpp
    src/size_changes.cpp
    src/soundtrack_clock.cpp
    src/splot_library.cpp
    src/stage_run.cpp
    src/stats.cpp
    src/stored_file.cpp
    src/stream_reader.cpp
    src/temp_files.cpp
    src/text_case.cpp
    src/time_format.cpp
    src/update_check.cpp
    src/variant_names.cpp
    src/video.cpp
    src/video_playback.cpp
    src/vship.cpp
    src/vship_frames.cpp
    src/vship_run.cpp
    src/vship_pass.cpp
    src/vship_pass_parts.cpp
    src/vship_scorers.cpp
    src/vship_beside.cpp
    src/vulkan_loader.cpp
    src/weak_frames.cpp
    src/vmaf_cuda.cpp
    src/vmaf_hdr.cpp
    src/vmaf_v1_check.cpp
    src/vmaf_v1_features.cpp
    src/vmaf_v1_gpu.cpp
    src/vmaf_v1_model_options.cpp
    src/vmaf_v1_pass.cpp
    src/vmaf_vulkan.cpp
    src/zip_archive.cpp
)
target_include_directories(vml_core PUBLIC include)
target_include_directories(vml_core PRIVATE ../../native/vulkan)
# The CPU engines. SSIMULACRA2 and Butteraugli have one file of vector code per
# instruction set, compiled for it (simd_level.h); 3-SSIM and PU21 have all of
# theirs in structural.cpp. The code for the CPU is chosen when the app runs.
# clang-cl compiles the engines in MSVC's build too: the same scores, faster
# (Butteraugli's 4K frame on one thread of a Core Ultra 9 285K: 554 -> 505 ms).
# Its objects link with MSVC's. No fused multiply-adds
# the source does not ask for (-ffp-contract=off), which would change scores.
# Without clang-cl (LLVM's installer, or Visual Studio's "C++ Clang tools"),
# MSVC compiles them.
set(vml_engine_sources
    src/butteraugli.cpp src/butteraugli_stages.cpp src/jxl_linear.cpp src/simd_level.cpp src/ssimulacra2.cpp
    src/structural.cpp)
if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64)$")
    list(APPEND vml_engine_sources
        src/butteraugli_sse2.cpp src/butteraugli_avx2.cpp src/butteraugli_avx512.cpp
        src/ssimulacra2_sse2.cpp src/ssimulacra2_avx2.cpp)
else()
    list(APPEND vml_engine_sources src/butteraugli_neon.cpp src/ssimulacra2_neon.cpp)
endif()
# The options `source` needs for the instruction set its name ends with
# (clang-cl takes MSVC's).
function(vml_simd_options result source)
    set(options "")
    if(source MATCHES "_avx2\\.cpp$")
        set(options -mavx2 -mfma)
        if(MSVC)
            set(options /arch:AVX2)
        endif()
    elseif(source MATCHES "_avx512\\.cpp$")
        set(options -mavx512f -mavx512dq -mavx512bw -mavx512cd -mavx512vl -mfma)
        if(MSVC)
            set(options /arch:AVX512)
        endif()
    endif()
    set(${result} ${options} PARENT_SCOPE)
endfunction()
if(MSVC AND NOT CMAKE_CXX_COMPILER_ID STREQUAL "Clang")
    find_program(VML_CLANG_CL clang-cl
        HINTS "$ENV{ProgramFiles}/LLVM/bin" "$ENV{LOCALAPPDATA}/Programs/LLVM/bin"
        DOC "clang-cl, for the SSIMULACRA2 and Butteraugli engines' vector code (core/CMakeLists.txt)")
endif()
if(VML_CLANG_CL)
    # Files compiled one at a time by custom commands otherwise (CMake 3.27+).
    if(POLICY CMP0147)
        cmake_policy(SET CMP0147 NEW)
    endif()
    # What the files are compiled again for: the app's headers, as clang-cl
    # lists them (-MMD), and by name what -MMD leaves out, the compiler with
    # its own headers and the system's (engine_compiler.cmake).
    # Not -MD, which lists those too: where LLVM is installed for one user,
    # clang's are in AppData, and Visual Studio's build runs a step with a
    # dependency there every time (seen with CMake 3.31 and 4.4).
    set(vml_engine_compiler_file ${CMAKE_CURRENT_BINARY_DIR}/generated/engine_compiler.txt)
    add_custom_target(vml_engine_compiler
        COMMAND ${CMAKE_COMMAND} -DCLANG_CL=${VML_CLANG_CL} -DOUTPUT=${vml_engine_compiler_file}
                -P ${CMAKE_CURRENT_SOURCE_DIR}/engine_compiler.cmake
        BYPRODUCTS ${vml_engine_compiler_file}
        VERBATIM)
    add_dependencies(vml_core vml_engine_compiler)
    foreach(source IN LISTS vml_engine_sources)
        cmake_path(GET source STEM name)
        vml_simd_options(simd_options ${source})
        set(object ${CMAKE_CURRENT_BINARY_DIR}/clang/$<CONFIG>/${name}.obj)
        set(depfile ${CMAKE_CURRENT_BINARY_DIR}/clang/$<CONFIG>/${name}.d)
        add_custom_command(OUTPUT ${object}
            COMMAND ${CMAKE_COMMAND} -E make_directory ${CMAKE_CURRENT_BINARY_DIR}/clang/$<CONFIG>
            COMMAND ${VML_CLANG_CL} /nologo /c /std:c++20 /EHsc /permissive- /utf-8 /W4 /WX
                /clang:-ffp-contract=off ${simd_options}
                /I ${CMAKE_CURRENT_SOURCE_DIR}/include /I ${CMAKE_CURRENT_SOURCE_DIR}/../platform/include
                "$<IF:$<CONFIG:Debug>,/MDd;/Od;/Z7,/MD;/O2;/DNDEBUG>"
                /clang:-MMD /clang:-MF${depfile} /Fo${object} ${CMAKE_CURRENT_SOURCE_DIR}/${source}
            MAIN_DEPENDENCY ${CMAKE_CURRENT_SOURCE_DIR}/${source}
            DEPENDS ${vml_engine_compiler_file}
            DEPFILE ${depfile}
            COMMENT "clang-cl ${source}"
            COMMAND_EXPAND_LISTS VERBATIM)
        target_sources(vml_core PRIVATE ${object})
    endforeach()
else()
    if(MSVC AND NOT CMAKE_CXX_COMPILER_ID STREQUAL "Clang")
        message(WARNING "clang-cl not found: MSVC compiles the SSIMULACRA2 and Butteraugli engines, with the "
            "same scores but slower (core/CMakeLists.txt). Install LLVM (winget install LLVM.LLVM) and "
            "delete CMakeCache.txt, or set VML_CLANG_CL.")
    endif()
    target_sources(vml_core PRIVATE ${vml_engine_sources})
    foreach(source IN LISTS vml_engine_sources)
        vml_simd_options(simd_options ${source})
        set_property(SOURCE ${source} PROPERTY COMPILE_OPTIONS "${simd_options}")
    endforeach()
    # The app's precompiled header is compiled for every CPU, unlike these.
    set_property(SOURCE ${vml_engine_sources} PROPERTY SKIP_PRECOMPILE_HEADERS ON)
endif()
# The app's version, for every part of it: shown, compared by the update
# check with GitHub's latest release, and written into what the app saves
# (vml/build_info.h).
target_compile_definitions(vml_core PUBLIC VML_VERSION="${PROJECT_VERSION}")
# The commit the app is built from (build_info.h's build_commit): asked of
# git at every build, its file rewritten only when the commit changed.
set(vml_build_commit_file ${CMAKE_CURRENT_BINARY_DIR}/generated/build_commit.cpp)
add_custom_target(vml_build_commit
    COMMAND ${CMAKE_COMMAND} -DSOURCE_DIR=${PROJECT_SOURCE_DIR} -DOUTPUT=${vml_build_commit_file}
            -P ${CMAKE_CURRENT_SOURCE_DIR}/build_commit.cmake
    BYPRODUCTS ${vml_build_commit_file}
    VERBATIM)
target_sources(vml_core PRIVATE ${vml_build_commit_file})
add_dependencies(vml_core vml_build_commit)
# The decoders' scaler (native/scale/scale_filter.h), which decode_plan.cpp
# checks FFmpeg's scale filter against.
target_include_directories(vml_core PRIVATE ../../native/scale)
# The film grain rule the scoring decoder and Video Compare's decode by
# (native/grain/grain_decoding.h, plain C++).
add_library(vml_decoder_contracts INTERFACE)
target_include_directories(vml_decoder_contracts INTERFACE decoder ../../native/grain ../../native/av2
                           "${PROJECT_BINARY_DIR}/generated")
target_include_directories(vml_core PRIVATE ../../native)
target_link_libraries(vml_core PRIVATE vml_decoder_contracts)
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    find_package(PkgConfig QUIET)
    if(PkgConfig_FOUND)
        pkg_check_modules(VAAPI QUIET IMPORTED_TARGET libva-drm>=1.8 libva)
        if(VAAPI_FOUND)
            target_sources(vml_core PRIVATE src/vaapi_linux.cpp)
            target_compile_definitions(vml_core PRIVATE VML_HAVE_VAAPI)
            target_link_libraries(vml_core PRIVATE PkgConfig::VAAPI)
        endif()
    endif()
endif()
set_property(SOURCE src/raw_packets.cpp APPEND PROPERTY INCLUDE_DIRECTORIES
             "${CMAKE_CURRENT_SOURCE_DIR}/../../native/ffmpeg/include")
set_property(SOURCE src/raw_packets.cpp PROPERTY SKIP_PRECOMPILE_HEADERS ON)
vml_precompile_headers(vml_core ${VML_STD_PCH_HEADERS} <nlohmann/json.hpp>)
# libvmaf-fast's public headers, at the commit of the library the app ships
# (third_party/README.md). SYSTEM: their warnings are not ours to fix.
add_library(vml_metric_abi INTERFACE)
target_include_directories(vml_metric_abi SYSTEM INTERFACE ../third_party/libvmaf-fast/include)
target_link_libraries(vml_core PRIVATE vml_metric_abi)
target_link_libraries(vml_core PUBLIC vml_platform nlohmann_json PRIVATE vml_compile_options vml_miniz vml_sqlite)
if(APPLE)
    # Which codecs the Mac's GPU decodes, and VideoToolbox's set-up ahead of
    # its first decoder (decoder_detection.cpp).
    target_link_libraries(vml_core PUBLIC "-framework VideoToolbox" "-framework CoreMedia" "-framework CoreFoundation")
endif()
