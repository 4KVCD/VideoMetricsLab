# The engine's and the command line's tests. Their expected values (reference/) are fixed data, edited only on purpose
# (README.md).
add_executable(vml_structural_bench EXCLUDE_FROM_ALL gbench.cpp)
target_link_libraries(vml_structural_bench PRIVATE vml_core)
target_compile_features(vml_structural_bench PRIVATE cxx_std_20)

# Keep the ZIP reader and miniz headers out of the window tests' precompiled header.
add_library(vml_test_zip STATIC unit/test_zip.cpp)
target_link_libraries(vml_test_zip PRIVATE vml_compile_options vml_miniz)

# Only helpers belong here. Keep test registrations in the executables so
# the linker cannot discard translation units that contain only tests.
add_library(vml_test_support STATIC unit/reference.cpp unit/saved_scores.cpp unit/test_scopes.cpp)
target_link_libraries(vml_test_support PRIVATE vml_core vml_compile_options gtest)
target_compile_definitions(vml_test_support PRIVATE VML_REFERENCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}/reference")

add_executable(vml_tests
    unit/main.cpp
    unit/frame_clock_limits.cpp
    unit/cli_reports_test.cpp
    unit/media_limits.cpp
    unit/sampled_metrics_test.cpp
    unit/preview_reader_test.cpp
    unit/adding_a_metric_test.cpp
    unit/app_log_test.cpp
    unit/av2_stream_test.cpp
    unit/bd_rate_test.cpp
    unit/bitrate_test.cpp
    unit/black_bars_rule_test.cpp
    unit/cancel_test.cpp
    unit/chroma_split_test.cpp
    unit/cli_notify_test.cpp
    unit/cli_test.cpp
    unit/cli_guide_test.cpp
    unit/dashboard_test.cpp
    unit/comparison_list_test.cpp
    unit/comparison_run_test.cpp
    unit/content_alignment_test.cpp
    unit/comparison_list_file_test.cpp
    unit/metric_availability_test.cpp
    unit/cpu_pair_scorer_test.cpp
    unit/cvvdp_test.cpp
    unit/decisions_test.cpp
    unit/decode_fallback_test.cpp
    unit/describe_test.cpp
    unit/difference_test.cpp
    unit/ffmpeg_download_test.cpp
    unit/ffmpeg_run_test.cpp
    unit/ffmpeg_tools_test.cpp
    unit/ffprobe_test.cpp
    unit/frame_extract_test.cpp
    unit/still_pairs_test.cpp
    unit/frame_pairing_test.cpp
    unit/frame_range_test.cpp
    unit/frame_times_test.cpp
    unit/gpu_frames_test.cpp
    unit/gpu_share_test.cpp
    unit/gpu_checks_test.cpp
    unit/gpu_vmaf_test.cpp
    unit/grain_feed_test.cpp
    unit/isolated_test.cpp
    unit/job_runner_test.cpp
    unit/library_test.cpp
    unit/libvmaf_test.cpp
    unit/memory_fit_test.cpp
    unit/cache_fixture.cpp
    unit/metric_cache_test.cpp
    unit/saved_scaler_test.cpp
    unit/saved_index_test.cpp
    unit/saved_streams_test.cpp
    unit/saved_compatibility_test.cpp
    unit/saved_relocation_test.cpp
    unit/saved_audit_test.cpp
    unit/metric_switches_test.cpp
    unit/metrics_test.cpp
    unit/notifications_test.cpp
    unit/number_format_test.cpp
    unit/pair_job_test.cpp
    unit/pair_transport_test.cpp
    unit/one_keyframe_test.cpp
    unit/read_ahead_test.cpp
    unit/packet_listing_test.cpp
    unit/pass_clock_test.cpp
    unit/picture_placement_test.cpp
    unit/range_seek_test.cpp
    unit/direct_builtin_test.cpp
    unit/process_test.cpp
    unit/python_json_test.cpp
    unit/raw_keyframes_test.cpp
    unit/results_summary_test.cpp
    unit/run_file_test.cpp
    unit/run_again_test.cpp
    unit/simd_kernels_test.cpp
    unit/stage_run_test.cpp
    unit/run_json_test.cpp
    unit/video_words_test.cpp
    unit/run_sequences_test.cpp
    unit/run_states_test.cpp
    unit/video_progress_test.cpp
    unit/video_state_test.cpp
    unit/planar_pictures_test.cpp
    unit/scale_filter_test.cpp
    unit/schemas_test.cpp
    unit/settings_test.cpp
    unit/settings_writer_test.cpp
    unit/settings_transfer_test.cpp
    unit/sha256_test.cpp
    unit/speed_history_test.cpp
    unit/stats_test.cpp
    unit/weak_frames_test.cpp
    unit/temp_files_test.cpp
    unit/text_case_test.cpp
    unit/update_check_test.cpp
    unit/film_grain_detect_test.cpp
    unit/film_grain_scoring_test.cpp
    unit/hevc_start_test.cpp
    unit/native_playback_test.cpp
    unit/notices_test.cpp
    unit/soundtrack_clock_test.cpp
    unit/source_rules_test.cpp
    unit/video_playback_test.cpp
    unit/video_reader_test.cpp
    unit/vmaf_hdr_test.cpp
    unit/vmaf_vulkan_test.cpp
    unit/vship_pass_test.cpp
    unit/vship_test.cpp
    unit/vulkan_instance_test.cpp
    unit/submission_fence_test.cpp
    unit/write_queue_test.cpp
)
target_link_libraries(vml_tests PRIVATE vml_metric_abi vml_decoder_contracts vml_test_zip vml_test_support)
target_link_libraries(vml_tests PRIVATE vml_cli vml_core vml_compile_options vml_miniz vml_sqlite nlohmann_json gtest)  # its own main (unit/main.cpp)
set_source_files_properties(unit/vulkan_instance_test.cpp PROPERTIES
    INCLUDE_DIRECTORIES "${CMAKE_CURRENT_SOURCE_DIR}/../../native/vulkan")
target_include_directories(vml_tests PRIVATE ../../native)  # the decoders' headers the app shares (av2/display_order.h, av2/splot_api.h, software/one_keyframe.h, amd/hevc_start.h)
target_include_directories(vml_tests PRIVATE ../core/src)  # core's parts its tests reach (temp_files_parts.h)
target_include_directories(vml_tests PRIVATE ../application/src)  # (sample_search.h)
if(WIN32 AND MSVC)
    # Video Compare's presenter (native/d3d11_tonemap.cpp), its shader and
    # its window, drawn by Direct3D 11's software rasteriser. One file: it
    # includes d3d11_tonemap.cpp, which a second would define again.
    target_sources(vml_tests PRIVATE unit/present_picture_test.cpp)
    set_property(SOURCE unit/present_picture_test.cpp PROPERTY SKIP_PRECOMPILE_HEADERS ON)
    target_link_libraries(vml_tests PRIVATE d3d11 d3dcompiler dxgi gdi32 user32)
endif()
vml_precompile_headers(vml_tests ${VML_STD_PCH_HEADERS} <gtest/gtest.h> <nlohmann/json.hpp>)
target_compile_definitions(vml_tests PRIVATE
    VML_SOURCE_DIR="${PROJECT_SOURCE_DIR}"  # source_rules_test.cpp
    VML_REFERENCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}/reference"
    VML_SCHEMA_DIR="${PROJECT_SOURCE_DIR}/../docs/schemas"  # the JSON Schemas (schemas_test.cpp)
    VML_TEST_CHILD="$<TARGET_FILE:vml_test_child>"
    VML_TEST_LIBRARY="$<TARGET_FILE:vml_test_library>"
    VML_FAKE_VSHIP="$<TARGET_FILE:vml_fake_vship>"
    VML_CLI="$<TARGET_FILE:vml-cli>")  # the program isolated work runs in

# A program for the process tests to start: it echoes, fails, or sleeps.
add_executable(vml_test_child unit/test_child.cpp)
target_link_libraries(vml_test_child PRIVATE vml_compile_options)
if(NOT WIN32)
    # Its programs started as the app starts them (spawn-hold).
    target_link_libraries(vml_test_child PRIVATE vml_platform)
endif()

# A library for the library test to load.
add_library(vml_test_library SHARED unit/test_library.cpp)
target_link_libraries(vml_test_library PRIVATE vml_compile_options)

# A stand-in for Vship's library, for the probe's tests: named as Vship's is.
add_library(vml_fake_vship SHARED unit/fake_vship.cpp)
target_link_libraries(vml_fake_vship PRIVATE vml_compile_options)
target_compile_definitions(vml_fake_vship PRIVATE _CRT_SECURE_NO_WARNINGS)  # getenv and strncpy, as Vship's C API needs
set_target_properties(vml_fake_vship PROPERTIES PREFIX "" OUTPUT_NAME libvship
                      RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/fake_vship"
                      LIBRARY_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/fake_vship")
add_dependencies(vml_tests vml_test_child vml_test_library vml_fake_vship vml-cli)

add_subdirectory(frozen)  # temporary, until the refactor ends

# Unit tests only, each at most 100 ms (gtest's own time, in a Release
# build): the check before every commit. Real videos are scored by the
# golden suite (tests/golden); playback and the window are checked by hand.
#
# Each test program runs as a few ctest tests, gtest's shards of its tests,
# not as one process per test: starting a process (and loading Qt) costs
# more than most tests do (2026-11-02: 39 of the suite's 42 s of process
# time). A shard that fails prints the failing tests by name.
# A CTest run owns its selection. Ambient Google Test filters, sharding
# or a zero repeat count must not turn a required group into an empty pass.
# Use ctest --repeat or run the binary directly for custom repetitions.
function(vml_add_test_shard name target shards index filter)
    add_test(NAME ${name} COMMAND ${target} --gtest_filter=${filter} --gtest_repeat=1
             --gtest_fail_if_no_test_linked --gtest_fail_if_no_test_selected)
    set_tests_properties(${name} PROPERTIES
        ENVIRONMENT "GTEST_TOTAL_SHARDS=${shards};GTEST_SHARD_INDEX=${index}"
        ENVIRONMENT_MODIFICATION "GTEST_SHARD_STATUS_FILE=unset:"
        LABELS unit ${ARGN})
endfunction()

function(vml_add_test_shards name target shards filter)
    math(EXPR last "${shards} - 1")
    foreach(index RANGE ${last})
        vml_add_test_shard(${name}_${index} ${target} ${shards} ${index} "${filter}" ${ARGN})
    endforeach()
endfunction()

# The tests that run work on the PC's GPU run in one shard of their own, under
# a lock, so that ctest -j never runs two at once: side by side they could use
# up a smaller PC's memory (they crashed a 14 GB laptop with an AMD 780M).
set(gpu_suites "GpuFrames.*:VmafVulkan.*:Vship.*")
vml_add_test_shards(vml_tests vml_tests 8 "-${gpu_suites}")
vml_add_test_shards(vml_tests_gpu vml_tests 1 "${gpu_suites}" RESOURCE_LOCK gpu)

# Generated pictures and packet timestamps for the pipe readers.
add_executable(vml_picture_source unit/picture_source.cpp)
target_compile_features(vml_picture_source PRIVATE cxx_std_20)
add_dependencies(vml_tests vml_picture_source)
set_property(SOURCE unit/seek_reader_test.cpp unit/preview_reader_test.cpp unit/score_pipe_test.cpp unit/perceptual_pipe_test.cpp APPEND PROPERTY COMPILE_DEFINITIONS VML_REPLY_TOOL="$<TARGET_FILE:vml_picture_source>")
if(WIN32)
    target_sources(vml_tests PRIVATE unit/raw_packets_test.cpp unit/seek_reader_test.cpp
                   unit/perceptual_pipe_test.cpp unit/score_pipe_test.cpp)
    # The loader caches the first decoder for the process lifetime. Give the
    # simulated ABI its own resource folder and test process.
    add_library(vml_sim_decoder SHARED unit/simulated_decoder.cpp)
    target_compile_features(vml_sim_decoder PRIVATE cxx_std_20)
    set_target_properties(vml_sim_decoder PROPERTIES OUTPUT_NAME vpl_frames PREFIX ""
        WINDOWS_EXPORT_ALL_SYMBOLS ON
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/sim/$<CONFIG>/native")
    add_executable(vml_decoder_tests unit/decoder_stream_test.cpp)
    target_link_libraries(vml_decoder_tests PRIVATE vml_test_support vml_core vml_compile_options gtest_main)
    target_compile_definitions(vml_decoder_tests PRIVATE
        VML_REPLY_TOOL="$<TARGET_FILE:vml_picture_source>"
        VML_SIM_ROOT="${CMAKE_CURRENT_BINARY_DIR}/sim/$<CONFIG>")
    add_dependencies(vml_decoder_tests vml_sim_decoder vml_picture_source)
    vml_add_test_shard(decoder_stream vml_decoder_tests 1 0 "*" TIMEOUT 30)
endif()

# The bundled libraries are those docs/THIRD_PARTY.md names.
add_test(NAME bundled_dlls COMMAND ${CMAKE_COMMAND} -DREPOSITORY=${CMAKE_CURRENT_SOURCE_DIR}/../.. -P
                                   ${CMAKE_CURRENT_SOURCE_DIR}/check_bundled_dlls.cmake)
set_tests_properties(bundled_dlls PROPERTIES LABELS unit)

# The window's tests, where the window is built (app/CMakeLists.txt). They
# run with no screen, each in a profile of its own (app/main.cpp).
if(TARGET vml_app)
    find_package(Qt6 REQUIRED COMPONENTS Test)
    add_executable(vml_app_tests
        app/editor_limits.cpp
        app/export_actions_test.cpp
        app/compare_workflows.cpp
        app/background_tasks_test.cpp
        app/bd_rate_panel_test.cpp
        app/bitrate_panel_test.cpp
        app/bitrate_queue_test.cpp
        app/cant_start_test.cpp
        app/graph_bundle_test.cpp
        app/chart_test.cpp
        app/click_twice_test.cpp
        app/export_indicator_test.cpp
        app/export_panel_test.cpp
        app/exports_test.cpp
        app/file_checks_test.cpp
        app/ffmpeg_presence_test.cpp
        app/film_grain_control_test.cpp
        app/focus_stays_near_test.cpp
        app/frame_drag_test.cpp
        app/video_compare_state_test.cpp
        app/cvvdp_display_dialog_test.cpp
        app/resample_target_dialog_test.cpp
        app/relocate_dialog_test.cpp
        app/resolved_paths_test.cpp
        app/row_additions_test.cpp
        app/rows_model_test.cpp
        app/row_metrics_test.cpp
        app/row_cells_test.cpp
        app/progress_panel_test.cpp
        app/run_badge_test.cpp
        app/run_status_test.cpp
        app/video_lines_test.cpp
        app/saved_lookups_test.cpp
        app/window_asking_test.cpp
        app/window_close_test.cpp
        app/window_run_test.cpp
        app/run_notifications_test.cpp
        app/frame_compare_test.cpp
        app/graph_panel_test.cpp
        app/series_colors_test.cpp
        app/worst_frames_tab_test.cpp
        app/title_bar_test.cpp
        app/update_offer_test.cpp
        app/i18n_test.cpp
        app/dev_tools_test.cpp
        app/keyboard_test.cpp
        app/main.cpp
        app/metric_list_test.cpp
        app/metric_page_test.cpp
        app/notifier_test.cpp
        app/options_panel_test.cpp
        app/playback_test.cpp
        app/decoder_mailbox_test.cpp
        app/native_pool_test.cpp
        app/quick_save_test.cpp
        app/results_export_test.cpp
        app/saved_results_panel_test.cpp
        app/saved_period_test.cpp
        app/settings_panel_test.cpp
        app/tab_focus_test.cpp
        app/table_selection_test.cpp
        app/theme_test.cpp
        app/theme_colours_test.cpp
        app/tool_tips_test.cpp
        app/video_names_test.cpp
        app/videos_table_test.cpp
        app/vship_names_test.cpp
        app/wrapping_label_test.cpp
    )
    target_include_directories(vml_app_tests PRIVATE unit)
    if(CMAKE_SYSTEM_NAME STREQUAL "Linux" AND VML_LINUX_MEDIA_ROOT)
        find_package(PkgConfig REQUIRED)
        pkg_check_modules(HDR_TEST REQUIRED IMPORTED_TARGET libplacebo>=7.351)
        target_link_libraries(vml_app_tests PRIVATE PkgConfig::HDR_TEST)
        set_source_files_properties(app/native_pool_test.cpp PROPERTIES INCLUDE_DIRECTORIES "${VML_LINUX_MEDIA_ROOT}/include")
        target_compile_definitions(vml_app_tests PRIVATE VML_TEST_HDR)
    endif()
    target_link_libraries(vml_app_tests PRIVATE vml_app vml_test_zip vml_test_support Qt6::Test vml_compile_options nlohmann_json gtest)
    vml_precompile_headers(vml_app_tests ${VML_STD_PCH_HEADERS} ${VML_QT_PCH_HEADERS} <QTest> <gtest/gtest.h> <nlohmann/json.hpp>)
    target_compile_definitions(vml_app_tests PRIVATE
        VML_SOURCE_DIR="${PROJECT_SOURCE_DIR}"  # the sources, for theme_colours_test.cpp
        VML_TEST_MEDIA_DIR="${CMAKE_CURRENT_SOURCE_DIR}/media"  # small crafted streams (media/README.md)
        VML_TEST_CHILD="$<TARGET_FILE:vml_test_child>"
        VML_CLI="$<TARGET_FILE:vml-cli>")  # the program isolated work runs in
    add_dependencies(vml_app_tests vml-cli vml_test_child)
    if(WIN32 AND MSVC)
        target_compile_definitions(vml_app_tests PRIVATE NOMINMAX)
    endif()
    if(APPLE)
        target_sources(vml_app_tests PRIVATE app/tab_keys_test.cpp)  # Control+Tab, the Mac's
    endif()
    if(TARGET vml_playback_media)
        target_sources(vml_app_tests PRIVATE
            app/frame_types_test.cpp app/native_probe_test.cpp app/native_upload_test.cpp
            app/seek_skipping_test.cpp app/sound_queue_test.cpp)
        target_link_libraries(vml_app_tests PRIVATE vml_playback_headers)
    endif()
    get_target_property(vml_native_player_enabled vml_app VML_NATIVE_PLAYBACK)
    if(APPLE AND vml_native_player_enabled)
        target_sources(vml_app_tests PRIVATE app/native_pacing_test.cpp app/soundtrack_test.cpp)
    endif()
    if(WIN32 AND VML_DEPLOY_QT)
        # Qt beside the tests, with the platform they run on, and Qt's
        # translations (app/CMakeLists.txt); before the tests are listed,
        # which starts them.
        add_custom_command(TARGET vml_app_tests POST_BUILD
            COMMAND Qt6::windeployqt --no-translations --no-system-d3d-compiler --no-opengl-sw
                    --no-compiler-runtime --include-plugins qoffscreen $<TARGET_FILE:vml_app_tests>
            VERBATIM)
        vml_deploy_qt_translations(vml_app_tests)
    endif()
    vml_add_test_shards(vml_app_tests vml_app_tests 4 "*")

    # The translation catalogs held to the window's text: building the
    # window's tests writes scripts/i18n_catalog.py's report of what each
    # catalog lacks or keeps that the text no longer has (empty: nothing),
    # again whenever the script, a catalog or a source it reads changes, and
    # I18n.EveryCatalogHasTheWindowsTextsAndNoOthers fails on a report that
    # is not empty. Made in the build, not by a ctest test: reading the
    # sources takes about 0.4 s, more than a test may.
    find_package(Python3 3.9 COMPONENTS Interpreter)
    if(Python3_Interpreter_FOUND)
        cmake_path(SET vml_repository NORMALIZE "${PROJECT_SOURCE_DIR}/..")
        file(GLOB_RECURSE i18n_sources CONFIGURE_DEPENDS
             "${PROJECT_SOURCE_DIR}/app/*.cpp" "${PROJECT_SOURCE_DIR}/app/*.h"
             "${PROJECT_SOURCE_DIR}/core/*.cpp" "${PROJECT_SOURCE_DIR}/core/*.h")
        file(GLOB i18n_catalogs CONFIGURE_DEPENDS "${vml_repository}/resources/translations/*.json")
        # Rewritten only when the list changes: a source removed or added
        # with an old time makes the report again too.
        file(CONFIGURE OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/i18n_sources.txt" CONTENT "${i18n_sources}")
        set(i18n_report "${CMAKE_CURRENT_BINARY_DIR}/i18n_catalogs.txt")
        add_custom_command(OUTPUT "${i18n_report}"
            COMMAND "${Python3_EXECUTABLE}" -I -S "${vml_repository}/scripts/i18n_catalog.py" report "${i18n_report}"
            DEPENDS "${vml_repository}/scripts/i18n_catalog.py" "${CMAKE_CURRENT_BINARY_DIR}/i18n_sources.txt"
                    ${i18n_catalogs} ${i18n_sources}
            COMMENT "Checking the translation catalogs (scripts/i18n_catalog.py)"
            VERBATIM)
        add_custom_target(vml_i18n_report DEPENDS "${i18n_report}")
        add_dependencies(vml_app_tests vml_i18n_report)
        target_compile_definitions(vml_app_tests PRIVATE VML_I18N_REPORT="${i18n_report}")
    else()
        message(WARNING "Python 3 not found: the window's tests do not check the translation catalogs "
                        "(scripts/i18n_catalog.py; I18n.EveryCatalogHasTheWindowsTextsAndNoOthers skips).")
    endif()

    # Isolate process-wide palette and style changes from the other window tests.
    add_executable(vml_appearance_tests app/appearance_test.cpp app/main.cpp)
    target_include_directories(vml_appearance_tests PRIVATE unit)
    target_link_libraries(vml_appearance_tests PRIVATE vml_app Qt6::Test vml_compile_options gtest)
    target_compile_definitions(vml_appearance_tests PRIVATE VML_CLI="$<TARGET_FILE:vml-cli>")
    add_dependencies(vml_appearance_tests vml_app_tests)
    if(WIN32 AND MSVC)
        target_compile_definitions(vml_appearance_tests PRIVATE NOMINMAX)
    endif()
    vml_add_test_shards(vml_appearance_tests vml_appearance_tests 1 "*")
endif()
