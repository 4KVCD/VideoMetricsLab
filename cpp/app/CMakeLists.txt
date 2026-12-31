# The window: its code (vml_app, which the tests use too) and the program, VideoMetricsLab. Built where Qt 6.5 or newer
# is found (CMAKE_PREFIX_PATH names Qt's folder: README.md); without Qt, the rest is built and the window is left out.
find_package(Qt6 6.5 QUIET COMPONENTS Concurrent Network Widgets)
if(NOT Qt6_FOUND)
    message(STATUS "Qt 6 not found: the window is not built (CMAKE_PREFIX_PATH names Qt's folder)")
    return()
endif()

add_library(vml_app STATIC
    app_dialog.cpp
    background_tasks.cpp
    bd_rate_panel.cpp
    black_bars_ahead.cpp
    bitrate_panel.cpp
    bitrate_panel_graph.cpp
    bitrate_panel_scan.cpp
    bitrate_queue.cpp
    chart.cpp
    chart_drawing.cpp
    hover_pacer.cpp
    chevron_icons.cpp
    click_twice.cpp
    combo_behaviour.cpp
    comparison_file_controller.cpp
    cvvdp_display_dialog.cpp
    frame_drag.cpp
    frame_loop.cpp
    kept_stills.cpp
    known_black_bars.cpp
    dev_tools.cpp
    dialogs.cpp
    export_image.cpp
    export_indicator.cpp
    export_panel.cpp
    ffmpeg_download_dialog.cpp
    ffmpeg_presence.cpp
    export_queue.cpp
    exports.cpp
    file_checks.cpp
    file_writes.cpp
    floating_readout.cpp
    formatting.cpp
    frame_compare_input.cpp
    frame_compare_inspect.cpp
    frame_compare_panel.cpp
    frame_compare_playback.cpp
    frame_compare_stills.cpp
    frame_controls.cpp
    frame_view.h
    graph_bundle.cpp
    graph_lines.cpp
    graph_panel.cpp
    graph_panel_exports.cpp
    i18n.cpp
    key_bindings.cpp
    key_guide.cpp
    keyboard.cpp
    main_window.cpp
    main_window_alignment.cpp
    main_window_close.cpp
    main_window_graph.cpp
    main_window_hosts.cpp
    main_window_metrics.cpp
    main_window_rows.cpp
    rows_model.cpp
    saved_lookups.cpp
    window_run.cpp
    relocate_dialog.cpp
    resample_target_dialog.cpp
    main_window_dev.cpp
    main_window_ui.cpp
    notifier.cpp
    main_window_run_files.cpp
    main_window_saved_scores.cpp
    main_window_source.cpp
    modern_style.cpp
    metric_graph.cpp
    metric_list.cpp
    metric_page.cpp
    metric_order.cpp
    popup_panel.cpp
    progress_panel.cpp
    callout.cpp
    waiting_note.cpp
    ffmpeg_setup_dialog.cpp
    in_place_name.cpp
    graph_legend.cpp
    style_sheet.cpp
    text_panel.cpp
    text_size.cpp
    options_controller.cpp
    options_panel.cpp
    options_panel_devices.cpp
    panel_field.cpp
    playback_status.cpp
    playback_worker.cpp
    panel_exports.cpp
    quick_save.cpp
    rate_curve_chart.cpp
    result_tabs.cpp
    run_controller.cpp
    run_controller_plan.cpp
    run_notifications.cpp
    run_status.cpp
    run_waits.cpp
    run_words.cpp
    remembered_videos.cpp
    results_export.cpp
    row_additions.cpp
    row_cells.cpp
    row_metrics.cpp
    row_state.cpp
    resolved_paths.cpp
    readout_layout.cpp
    screen_frame_clock.cpp
    statistics_table.cpp
    saved_audit_dialog.cpp
    saved_deletion.cpp
    saved_results_actions.cpp
    saved_results_details.cpp
    saved_results_panel.cpp
    saved_score_details.cpp
    segment_rules_editor.cpp
    self_test.cpp
    series_colors.cpp
    saved_period.cpp
    settings_metrics.cpp
    settings_panel.cpp
    settings_panel_transfer.cpp
    settings_saved_results.cpp
    settings_search.cpp
    settings_storage.cpp
    shortcuts.cpp
    stills_at_times_dialog.cpp
    shortcuts_page.cpp
    settings_appearance.cpp
    settings_notifications.cpp
    run_badge.cpp
    stream_records.cpp
    theme.cpp
    theme_colours.cpp
    title_buttons.cpp
    update_notice.cpp
    update_offer.cpp
    update_panel.cpp
    video_compare_playback.cpp
    video_compare_view.cpp
    native_playback_parts.h native_pool.cpp decoder_mailbox.cpp
    video_lines.cpp
    video_names.cpp
    videos_table.cpp
    widgets.cpp
    label_widgets.cpp
    layout_widgets.cpp
    line_statistics.cpp
    tab_widgets.cpp
    table_widgets.cpp
    window_reads.cpp
    window_exports.cpp
    window_shortcuts.cpp
    worst_frame_list.cpp
    worst_frames_actions.cpp
    worst_frames_refresh.cpp
    worst_frames_tab.cpp
    worst_stepper.cpp
    zoom.cpp
)
set_target_properties(vml_app PROPERTIES AUTOMOC ON)
target_include_directories(vml_app PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(vml_app PRIVATE vml_decoder_contracts)
target_link_libraries(vml_app PUBLIC vml_application Qt6::Concurrent Qt6::Network Qt6::Widgets PRIVATE vml_compile_options)
vml_precompile_headers(vml_app ${VML_STD_PCH_HEADERS} ${VML_QT_PCH_HEADERS})
# The display's HDR state for Video Compare (display_hdr.h): macOS asks its
# NSScreen (AppKit), the others vml_platform.
# The watch on the app being hidden (app_hide.h) is macOS's alone.
if(APPLE)
    target_sources(vml_app PRIVATE app_hide_mac.mm display_hdr_mac.mm)
    set_source_files_properties(app_hide_mac.mm display_hdr_mac.mm PROPERTIES COMPILE_OPTIONS -fobjc-arc)
    target_link_libraries(vml_app PUBLIC "-framework AppKit")
else()
    target_sources(vml_app PRIVATE app_hide.cpp display_hdr.cpp)
endif()

if(WIN32)
    target_sources(vml_app PRIVATE theme_windows.cpp title_bar_windows.cpp)
    target_link_libraries(vml_app PUBLIC dwmapi)  # DwmFlush (screen_frame_clock.cpp)
else()
    target_sources(vml_app PRIVATE theme_posix.cpp)
endif()

# File inspection, decoding helpers and conversion use FFmpeg without
# a window, a graphics device or an audio endpoint. Keep this boundary
# enforced by the target's includes and link dependencies.
function(vml_add_playback_media)
    add_library(vml_playback_headers INTERFACE)
    target_include_directories(vml_playback_headers SYSTEM INTERFACE
        ${PROJECT_SOURCE_DIR}/../native/ffmpeg/include
        ${PROJECT_SOURCE_DIR}/../native/dav1d
        ${PROJECT_SOURCE_DIR}/../native)

    add_library(vml_playback_media OBJECT
        container_keyframes.cpp ffmpeg_runtime.cpp frame_types.cpp native_dav1d.cpp native_probe.cpp
        seek_skipping.cpp sound_converter.cpp sound_queue.cpp yuv_upload.cpp)
    target_compile_definitions(vml_playback_media PRIVATE VML_FFMPEG_MEDIA $<$<BOOL:${WIN32}>:NOMINMAX>)
    target_link_libraries(vml_playback_media PRIVATE
        Qt6::Core vml_core vml_decoder_contracts vml_playback_headers vml_compile_options)
    target_link_libraries(vml_app PRIVATE vml_playback_media)
endfunction()

# A backend supplies its device, surfaces, presentation and audio output.
function(vml_native_player)
    vml_add_playback_media()
    target_link_libraries(vml_app PRIVATE vml_playback_headers)
    target_sources(vml_app PRIVATE native_backend.cpp native_common.cpp native_decoder.cpp
        native_surfaces.cpp native_soundtrack.cpp ${ARGN})
    target_compile_definitions(vml_app PRIVATE VML_NATIVE_PLAYBACK)
    set_property(TARGET vml_app PROPERTY VML_NATIVE_PLAYBACK TRUE)
endfunction()

if(WIN32 AND MSVC)
    # Video Compare's native playback: FFmpeg's libraries (resources/tools/
    # ffmpeg, built by scripts/build_ffmpeg_decoders.ps1, which vendors their
    # headers and exports into native/ffmpeg) and Direct3D 11. They are
    # linked through import libraries made from their exports, and loaded
    # only when first called (ffmpeg_runtime.cpp loads them by their paths
    # first), so that the window starts without them.
    set(vml_ffmpeg ${PROJECT_SOURCE_DIR}/../native/ffmpeg)
    set(vml_ffmpeg_imports)
    foreach(dll IN LISTS vml_ffmpeg_libraries)
        get_filename_component(library "${dll}" NAME_WE)
        set(import ${CMAKE_CURRENT_BINARY_DIR}/ffmpeg/${library}.lib)
        add_custom_command(OUTPUT ${import}
            COMMAND ${CMAKE_AR} /nologo /machine:x64 /def:${vml_ffmpeg}/lib/${library}.def /name:${dll}
                    /out:${import}
            DEPENDS ${vml_ffmpeg}/lib/${library}.def
            VERBATIM)
        list(APPEND vml_ffmpeg_imports ${import})
        target_link_options(vml_app INTERFACE /DELAYLOAD:${dll})
    endforeach()
    add_custom_target(vml_ffmpeg_imports DEPENDS ${vml_ffmpeg_imports})
    add_dependencies(vml_app vml_ffmpeg_imports)
    vml_native_player(native_device.cpp native_d3d11_scaler.cpp native_surfaces_windows.cpp
                      native_presentation.cpp sound_output_windows.cpp)
    target_link_libraries(vml_app PUBLIC ${vml_ffmpeg_imports} delayimp d3d11 dxgi dxguid)
    target_compile_definitions(vml_app PRIVATE NOMINMAX)
endif()

# Video Compare's native playback on macOS: FFmpeg's libraries with
# VideoToolbox's decoding and dav1d (resources/tools/ffmpeg, built by
# scripts/build_ffmpeg_decoders_macos.sh and build_dav1d_macos.sh, not
# committed), Metal to draw and CoreAudio for the soundtrack. Built where
# FFmpeg's libraries have been built; else the window plays with FFmpeg's
# programs. They are linked weakly, by @rpath: the window starts without
# them (ffmpeg_runtime.cpp then says they are missing), and finds them in
# the bundle (Contents/Resources/resources/tools/ffmpeg) or, in a build run
# from its folder, in the repository's.
if(APPLE)
    set(vml_ffmpeg_built ${PROJECT_SOURCE_DIR}/../resources/tools/ffmpeg)
    set(vml_ffmpeg_found TRUE)
    foreach(library IN LISTS vml_ffmpeg_libraries)
        if(NOT EXISTS ${vml_ffmpeg_built}/${library})
            set(vml_ffmpeg_found FALSE)
        endif()
    endforeach()
    if(NOT vml_ffmpeg_found)
        message(STATUS "FFmpeg's libraries are not built: Video Compare plays with FFmpeg's programs "
                       "(scripts/build_ffmpeg_decoders_macos.sh builds them)")
    else()
        vml_native_player(native_device_mac.mm native_surfaces_mac.cpp native_presentation_mac.mm sound_output_mac.cpp)
        set_source_files_properties(native_device_mac.mm native_presentation_mac.mm PROPERTIES COMPILE_OPTIONS -fobjc-arc)
        foreach(library IN LISTS vml_ffmpeg_libraries)
            target_link_options(vml_app INTERFACE "LINKER:-weak_library,${vml_ffmpeg_built}/${library}")
        endforeach()
        # The repository's copy, for a build run from its folder (the release
        # script deletes this run path from the bundle's program).
        target_link_options(vml_app INTERFACE "LINKER:-rpath,${vml_ffmpeg_built}")
        target_link_libraries(vml_app PUBLIC "-framework AppKit" "-framework AudioToolbox" "-framework CoreAudio"
                                             "-framework CoreMedia" "-framework CoreVideo" "-framework Metal"
                                             "-framework QuartzCore" "-framework VideoToolbox")
    endif()
endif()

if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    set(VML_LINUX_MEDIA_ROOT "" CACHE PATH "Installation prefix of the pinned FFmpeg build for native playback")
    if(VML_LINUX_MEDIA_ROOT)
        find_package(Qt6 REQUIRED COMPONENTS OpenGLWidgets)
        find_package(PkgConfig REQUIRED)
        pkg_check_modules(PULSE REQUIRED IMPORTED_TARGET libpulse)
        pkg_check_modules(PLACEBO REQUIRED IMPORTED_TARGET libplacebo>=7.351)
        pkg_check_modules(EGL REQUIRED IMPORTED_TARGET egl)
        find_package(Vulkan REQUIRED)
        vml_native_player(vulkan_playback_linux.cpp vvc_planes_linux.cpp cuda_upload_linux.cpp dma_linux.cpp dma_textures_linux.cpp vvc_linux.cpp hdr_linux.cpp
                          native_device_linux.cpp native_surfaces_linux.cpp native_presentation_linux.cpp
                          sound_output_linux.cpp cuda_textures_linux.cpp)
        set_source_files_properties(vvc_planes_linux.cpp vulkan_playback_linux.cpp cuda_upload_linux.cpp dma_linux.cpp vvc_linux.cpp cuda_textures_linux.cpp PROPERTIES INCLUDE_DIRECTORIES
            "${PROJECT_SOURCE_DIR}/../native;${VML_LINUX_MEDIA_ROOT}/include")
        target_link_libraries(vml_app PRIVATE Vulkan::Vulkan Qt6::OpenGLWidgets PkgConfig::PULSE PkgConfig::PLACEBO PkgConfig::EGL)
        foreach(library IN LISTS vml_ffmpeg_libraries)
            set(path "${VML_LINUX_MEDIA_ROOT}/lib/${library}")
            if(NOT EXISTS "${path}")
                message(FATAL_ERROR "Missing native playback library ${path}")
            endif()
            target_link_libraries(vml_app PUBLIC "${path}")
        endforeach()
    endif()
endif()

if(NOT TARGET vml_playback_media)
    target_sources(vml_app PRIVATE frame_types.cpp)  # No packet reader without FFmpeg.
endif()

add_executable(VideoMetricsLab WIN32 MACOSX_BUNDLE main.cpp)
target_link_libraries(VideoMetricsLab PRIVATE vml_app vml_compile_options)
if(CMAKE_SYSTEM_NAME STREQUAL "Linux" AND VML_LINUX_MEDIA_ROOT)
    target_compile_definitions(VideoMetricsLab PRIVATE
        VML_MESA_D3D12_DRIVER="/usr/lib/${CMAKE_LIBRARY_ARCHITECTURE}/dri/d3d12_dri.so")
endif()
if(APPLE)
    # An app bundle, VideoMetricsLab.app; built for the macOS the presets set
    # (CMAKE_OSX_DEPLOYMENT_TARGET: 14.4, Qt 6.12's earliest).
    set_target_properties(VideoMetricsLab PROPERTIES
        MACOSX_BUNDLE_INFO_PLIST ${PROJECT_SOURCE_DIR}/packaging/macos/Info.plist.in)
    # The app's icon, in Contents/Resources (Info.plist's CFBundleIconFile):
    # Finder's and the Dock's.
    target_sources(VideoMetricsLab PRIVATE icons/VideoMetricsLab.icns)
    set_source_files_properties(icons/VideoMetricsLab.icns PROPERTIES MACOSX_PACKAGE_LOCATION Resources)
    # The bundle's FFmpeg libraries, for native playback.
    target_link_options(VideoMetricsLab PRIVATE "LINKER:-rpath,@executable_path/../Resources/resources/tools/ffmpeg")
endif()
if(MSVC)
    # Long paths, as vml-cli (cli/CMakeLists.txt); and the app's icon.
    target_sources(VideoMetricsLab PRIVATE ../cli/vml-cli.manifest icons/VideoMetricsLab.rc)
endif()

if(WIN32)
    # Qt's translations of its own dialogs and buttons (qtbase_<code>.qm), for
    # each language the window has a catalog for (resources/translations) and
    # Qt has translated, put in the translations folder beside `target`: Qt
    # looks there for a program with its libraries beside it (QLibraryInfo;
    # install_qt_translations in i18n.h). The package takes the program's.
    # windeployqt's own would join every module's catalogs with lconvert,
    # which a Qt of qtbase alone does not have. Nothing where Qt's
    # translations (qttranslations) are not installed.
    function(vml_deploy_qt_translations target)
        set(qt_translations "${QT6_INSTALL_PREFIX}/${QT6_INSTALL_TRANSLATIONS}")
        file(GLOB catalogs "${PROJECT_SOURCE_DIR}/../resources/translations/*.json")
        set(files "")
        foreach(catalog IN LISTS catalogs)
            get_filename_component(code "${catalog}" NAME_WE)
            if(EXISTS "${qt_translations}/qtbase_${code}.qm")
                list(APPEND files "${qt_translations}/qtbase_${code}.qm")
            endif()
        endforeach()
        if(files)
            add_custom_command(TARGET ${target} POST_BUILD
                COMMAND ${CMAKE_COMMAND} -E make_directory "$<TARGET_FILE_DIR:${target}>/translations"
                COMMAND ${CMAKE_COMMAND} -E copy_if_different ${files} "$<TARGET_FILE_DIR:${target}>/translations"
                VERBATIM)
        endif()
    endfunction()

    # Qt's libraries and plugins beside the program, so that it runs from the
    # build folder, the same ones as the packaged app's
    # (scripts/build_release.ps1 says why the others are left out), and
    # Qt's translations. Not where VML_DEPLOY_QT is off (cpp/CMakeLists.txt).
    if(VML_DEPLOY_QT)
        add_custom_command(TARGET VideoMetricsLab POST_BUILD
            COMMAND Qt6::windeployqt --no-translations --no-system-d3d-compiler --no-system-dxc-compiler
                    --no-opengl-sw --no-compiler-runtime --skip-plugin-types generic,networkinformation
                    --exclude-plugins qcertonlybackend $<TARGET_FILE:VideoMetricsLab>
            VERBATIM)
        vml_deploy_qt_translations(VideoMetricsLab)
    endif()
endif()
