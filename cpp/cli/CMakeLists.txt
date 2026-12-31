# The command line: its code (vml_cli, which the tests use too) and the program,
# vml-cli.
add_library(vml_cli STATIC
    align.cpp
    stills_at.cpp
    argument_parser.cpp
    argument_texts.cpp
    arguments.cpp
    arguments_values.cpp
    cli_guide.cpp
    batch_file.cpp
    bdrate.cpp
    bitrate.cpp
    common.cpp
    describe.cpp
    compare.cpp
    compare_options.cpp
    compare_outputs.cpp
    compare_run.cpp
    comparison_planner.cpp
    comparison_planner_notes.cpp
    devices.cpp
    exit_codes.cpp
    file_names.cpp
    gates.cpp
    inspect.cpp
    loop.cpp
    notify.cpp
    path_arguments.cpp
    progress.cpp
    report.cpp
    rules.cpp
    saved.cpp
    settings_command.cpp
    stills.cpp
    watch.cpp
    weak_report.cpp
)
target_include_directories(vml_cli PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(vml_cli PUBLIC vml_application PRIVATE vml_compile_options)
vml_precompile_headers(vml_cli ${VML_STD_PCH_HEADERS} <nlohmann/json.hpp>)

add_executable(vml-cli main.cpp)
target_link_libraries(vml-cli PRIVATE vml_cli vml_compile_options)
add_custom_command(TARGET vml-cli POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_if_different "$<TARGET_FILE:vml-cli>"
            "$<TARGET_FILE_DIR:vml-cli>/vml${CMAKE_EXECUTABLE_SUFFIX}"
    VERBATIM)
if(MSVC)
    # Paths of 260 characters and more, where Windows allows them (LongPathsEnabled). A saved score's file, and the
    # temporary file it is written through, are up to 165 characters below the saved scores' folder: past the limit once
    # that folder's path is over 94. And the app's icon (app/icons).
    target_sources(vml-cli PRIVATE vml-cli.manifest ../app/icons/VideoMetricsLab.rc)
endif()
