# The window's and the command line's includes of the engine's headers, held
# to the list below (run by ctest: cmake -DSOURCE_DIR=<cpp> -P this file).
#
# A rule both programs follow belongs in core or application, where both
# call it (docs/ARCHITECTURE.md); a front end that includes one of these
# headers is a place where a rule of its own could grow. The list is exact
# both ways: a new include fails, and so does one that is gone, so that the
# list shrinks as uses move into the shared layers.

# The project's policies (cmake -P sets none: CMake 3's if(IN_LIST) needs CMP0057).
cmake_minimum_required(VERSION 3.25)

get_filename_component(SOURCE_DIR "${SOURCE_DIR}" ABSOLUTE)  # the paths below are relative to it
set(engine_headers ffprobe crop_detect metric_cache saved_index job_runner film_grain_detect)

# "<header> <file>", the file relative to SOURCE_DIR.
set(allowed
    "crop_detect app/black_bars_ahead.cpp"
    "crop_detect app/frame_compare_panel.cpp"
    "crop_detect app/main_window_options.cpp"
    "crop_detect app/result_tabs.cpp"
    "crop_detect app/row_cells.cpp"
    "crop_detect app/settings_panel.cpp"
    "crop_detect cli/arguments.cpp"
    "crop_detect cli/comparison_planner.cpp"
    "ffprobe app/bitrate_panel.cpp"
    "ffprobe app/dialogs.cpp"
    "ffprobe cli/align.cpp"
    "ffprobe cli/arguments.cpp"
    "ffprobe cli/bitrate.cpp"
    "ffprobe cli/compare.cpp"
    "ffprobe cli/compare_outputs.cpp"
    "ffprobe cli/compare_reads.h"
    "ffprobe cli/comparison_planner.cpp"
    "ffprobe cli/inspect.cpp"
    "film_grain_detect app/formatting.cpp"
    "job_runner app/main_window.h"
    "job_runner app/window_run.h"
    "job_runner cli/compare.cpp"
    "job_runner cli/compare_parts.h"
    "metric_cache app/exports.cpp"
    "metric_cache app/main_window.cpp"
    "metric_cache app/main_window_options.cpp"
    "metric_cache app/main_window_rows.cpp"
    "metric_cache app/main_window_run.cpp"
    "metric_cache app/main_window_saved_scores.cpp"
    "metric_cache app/row_metrics.cpp"
    "metric_cache app/saved_results_panel.cpp"
    "metric_cache app/saved_results_panel.h"
    "metric_cache app/settings_panel.cpp"
    "metric_cache app/stream_records.cpp"
    "metric_cache app/window_reads.cpp"
    "metric_cache cli/bitrate.cpp"
    "metric_cache cli/common.cpp"
    "metric_cache cli/compare.cpp"
    "metric_cache cli/compare_outputs.cpp"
    "metric_cache cli/comparison_planner.cpp"
    "metric_cache cli/saved.cpp"
    "saved_index app/settings_panel.cpp"
    "saved_index cli/saved.cpp")

file(GLOB sources RELATIVE "${SOURCE_DIR}" "${SOURCE_DIR}/app/*.h" "${SOURCE_DIR}/app/*.cpp" "${SOURCE_DIR}/cli/*.h"
     "${SOURCE_DIR}/cli/*.cpp")
set(found)
foreach(source IN LISTS sources)
    file(STRINGS "${SOURCE_DIR}/${source}" lines REGEX "^#include \"vml/[a-z_]+\\.h\"")
    foreach(line IN LISTS lines)
        string(REGEX REPLACE "^#include \"vml/([a-z_]+)\\.h\".*" "\\1" header "${line}")
        if(header IN_LIST engine_headers)
            list(APPEND found "${header} ${source}")
        endif()
    endforeach()
endforeach()

set(failed FALSE)
foreach(pair IN LISTS found)
    if(NOT pair IN_LIST allowed)
        string(REPLACE " " ";" parts "${pair}")
        list(GET parts 0 header)
        list(GET parts 1 source)
        message(SEND_ERROR "${source} includes vml/${header}.h, an engine header: put the rule it needs in core or "
                           "application (docs/ARCHITECTURE.md), or add \"${pair}\" to tests/check_engine_includes.cmake "
                           "on purpose.")
        set(failed TRUE)
    endif()
endforeach()
foreach(pair IN LISTS allowed)
    if(NOT pair IN_LIST found)
        message(SEND_ERROR "\"${pair}\" is no longer included: remove it from tests/check_engine_includes.cmake.")
        set(failed TRUE)
    endif()
endforeach()
if(NOT failed)
    list(LENGTH found count)
    message(STATUS "The front ends' ${count} includes of engine headers are the listed ones.")
endif()
