# The application layer (vml_application): what the window (app/) and the
# command line (cli/) share above the engine (core/), so that both get the
# same behaviour from one build. Qt-free.
add_library(vml_application STATIC
    src/black_bars.cpp
    src/comparison_list.cpp
    src/comparison_list_file.cpp
    src/comparison_run.cpp
    src/deadlines.cpp
    src/media_probe.cpp
    src/metric_availability.cpp
    src/pair_alignment.cpp
    src/pair_job.cpp
    src/encoding_loop.cpp
    src/quality_gates.cpp
    src/run_saves.cpp
    src/sample_search.cpp
    src/saved_scores.cpp
    src/session.cpp
    src/settings_writer.cpp
    src/stills.cpp
    src/task_pool.cpp
    src/text_table.cpp
    src/video_reader.cpp
    src/write_queue.cpp
)
target_include_directories(vml_application PUBLIC include)
target_link_libraries(vml_application PUBLIC vml_core PRIVATE vml_compile_options)
vml_precompile_headers(vml_application ${VML_STD_PCH_HEADERS} <nlohmann/json.hpp>)
