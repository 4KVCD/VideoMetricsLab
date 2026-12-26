# Temporary, until the refactor ends: the answers of the code before it, held while it is done. One test file of
# vml_tests, and the route recorder (routes.cpp), a program in no ordinary build: build the target vml_routes.
target_sources(vml_tests PRIVATE frozen_answers_test.cpp)
target_include_directories(vml_tests PRIVATE ../unit)  # reference.h

if(WIN32)
    add_executable(vml_routes EXCLUDE_FROM_ALL routes.cpp routes_protocol.cpp)
    target_link_libraries(vml_routes PRIVATE vml_metric_abi)
    target_link_libraries(vml_routes PRIVATE vml_core vml_compile_options nlohmann_json)
    # Where routes.py finds it
    set_target_properties(vml_routes PROPERTIES RUNTIME_OUTPUT_DIRECTORY "$<TARGET_FILE_DIR:vml_tests>")
endif()
