# Writes OUTPUT, what compiles the engines' vector code beside the app's own
# files: CLANG_CL's version, MSVC's, whose version clang-cl takes over, and
# the folders of MSVC's and Windows' headers (INCLUDE). Run at every build
# (core/CMakeLists.txt's vml_engine_compiler); the file is rewritten only
# when its text changes, so only an updated compiler or Windows SDK compiles
# the engines again.
cmake_minimum_required(VERSION 3.25)
if("$ENV{INCLUDE}" STREQUAL "")
    # clang-cl would then look for MSVC by itself, and an update of it would
    # pass unseen.
    message(FATAL_ERROR "INCLUDE is not set: the engines are compiled in Visual Studio's environment")
endif()
find_program(CL cl REQUIRED NO_CACHE)  # on the PATH of the build, which is not always the one CMake found
execute_process(COMMAND "${CLANG_CL}" --version OUTPUT_VARIABLE clang_version COMMAND_ERROR_IS_FATAL ANY)
execute_process(COMMAND "${CL}" OUTPUT_QUIET ERROR_VARIABLE cl_version)  # (its banner, without arguments)
file(TIMESTAMP "${CLANG_CL}" clang_written)
file(TIMESTAMP "${CL}" cl_written)
file(CONFIGURE OUTPUT "${OUTPUT}" @ONLY CONTENT
    "${CLANG_CL} ${clang_written}\n${clang_version}\n${CL} ${cl_written}\n${cl_version}\n$ENV{INCLUDE}\n")
