# VideoMetricsLab in C++: the engine (vml_core), the command line (vml-cli),
# the window (VideoMetricsLab, being ported) and their tests. README.md
# describes the layout, how to build, and the rules the code follows.
cmake_minimum_required(VERSION 3.25)
# C only for miniz (third_party/miniz): the app itself is C++.
project(VideoMetricsLab VERSION 3.2 LANGUAGES C CXX)
# Objective-C++ on macOS for the window's AppKit parts (cpp/app's .mm files),
# enabled here, where every target that links them is below.
if(APPLE)
    enable_language(OBJCXX)
endif()

# On Windows the app is built with MSVC, as the package and GitHub's CI build
# it, with Qt's MSVC build. Configured with another generator than Visual
# Studio's, from a shell without MSVC's environment, CMake takes the first
# compiler on the PATH, such as MinGW's g++. Its programs load its run-time
# DLLs (libstdc++-6.dll) from the PATH, where another GCC's copy can come
# first (Git for Windows' does, in Git Bash); a vml-cli built so failed
# silently when it was run to score videos.
if(WIN32 AND NOT MSVC)
    message(FATAL_ERROR
        "On Windows VideoMetricsLab is built with MSVC, but CMake found ${CMAKE_CXX_COMPILER_ID} "
        "${CMAKE_CXX_COMPILER_VERSION} (${CMAKE_CXX_COMPILER}). Configure with the Visual Studio "
        "generator, from the cpp folder: cmake --preset windows. With another generator, such as Ninja, "
        "configure from a vcvars64 prompt (x64 Native Tools Command Prompt for VS 2022). Delete this "
        "build folder first (${CMAKE_BINARY_DIR}): CMake keeps the compiler it found.")
endif()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(VML_BUILD_TESTS "Build the tests" ON)
# Off in the windows-clang preset, a compile check (scripts/check_clang.ps1)
# whose programs are not run (windeployqt also fails on them there: "Unable
# to find dependent libraries", its cause not yet looked into).
option(VML_DEPLOY_QT "On Windows, put Qt beside the window and its tests after building them (windeployqt)" ON)
# Off on GitHub (.github/workflows/ci.yml), where the tests that need the
# libraries skip themselves.
option(VML_BUILD_NATIVE_LIBRARIES "On Windows, build the libraries of native/ with the app when they are not its source's" ON)
option(VML_USE_PCH "Use precompiled headers for faster builds" ON)

set(VML_STD_PCH_HEADERS
    <algorithm> <array> <chrono> <cstddef> <cstdint> <filesystem> <functional>
    <map> <memory> <optional> <set> <span> <string> <string_view> <utility> <vector>)

set(VML_QT_PCH_HEADERS
    <QAbstractItemModel> <QAction> <QApplication> <QBoxLayout> <QCheckBox> <QColor>
    <QComboBox> <QDialog> <QEvent> <QFileDialog> <QFont> <QFormLayout> <QFrame>
    <QGridLayout> <QHeaderView> <QIcon> <QLabel> <QLineEdit> <QList> <QMap> <QMenu>
    <QModelIndex> <QPainter> <QPixmap> <QPoint> <QPushButton> <QRect> <QScrollArea>
    <QSet> <QSize> <QSpinBox> <QString> <QStringList> <QTableView> <QTableWidget>
    <QTimer> <QToolButton> <QVariant> <QWidget>)

function(vml_precompile_headers target)
    if(NOT VML_USE_PCH)
        return()
    endif()
    set(cxx_headers)
    foreach(header IN LISTS ARGN)
        # Keep the header terminator inside the C++ condition on mixed Objective-C++ targets.
        string(REPLACE ">" "$<ANGLE-R>" header "${header}")
        list(APPEND cxx_headers "$<$<COMPILE_LANGUAGE:CXX>:${header}>")
    endforeach()
    target_precompile_headers(${target} PRIVATE ${cxx_headers})
endfunction()

# Visual Studio's generator compiles one file at a time within a project
# (MSBuild's /m only builds projects side by side). MSBuild's MultiToolTask
# compiles the files at the same time, with one limit for all projects
# together (a compiler per core), as Ninja does; /MP instead would start a
# compiler per core in every project being built at once. Read when each
# target is created, so it is set before any.
if(CMAKE_GENERATOR MATCHES "Visual Studio")
    set(CMAKE_VS_GLOBALS "UseMultiToolTask=true" "EnforceProcessCountAcrossBuilds=true")
endif()

# The options every target of ours is compiled with.
add_library(vml_compile_options INTERFACE)
if(MSVC)
    # /utf-8: the sources are UTF-8 (the "∞" and "—" the app shows).
    target_compile_options(vml_compile_options INTERFACE /W4 /WX /permissive- /utf-8)
    if(CMAKE_CXX_COMPILER_ID STREQUAL "Clang")
        # clang-cl (the windows-clang preset, scripts/check_clang.ps1): its
        # /W4 is clang's -Wall -Wextra, and with -Wpedantic these are the
        # Mac's warnings (below), so that a warning MSVC does not give (a
        # brace list leaving out a field: -Wmissing-field-initializers)
        # fails on Windows too. Microsoft's extensions (__uuidof) stay
        # allowed: only Windows' own code uses them. No fused multiply-adds,
        # as below and as the engines' clang-cl commands (core/CMakeLists.txt).
        target_compile_options(vml_compile_options INTERFACE
            /clang:-Wpedantic /clang:-Wno-language-extension-token /clang:-ffp-contract=off)
    endif()
else()
    target_compile_options(vml_compile_options INTERFACE -Wall -Wextra -Wpedantic -Werror
        # A multiply and an add fused into one instruction round once instead of twice. Some compilers fuse them on
        # their own (Clang on Apple's chips), which would change the last digits of the statistics. MSVC does not, and
        # on Windows the tests hold them to the last digit.
        -ffp-contract=off)
endif()

# nlohmann/json, vendored (third_party/README.md). SYSTEM: its warnings are
# not ours to fix.
add_library(nlohmann_json INTERFACE)
target_include_directories(nlohmann_json SYSTEM INTERFACE third_party/nlohmann/include)

# miniz, vendored (third_party/README.md): the zip files and the deflate of
# the saved scores (.npz files, npz.h). Compiled without our warnings, which
# are not ours to fix, and without its file functions: the app reads and
# writes the files itself, so that every path works on Windows.
add_library(vml_miniz STATIC third_party/miniz/miniz.c)
target_include_directories(vml_miniz SYSTEM PUBLIC third_party/miniz)
target_compile_definitions(vml_miniz PUBLIC MINIZ_NO_STDIO MINIZ_NO_ZLIB_COMPATIBLE_NAMES)
set_target_properties(vml_miniz PROPERTIES POSITION_INDEPENDENT_CODE ON)

# Highway, vendored (third_party/README.md): the vector code of the app's own
# SSIMULACRA2 and Butteraugli (core's ssimulacra2_kernels.cpp and
# butteraugli_kernels.cpp), compiled for several instruction sets and
# chosen for the CPU when the app runs. Only its run-time target choice is
# compiled here; the rest is headers. Without our warnings, which are not
# ours to fix.
add_library(vml_hwy STATIC
    third_party/highway/hwy/abort.cc
    third_party/highway/hwy/per_target.cc
    third_party/highway/hwy/print.cc
    third_party/highway/hwy/targets.cc)
target_include_directories(vml_hwy SYSTEM PUBLIC third_party/highway)
set_target_properties(vml_hwy PROPERTIES POSITION_INDEPENDENT_CODE ON)

# SQLite, vendored (third_party/README.md): the saved results' index
# (core's saved_index.cpp), shared by the window and vml-cli with nothing
# else to ship. Its own recommended options: no extensions loaded, no
# deprecated or shared-cache code, double-quoted text never taken for a
# name. Without our warnings, which are not ours to fix.
add_library(vml_sqlite STATIC third_party/sqlite/sqlite3.c)
target_include_directories(vml_sqlite SYSTEM PUBLIC third_party/sqlite)
target_compile_definitions(vml_sqlite PRIVATE
    SQLITE_DQS=0
    SQLITE_THREADSAFE=1
    SQLITE_DEFAULT_MEMSTATUS=0
    SQLITE_DEFAULT_WAL_SYNCHRONOUS=1
    SQLITE_LIKE_DOESNT_MATCH_BLOBS
    SQLITE_MAX_EXPR_DEPTH=0
    SQLITE_OMIT_DEPRECATED
    SQLITE_OMIT_LOAD_EXTENSION
    SQLITE_OMIT_SHARED_CACHE
    SQLITE_USE_ALLOCA)
set_target_properties(vml_sqlite PROPERTIES POSITION_INDEPENDENT_CODE ON)

add_subdirectory(platform)
add_subdirectory(core)
add_subdirectory(application)
add_subdirectory(cli)
add_subdirectory(app)

if(VML_BUILD_TESTS)
    enable_testing()
    # GoogleTest, vendored (third_party/README.md), built with the same C
    # run-time library as our code (MSVC's /MD).
    set(GOOGLETEST_VERSION 1.18.0)
    set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
    add_subdirectory(third_party/googletest EXCLUDE_FROM_ALL SYSTEM)
    add_subdirectory(tests)
endif()

# The libraries the programs load from resources/native, kept those of
# native/'s source (native_libraries.cmake). Not by clang-cl's build, a
# compile check whose programs are not run.
if(WIN32 AND VML_BUILD_NATIVE_LIBRARIES AND NOT CMAKE_CXX_COMPILER_ID STREQUAL "Clang")
    find_program(VML_MINGW_GXX g++ DOC "MinGW-w64's g++, which builds the libraries of native/")
    if(VML_MINGW_GXX)
        add_custom_target(vml_native_libraries ALL
            COMMAND ${CMAKE_COMMAND} "-DGXX=${VML_MINGW_GXX}" -P "${PROJECT_SOURCE_DIR}/native_libraries.cmake"
            COMMENT "Checking the native libraries"
            VERBATIM)
        foreach(program vml-cli VideoMetricsLab vml_tests vml_app_tests)
            if(TARGET ${program})
                add_dependencies(${program} vml_native_libraries)
            endif()
        endforeach()
    else()
        message(WARNING "No g++ (MinGW-w64) on the PATH: the libraries in resources/native are not built, and the app "
                        "runs with those that are there (docs/BUILD.md).")
    endif()
endif()
