# Keeps the libraries in resources/native that MinGW-w64's g++ builds (the GPU
# and software decoders, Video Compare's presenter) those of native/'s source.
# Every build of the app on Windows runs it (CMakeLists.txt), and
# scripts/build_release.ps1 with -DFORCE=ON, which builds them whatever is
# there:
#
#     cmake [-DFORCE=ON] [-DGXX=<g++>] -P native_libraries.cmake
#
# Compared by content, not by time: native_libraries.source, beside the
# libraries, lists the SHA-256 of each file they were built from and of each
# library. So build folders share them, and a library copied in from another
# checkout is found too.
cmake_minimum_required(VERSION 3.25)

cmake_path(GET CMAKE_CURRENT_LIST_DIR PARENT_PATH repository)
set(output "${repository}/resources/native")
set(record "${output}/native_libraries.source")
set(builders scripts/build_gpu_frames.ps1 scripts/build_d3d11_tonemap.ps1)
set(libraries amf_frames d3d11_tonemap mf_frames nvdec_frames software_frames vpl_frames)
list(TRANSFORM libraries REPLACE "(.+)" "resources/native/\\1.dll")

# "<SHA-256> <file>" for each file, a line each.
function(describe result)
    set(lines "")
    foreach(file IN LISTS ARGN)
        set(hash "missing")
        if(EXISTS "${repository}/${file}")
            file(SHA256 "${repository}/${file}" hash)
        endif()
        string(APPEND lines "${hash} ${file}\n")
    endforeach()
    set(${result} "${lines}" PARENT_SCOPE)
endfunction()

file(MAKE_DIRECTORY "${output}")
# One build at a time: Debug's and Release's can run side by side.
file(LOCK "${output}/native_libraries.lock" GUARD PROCESS TIMEOUT 300)

file(GLOB_RECURSE sources RELATIVE "${repository}" "${repository}/native/*.cpp" "${repository}/native/*.h")
list(REMOVE_ITEM sources native/vvdecvk_frames.cpp)  # the GPU VVC decoder's, below
describe(built_from ${sources} ${builders} scripts/tools.ps1)
describe(built ${libraries})
set(recorded "")
if(EXISTS "${record}" AND NOT FORCE)
    file(READ "${record}" recorded)
endif()
if(NOT recorded STREQUAL "${built_from}${built}")
    message(STATUS "The native libraries (resources/native) are not native/'s: building them")
    # Windows PowerShell does not find its own modules with PowerShell 7's PSModulePath, which a build started there has.
    set(environment --unset=PSModulePath)
    if(GXX)
        cmake_path(GET GXX PARENT_PATH compiler_folder)
        list(APPEND environment --modify "PATH=path_list_prepend:${compiler_folder}")
    endif()
    foreach(builder IN LISTS builders)
        execute_process(COMMAND "${CMAKE_COMMAND}" -E env ${environment} --
                                powershell.exe -NoProfile -ExecutionPolicy Bypass -File "${repository}/${builder}"
                        RESULT_VARIABLE failed)
        if(failed)
            message(FATAL_ERROR "${builder} failed (${failed}): see above. The app itself builds without it with "
                                "-DVML_BUILD_NATIVE_LIBRARIES=OFF, and runs with the libraries there are.")
        endif()
    endforeach()
    describe(built ${libraries})
    file(WRITE "${record}" "${built_from}${built}")
endif()

# The GPU VVC decoder is built by hand (scripts/build_vvdecvk_frames.ps1: it
# needs a checkout of vvdec-vulkan, and Slang), and left out where it is not:
# one built from something else is only told of.
set(decoder_record "${output}/vvdecvk_frames.dll.source")
if(EXISTS "${decoder_record}")
    file(READ "${repository}/scripts/pins.json" pins)
    string(JSON pinned GET "${pins}" vvdec_vulkan_commit)
    file(SHA256 "${repository}/native/vvdecvk_frames.cpp" module)
    string(TOUPPER "${module}" module)
    file(STRINGS "${decoder_record}" decoder_built_from LIMIT_COUNT 1)
    if(NOT decoder_built_from STREQUAL "${pinned} ${module}")
        message(WARNING "resources/native/vvdecvk_frames.dll, the GPU VVC decoder, is not this checkout's: it was built from "
                        "vvdec-vulkan and native/vvdecvk_frames.cpp at\n  ${decoder_built_from}\nnot\n  ${pinned} ${module}\n"
                        "Build it again (scripts/build_vvdecvk_frames.ps1), or delete it and its .source.")
    endif()
endif()
