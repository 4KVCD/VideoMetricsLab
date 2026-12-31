# vml_platform: what differs between the systems (processes, pipes, loading
# libraries, the PATH, the GPUs), behind headers that are the same on all of
# them.
add_library(vml_platform src/blocking_calls.cpp src/http.cpp src/pipe.cpp src/process.cpp src/system.cpp)
if(WIN32)
    target_sources(vml_platform PRIVATE
        src/console_windows.cpp src/display_windows.cpp src/driver_threads_windows.cpp src/gpus_windows.cpp
        src/http_windows.cpp src/library_windows.cpp src/machine_windows.cpp src/paths_windows.cpp
        src/pipe_windows.cpp src/process_windows.cpp src/secrets_windows.cpp src/this_process_windows.cpp)
    # The GPUs' vendor IDs; the codecs D3D11VA decodes on the GPU; the GPUs'
    # memory in use; the wide command line; the displays' HDR state; DPAPI,
    # for secrets; WinHTTP, for the command line's notifications; where a
    # thread began (ntdll).
    target_link_libraries(vml_platform PRIVATE dxgi d3d11 dxguid gdi32 shell32 user32 crypt32 winhttp ntdll)
else()
    target_sources(vml_platform PRIVATE
        src/console_posix.cpp src/library_posix.cpp src/pipe_posix.cpp src/process_posix.cpp
        src/system_posix.cpp src/http_posix.cpp)
    target_link_libraries(vml_platform PRIVATE ${CMAKE_DL_LIBS})  # dlopen, where it is not in libc
    if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
        find_package(PkgConfig QUIET)
        if(PkgConfig_FOUND)
            pkg_check_modules(LOGIND QUIET IMPORTED_TARGET libsystemd)
            if(LOGIND_FOUND)
                target_sources(vml_platform PRIVATE src/awake_linux.cpp)
                target_compile_definitions(vml_platform PRIVATE VML_HAVE_LOGIND)
                target_link_libraries(vml_platform PRIVATE PkgConfig::LOGIND)
            endif()
        endif()
    endif()
    if(APPLE)
        # keep_system_awake: a power assertion (IOKit); http_send: the system's
        # proxy settings (CFNetwork).
        target_link_libraries(vml_platform PRIVATE "-framework IOKit" "-framework CoreFoundation"
                              "-framework CFNetwork")
    endif()
endif()
target_include_directories(vml_platform PUBLIC include)
target_link_libraries(vml_platform PRIVATE vml_compile_options)
find_package(Threads REQUIRED)
target_link_libraries(vml_platform PUBLIC Threads::Threads)
