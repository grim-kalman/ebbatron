cmake_minimum_required(VERSION 3.16)
project(ebbatron CXX)

if(MSVC)
    message(FATAL_ERROR "ebbatron's build flags are for GCC/Clang; build with GCC or Clang.")
endif()

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type: Debug or Release" FORCE)
endif()

add_executable(ebbatron
    main.cpp
    board.cpp
    move_generator.cpp
    utilities.cpp
)

target_compile_options(ebbatron PRIVATE -march=native -Wall -Wextra)

if(MINGW)
    target_link_libraries(ebbatron PRIVATE stdc++exp)
    target_compile_options(ebbatron PRIVATE -Wa,-muse-unaligned-vector-move)
    target_link_options(ebbatron PRIVATE -Wa,-muse-unaligned-vector-move)
endif()

include(CheckIPOSupported)
check_ipo_supported(RESULT ipo_supported)
if(ipo_supported)
    set_property(TARGET ebbatron PROPERTY INTERPROCEDURAL_OPTIMIZATION_RELEASE ON)
endif()

if(NOT APPLE)
    target_link_options(ebbatron PRIVATE $<$<CONFIG:Release>:-static>)
endif()

if(WIN32 AND CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
    set(DEBUG_CHECKS -fsanitize=undefined -fsanitize-trap=undefined)
else()
    set(DEBUG_CHECKS -fsanitize=address,undefined -fno-omit-frame-pointer)
endif()
target_compile_options(ebbatron PRIVATE $<$<CONFIG:Debug>:${DEBUG_CHECKS}>)
target_link_options(ebbatron PRIVATE $<$<CONFIG:Debug>:${DEBUG_CHECKS}>)
