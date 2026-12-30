# Standalone build of the point harness against any MACE source tree, so the
# same harness runs on the frozen baseline and on the working tree.
#
#   cmake -S benchmarks/performance -B build/perf/<tree>-harness \
#     -DMACE_SRC=<tree root> -DDEPS_DIR=<dir with doubledouble, planck_integral>
#
# The kernel sources are compiled into the executable with -flto, mirroring the
# -flto=auto that pybind11_add_module adds to the Python modules.  If the tree
# provides cmake/compton_flags.cmake, its compton_apply_flags() is applied too,
# so per-file flag choices match the Python modules.
cmake_minimum_required(VERSION 3.25)
project(compton_perf_harness LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

set(MACE_SRC "" CACHE PATH "MACE source tree to benchmark")
set(DEPS_DIR "" CACHE PATH "Directory holding doubledouble/ and planck_integral/")
set(DOUBLEDOUBLE_DIR "" CACHE PATH "doubledouble checkout")
option(HARNESS_LTO "Link-time optimization, as for the Python modules" ON)
option(COMPTON_NATIVE "Compile for the CPU of this machine, as for the Python modules" OFF)
if(COMPTON_NATIVE)
    add_compile_options(-march=native)
endif()

find_package(Boost REQUIRED)
find_package(OpenMP REQUIRED)

file(GLOB KERNEL_SOURCES
    ${MACE_SRC}/src/compton_differential_cross_section/compton_kernel_*/*.cpp)
file(GLOB MULTIGROUP_SOURCES
    ${MACE_SRC}/src/compton_multigroup/*.cpp
    ${MACE_SRC}/src/compton_multigroup/compton_multigroup_*/*.cpp)

add_executable(compton_points
    ${CMAKE_CURRENT_SOURCE_DIR}/benchmark_points.cpp
    ${KERNEL_SOURCES}
    ${MULTIGROUP_SOURCES})
target_include_directories(compton_points PRIVATE
    ${MACE_SRC}/src
    ${CMAKE_CURRENT_SOURCE_DIR}/..
    ${Boost_INCLUDE_DIRS}
    ${DOUBLEDOUBLE_DIR}/include
    ${DEPS_DIR}/planck_integral)
target_compile_options(compton_points PRIVATE -O3 -Wall -Wextra -Wpedantic)
target_link_libraries(compton_points PRIVATE OpenMP::OpenMP_CXX)
if(HARNESS_LTO)
    target_compile_options(compton_points PRIVATE -flto=auto -fno-fat-lto-objects)
    target_link_options(compton_points PRIVATE -flto=auto)
endif()

if(EXISTS ${MACE_SRC}/cmake/compton_flags.cmake)
    include(${MACE_SRC}/cmake/compton_flags.cmake)
    compton_apply_flags(compton_points ${MACE_SRC})
endif()
