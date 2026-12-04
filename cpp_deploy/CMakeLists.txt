cmake_minimum_required(VERSION 3.20)
project(g1_realtime_wbc_deploy LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Locate libonnxruntime shared library (via -DORT_LIB_DIR=... or environment)
set(ORT_LIB_DIR "" CACHE PATH "Directory containing libonnxruntime.so*")
if(ORT_LIB_DIR)
  file(GLOB _ORT_CANDIDATES "${ORT_LIB_DIR}/libonnxruntime.so*")
  list(SORT _ORT_CANDIDATES)
  list(GET _ORT_CANDIDATES 0 ONNXRUNTIME_LIB)
else()
  find_library(ONNXRUNTIME_LIB NAMES onnxruntime REQUIRED)
endif()
if(NOT ONNXRUNTIME_LIB)
  message(FATAL_ERROR "Could not locate libonnxruntime.so* in ORT_LIB_DIR=${ORT_LIB_DIR}")
endif()
message(STATUS "Using ONNXRuntime library: ${ONNXRUNTIME_LIB}")

add_executable(g1_realtime_bench
  src/g1_realtime_controller.cpp
  src/main_benchmark.cpp
)

target_include_directories(g1_realtime_bench PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/include
)

target_compile_options(g1_realtime_bench PRIVATE
  -O3 -march=native -Wall -Wextra -Wpedantic
)

find_package(Threads REQUIRED)
target_link_libraries(g1_realtime_bench PRIVATE
  ${ONNXRUNTIME_LIB}
  Threads::Threads
)

get_filename_component(ORT_RUNTIME_DIR "${ONNXRUNTIME_LIB}" DIRECTORY)
# Ensure SONAME symlink `libonnxruntime.so.1` exists next to the binary when linking Python-wheel ORT
add_custom_command(TARGET g1_realtime_bench POST_BUILD
  COMMAND ${CMAKE_COMMAND} -E create_symlink "${ONNXRUNTIME_LIB}" "$<TARGET_FILE_DIR:g1_realtime_bench>/libonnxruntime.so.1"
)
set_target_properties(g1_realtime_bench PROPERTIES
  BUILD_RPATH "$ORIGIN;${ORT_RUNTIME_DIR}"
  INSTALL_RPATH "$ORIGIN;${ORT_RUNTIME_DIR}"
)
