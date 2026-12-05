cmake_minimum_required(VERSION 3.20)
project(g1_realtime_wbc_deploy LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Locate libonnxruntime shared library (via -DORT_LIB_DIR=... or system path)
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

find_package(Threads REQUIRED)
get_filename_component(ORT_RUNTIME_DIR "${ONNXRUNTIME_LIB}" DIRECTORY)

# 1. Core real-time benchmark & parity binary
add_executable(g1_realtime_bench
  src/g1_realtime_controller.cpp
  src/main_benchmark.cpp
)
target_include_directories(g1_realtime_bench PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_compile_options(g1_realtime_bench PRIVATE -O3 -march=native -Wall -Wextra -Wpedantic)
target_link_libraries(g1_realtime_bench PRIVATE ${ONNXRUNTIME_LIB} Threads::Threads)
add_custom_command(TARGET g1_realtime_bench POST_BUILD
  COMMAND ${CMAKE_COMMAND} -E create_symlink "${ONNXRUNTIME_LIB}" "$<TARGET_FILE_DIR:g1_realtime_bench>/libonnxruntime.so.1"
)
set_target_properties(g1_realtime_bench PROPERTIES
  BUILD_RPATH "$ORIGIN;${ORT_RUNTIME_DIR}"
  INSTALL_RPATH "$ORIGIN;${ORT_RUNTIME_DIR}"
)

# 2. Optional Zero-Python C++20 Closed-Loop MuJoCo Sim2Sim binary (`-DMUJOCO_DIR=...`)
set(MUJOCO_DIR "" CACHE PATH "Directory containing libmujoco.so* and include/mujoco/mujoco.h")
if(MUJOCO_DIR)
  file(GLOB _MJ_CANDIDATES "${MUJOCO_DIR}/libmujoco.so*")
  list(SORT _MJ_CANDIDATES)
  list(GET _MJ_CANDIDATES 0 MUJOCO_LIB)
  if(MUJOCO_LIB AND EXISTS "${MUJOCO_DIR}/include/mujoco/mujoco.h")
    message(STATUS "Building zero-Python C++20 closed-loop MuJoCo binary using: ${MUJOCO_LIB}")
    add_executable(g1_cpp_sim
      src/g1_realtime_controller.cpp
      src/mujoco_backend.cpp
      src/main_cpp_sim.cpp
    )
    target_include_directories(g1_cpp_sim PRIVATE
      ${CMAKE_CURRENT_SOURCE_DIR}/include
      ${MUJOCO_DIR}/include
    )
    target_compile_options(g1_cpp_sim PRIVATE -O3 -march=native -Wall -Wextra -Wpedantic)
    target_link_libraries(g1_cpp_sim PRIVATE ${ONNXRUNTIME_LIB} ${MUJOCO_LIB} Threads::Threads)
    set_target_properties(g1_cpp_sim PROPERTIES
      BUILD_RPATH "$ORIGIN;${ORT_RUNTIME_DIR};${MUJOCO_DIR}"
      INSTALL_RPATH "$ORIGIN;${ORT_RUNTIME_DIR};${MUJOCO_DIR}"
    )
  endif()
endif()

# 3. CTest unit tests (LockFreeLatestSlot, UnitreeSdk2Adapter CRC32, LatencyStats)
enable_testing()
add_executable(g1_unit_tests
  src/g1_realtime_controller.cpp
  tests/test_realtime_controller.cpp
)
target_include_directories(g1_unit_tests PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_compile_options(g1_unit_tests PRIVATE -O2 -Wall -Wextra -Wpedantic)
target_link_libraries(g1_unit_tests PRIVATE ${ONNXRUNTIME_LIB} Threads::Threads)
set_target_properties(g1_unit_tests PROPERTIES
  BUILD_RPATH "$ORIGIN;${ORT_RUNTIME_DIR}"
  INSTALL_RPATH "$ORIGIN;${ORT_RUNTIME_DIR}"
)
add_test(NAME G1RealtimeUnitTests COMMAND g1_unit_tests)
