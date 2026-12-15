cmake_minimum_required(VERSION 3.20)
project(g1_capture LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(root "${CMAKE_CURRENT_SOURCE_DIR}/../../cpp_deploy")
set(pivot "${CMAKE_CURRENT_SOURCE_DIR}/../pivot_rt")
add_subdirectory("${root}" base EXCLUDE_FROM_ALL)
file(GLOB mj "${MUJOCO_DIR}/libmujoco.so*")
list(GET mj 0 mjlib)

# Use the historical driver and SPSC loop unchanged except for the explicitly
# named injection points. No generated source goes into the checkout.
function(overlay src dst)
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${src}")
  file(READ "${src}" code)
  set(i 2)
  while(i LESS ARGC)
    math(EXPR j "${i}+1")
    string(FIND "${code}" "${ARGV${i}}" found)
    if(found LESS 0)
      message(FATAL_ERROR "Missing ${dst} hook: ${ARGV${i}}")
    endif()
    string(REPLACE "${ARGV${i}}" "${ARGV${j}}" code "${code}")
    math(EXPR i "${i}+2")
  endwhile()
  file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/${dst}" "${code}")
endfunction()

overlay("${root}/include/mujoco_backend.hpp" mujoco_backend.hpp
  "#include \"drive_stress.hpp\"" "#include \"dynamic.hpp\""
  "DriveStress<kNumJoints> drive_;" "cadence::Dynamic drive_;")
overlay("${pivot}/pivot.hpp" control.hpp
  "#include \"reflex.hpp\"" "#include \"response.hpp\"\n#include \"signals.hpp\""
  "Reflex reflex_;" "cadence::Response reflex_;"
  "Effect e;" "cadence::Effect e; auto target=out.q_des;"
  "e = reflex_.step" "target=out.q_des; e = reflex_.step"
  "std::string path_;" "std::string path_; std::ofstream capture_;"
  "log_.close();" "log_.close(); capture_.close();"
  "log_ << tick_ <<" "if (!capture_.is_open()) {capture_.exceptions(std::ios::badbit|std::ios::failbit); capture_.open(path_+\".f32\", std::ios::binary);} const auto record=foresight::signals(s,target,sampler_.packet,now,source_, !fault_ && out.policy_seq && !using_backup_ && !d.timeout,e.score); capture_.write(reinterpret_cast<const char*>(record.data()),sizeof(record));\n        log_ << tick_ <<"
  "phase,strength,lateral,prediction" "phase,strength,lateral,prediction,prob_l,prob_r,raw,filtered,pending,handoff,suppressed"
  "<< e.prediction <<" "<< e.prediction << ',' << e.calibrated[0] << ',' << e.calibrated[1] << ',' << e.raw << ',' << e.filtered << ',' << e.pending << ',' << e.handoff << ',' << e.suppressed <<")
overlay("${root}/src/main_cpp_sim.cpp" main.cpp
  "#include \"loop.hpp\"" "#include \"control.hpp\""
  "rebound::Controller ctrl" "pivot::Controller ctrl"
  "const auto deadline = start +" "ctrl.begin_tick(k);\n    const auto deadline = start +"
  "plant.step_physics();" "ctrl.after_write();\n    plant.step_physics();")
add_executable(g1_cadence_sim "${CMAKE_CURRENT_BINARY_DIR}/main.cpp" "${root}/src/mujoco_backend.cpp")
target_compile_definitions(g1_cadence_sim PRIVATE G1_REBOUND)
target_compile_options(g1_cadence_sim PRIVATE -Wall -Wextra -Wpedantic -ffp-contract=off)
target_include_directories(g1_cadence_sim BEFORE PRIVATE
  "${CMAKE_CURRENT_BINARY_DIR}" "${CMAKE_CURRENT_SOURCE_DIR}" "${CMAKE_CURRENT_SOURCE_DIR}/../cadence_rt" "${pivot}" "${MUJOCO_DIR}/include")
target_link_libraries(g1_cadence_sim PRIVATE g1_controller "${mjlib}")
set_target_properties(g1_cadence_sim PROPERTIES BUILD_RPATH "$ORIGIN/base;${ORT_LIB_DIR};${MUJOCO_DIR}")
