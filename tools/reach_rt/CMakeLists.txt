cmake_minimum_required(VERSION 3.20)
project(g1_reach LANGUAGES CXX)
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

# Build an isolated, one-variable ablation from the frozen Span planner.
overlay("${CMAKE_CURRENT_SOURCE_DIR}/../span_rt/planner.hpp" heave.hpp
  "namespace span {" "namespace heave {"
  "float bus,Info& info)" "float bus,Info& info,const tide::Vertical& z)"
  "bool lock,Info& info)" "bool lock,Info& info,const tide::Vertical& z)"
  "plan(x,hit,eta,bus,info)" "plan(x,hit,eta,bus,info,z)"
  "clearance=cut.z-terrain_.deck" "clearance=cut.z-terrain_.deck+z.predict(t)")
# Reuse the exact historical feature extraction. Expose the normalized vector only
# inside this build, keeping both frozen prediction headers unchanged.
overlay("${CMAKE_CURRENT_SOURCE_DIR}/../tide_rt/vertical.hpp" history.hpp
  "class Vertical {" "class History {"
  "Vertical{}" "History{}"
  "public:" "public:\n    std::array<double,124> input{};"
  "const auto first=layer(f,w0,b0);" "input=f;const auto first=layer(f,w0,b0);")
overlay("${root}/include/mujoco_backend.hpp" mujoco_backend.hpp
  "#include \"drive_stress.hpp\"" "#include \"dynamic.hpp\""
  "DriveStress<kNumJoints> drive_;" "cadence::Dynamic drive_;")
overlay("${pivot}/pivot.hpp" control.hpp
  "#include \"reflex.hpp\"" "#include \"control_reach.hpp\""
  "Reflex reflex_;" "reach::Control reflex_;"
  "Effect e;" "reach::Effect e;"
  "sampler_.packet,tick_,!using_backup_" "sampler_.packet,tick_,source_,!using_backup_"
  "phase,strength,lateral,prediction" "phase,strength,lateral,prediction,risk_l,risk_r,pulse,enabled,near,actuator_ms,policy_age_ms,lift,lead,residual,limit_count,fixed_l,fixed_r,fixed,fixed_eta,long_l,long_r,adaptive,eta,window,trigger,leg,stage,skip,goal,ik,rise,elapsed,request,rate,accel,ff,trimmed,edge_x,edge_age,section,shortfall,expected,station,deck,locked,epoch,dz_mm,old_dz_mm,bound_mm,second,segments,long_hit,long_eta,early_l,early_r,chosen_eta,model_mm,seed_mm,fore_mm,place_mm,candidate,stance,waist,support_z,path_delta"
  "<< e.prediction <<" "<< e.prediction << ',' << e.risk[0] << ',' << e.risk[1] << ',' << e.pulse << ',' << e.enabled << ',' << e.near << ',' << e.actuator << ',' << e.age << ',' << e.lift << ',' << e.lead << ',' << e.residual << ',' << e.limited << ',' << e.steady.scores[0] << ',' << e.steady.scores[1] << ',' << e.steady.hit << ',' << e.steady.eta_ms << ',' << e.adaptive.scores[0] << ',' << e.adaptive.scores[1] << ',' << e.adaptive.hit << ',' << e.adaptive.eta_ms << ',' << e.adaptive.window_ms << ',' << e.applied_hit << ',' << e.plan.side << ',' << e.plan.stage << ',' << e.plan.rejected << ',' << e.plan.requested_mm << ',' << e.plan.achievable_mm << ',' << e.plan.rise_ms << ',' << e.plan.millis << ',' << e.request << ',' << e.rate << ',' << e.accel << ',' << e.ff << ',' << e.trimmed << ',' << e.lip.edge_x << ',' << e.lip.edge_age << ',' << e.lip.section << ',' << e.lip.shortfall << ',' << e.lip.expected << ',' << e.lip.station << ',' << e.lip.deck << ',' << e.lip.locked << ',' << e.lip.epoch << ',' << e.dz << ',' << e.old_dz << ',' << e.bound << ',' << e.second << ',' << e.segments << ',' << e.early.hit << ',' << e.early.eta_ms << ',' << e.early.scores[0] << ',' << e.early.scores[1] << ',' << e.chosen << ',' << e.model << ',' << e.seed << ',' << e.fore << ',' << e.target << ',' << e.choice << ',' << e.stance << ',' << e.waist << ',' << e.support << ',' << e.change <<")
overlay("${root}/src/main_cpp_sim.cpp" main.cpp
  "#include \"loop.hpp\"" "#include \"control.hpp\""
  "rebound::Controller ctrl" "pivot::Controller ctrl"
  "const auto deadline = start +" "ctrl.begin_tick(k);\n    const auto deadline = start +"
  "plant.step_physics();" "ctrl.after_write();\n    plant.step_physics();")
add_executable(g1_reach_sim "${CMAKE_CURRENT_BINARY_DIR}/main.cpp" "${root}/src/mujoco_backend.cpp")
target_compile_definitions(g1_reach_sim PRIVATE G1_REBOUND)
target_compile_options(g1_reach_sim PRIVATE -Wall -Wextra -Wpedantic -ffp-contract=off)
target_include_directories(g1_reach_sim BEFORE PRIVATE
  "${CMAKE_CURRENT_BINARY_DIR}" "${CMAKE_CURRENT_SOURCE_DIR}" "${CMAKE_CURRENT_SOURCE_DIR}/../tide_rt" "${CMAKE_CURRENT_SOURCE_DIR}/../cadence_rt" "${CMAKE_CURRENT_SOURCE_DIR}/../foresight_rt" "${pivot}" "${MUJOCO_DIR}/include")
target_link_libraries(g1_reach_sim PRIVATE g1_controller "${mjlib}")
set_target_properties(g1_reach_sim PROPERTIES BUILD_RPATH "$ORIGIN/base;${ORT_LIB_DIR};${MUJOCO_DIR}")
