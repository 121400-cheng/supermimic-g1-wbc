// Standalone replay of the command front end. No simulator, ORT or controller library.
#include "heading_hold.hpp"
#include "stride_feedback.hpp"

#include <bit>
#include <charconv>
#include <iostream>
#include <stdexcept>
#include <string_view>

using namespace supermimic;

template <class T>
T number(std::string_view s) {
  T value{};
  auto [end, ec] = std::from_chars(s.begin(), s.end(), value);
  if (ec != std::errc{} || end != s.end() || !std::isfinite(value))
    throw std::invalid_argument("Invalid replay option");
  return value;
}

int main(int argc, char** argv) try {
  static_assert(std::endian::native == std::endian::little && sizeof(float) == 4);
  if (argc < 8)
    throw std::invalid_argument("Usage: stride_replay ticks dim heading vx vy wz height [feedback flags]");
  const int ticks = number<int>(argv[1]), dim = number<int>(argv[2]), imu = number<int>(argv[3]);
  if (ticks < 1 || (dim != kBlindInputDim && dim != kPerceptiveInputDim) || (imu != 0 && imu != 1))
    throw std::invalid_argument("Invalid replay shape or heading flag");
  const Command4D demand{number<float>(argv[4]), number<float>(argv[5]),
                         number<float>(argv[6]), number<float>(argv[7])};
  bool feedback = false;
  StrideFeedback::Config cfg;
  for (int i = 8; i < argc; ++i) {
    const std::string_view flag = argv[i];
    if (flag == "--feedback") feedback = true;
    else if (++i >= argc) throw std::invalid_argument("Missing feedback value");
    else if (flag == "--speed-gain") cfg.speed_gain = number<double>(argv[i]);
    else if (flag == "--lateral-gain") cfg.lateral_gain = number<double>(argv[i]);
    else if (flag == "--cross-vx") cfg.crossing_speed = number<double>(argv[i]);
    else if (flag == "--cross-height") cfg.crossing_height = number<double>(argv[i]);
    else if (flag == "--approach") cfg.approach = number<double>(argv[i]);
    else throw std::invalid_argument("Unknown feedback option");
  }

  std::ios::sync_with_stdio(false);
  std::cin.tie(nullptr);
  std::cin.exceptions(std::ios::badbit | std::ios::failbit);
  std::cout.exceptions(std::ios::badbit | std::ios::failbit);
  std::array<std::string, kNumJoints> names;
  for (auto& name : names) std::getline(std::cin, name);
  HeadingHold heading;
  StrideFeedback loop(names, cfg);
  G1LowState state{};
  StrideFeedback::Grid grid{};
  auto read = [](auto& field) { std::cin.read(reinterpret_cast<char*>(&field), sizeof(field)); };
  for (int k = 0; k < ticks; ++k) {
    read(state.timestamp_us);
    read(state.projected_gravity);
    read(state.imu_ang_vel);
    read(state.q);
    read(state.dq);
    if (dim == kPerceptiveInputDim) read(grid);
    auto cmd = imu ? heading.update(state, demand) : demand;
    if (feedback) cmd = loop.update(state, demand, cmd, heading.relative_yaw(),
                                    dim == kPerceptiveInputDim ? &grid : nullptr);
    const float output[]{cmd.vx, cmd.vy, cmd.wz, cmd.h_pelvis};
    std::cout.write(reinterpret_cast<const char*>(output), sizeof(output));
  }
  if (std::cin.peek() != std::char_traits<char>::eof()) throw std::invalid_argument("Trailing frame data");
  return 0;
} catch (const std::exception& e) {
  std::cerr << e.what() << '\n';
  return 1;
}
