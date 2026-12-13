#include "unitree_sdk2_adapter.hpp"

#include <iostream>

#ifdef HG_REFERENCE
#include "reference.hpp"
#endif

using namespace supermimic;
#define CHECK(x) do { if (!(x)) throw std::runtime_error("Failed: " #x); } while (false)

namespace {
constexpr uint32_t state_crc = 0x93a5ac6bu, cmd_crc = 0x6e41a7dau;

hg::LowState fixture() {
  hg::LowState s{};
  s.version = {1, 2};
  s.mode_machine = 17;
  s.tick = 0xfffffffeu;
  s.imu_state.quaternion.fill(0.5f);
  s.imu_state.gyroscope = {0.25f, 0.5f, -0.75f};
  s.imu_state.temperature = -8;
  for (int i = 0; i < 35; ++i) {
    auto& m = s.motor_state[i];
    m.mode = 1;
    m.q = i / 32.f;
    m.dq = -(i + 1) / 64.f;
    m.temperature[1] = -1;
    m.sensor[0] = i;
  }
  s.wireless_remote[39] = 165;
  s.reserve[3] = 0x12345678;
  s.crc = hg::crc32(s);
  return s;
}

auto pack(hg::LowState s) {
  s.crc = hg::crc32(s);
  return std::bit_cast<hg::Image<hg::LowState>>(s);
}

template <class F>
void require_error(F run) {
  try { run(); } catch (const std::logic_error&) { return; }
  throw std::runtime_error("Expected rejection");
}

#ifdef HG_REFERENCE
// The official generated classes and CRC function are compiled in isolation.
template <class T>
uint32_t reference_crc(const T& obj) {
  std::array<uint32_t, sizeof(T) / 4> words{};
  std::memcpy(words.data(), &obj, sizeof(obj));
  return Crc32Core(words.data(), words.size() - 1);
}

void check_official(UnitreeSdk2Adapter& adapter, const G1LowCmd& targets) {
  using namespace unitree_hg::msg::dds_;
  static_assert(sizeof(LowState_) == 2092 && sizeof(LowCmd_) == 1004);
  CHECK(UnitreeSdk2Adapter::sdk_order() == sdk_pr_names);
  LowState_ s{};
  s.version() = {1, 2};
  s.mode_machine() = 17;
  s.tick() = 0xfffffffeu;
  s.imu_state().quaternion().fill(0.5f);
  s.imu_state().gyroscope() = {0.25f, 0.5f, -0.75f};
  s.imu_state().temperature() = -8;
  for (int i = 0; i < 35; ++i) {
    auto& m = s.motor_state()[i];
    m.mode() = 1;
    m.q() = i / 32.f;
    m.dq() = -(i + 1) / 64.f;
    m.temperature()[1] = -1;
    m.sensor()[0] = i;
  }
  s.wireless_remote()[39] = 165;
  s.reserve()[3] = 0x12345678;
  s.crc() = reference_crc(s);
  CHECK(s.crc() == state_crc);
  CHECK(std::memcmp(&s, pack(fixture()).data(), sizeof(s)) == 0);
  CHECK(adapter.ingest_generated(s, 0));
  adapter.write_command(targets);
  LowCmd_ expected{}, received{};
  expected.mode_pr() = 0;
  expected.mode_machine() = s.mode_machine();
  for (int i = 0; i < 29; ++i) {
    auto& m = expected.motor_cmd()[i];
    m.mode() = 1;
    m.q() = (29 - i) / 32.f;
    m.dq() = -(29 - i) / 64.f;
    m.tau() = 0.125f;
    m.kp() = 2;
    m.kd() = 0.5f;
  }
  expected.crc() = reference_crc(expected);
  adapter.copy_to_generated(received);
  CHECK(expected.crc() == cmd_crc && received == expected);
  CHECK(std::memcmp(&expected, &received, sizeof(expected)) == 0);
  std::cout << "Official generated classes + Crc32Core: 2092/1004 bytes identical\n";
}
#endif
}  // namespace

int main() {
  auto names = UnitreeSdk2Adapter::sdk_order();
  std::reverse(names.begin(), names.end());
  auto broken = names;
  broken[0] = broken[1];
  require_error([&] { UnitreeSdk2Adapter rejected(broken); });
  broken[0] = "unknown";
  require_error([&] { UnitreeSdk2Adapter rejected(broken); });

  UnitreeSdk2Adapter adapter(names);
  G1LowState state{};
  G1LowCmd targets{};
  CHECK(!adapter.read_state(state));
  require_error([&] { adapter.write_command(targets); });
  for (int j = 0; j < 29; ++j) {
    targets.q_des[j] = (j + 1) / 32.f;
    targets.dq_des[j] = -(j + 1) / 64.f;
    targets.tau_ff[j] = 0.125f;
    targets.tau_total[j] = 12;
    targets.kp[j] = 2;
    targets.kd[j] = 0.5f;
  }
  auto msg = fixture();
  CHECK(msg.crc == state_crc && adapter.ingest(pack(msg), 0));
  CHECK(adapter.read_state(state) && state.timestamp_us == 0);
  CHECK(state.projected_gravity[0] == 0 && state.projected_gravity[1] == -1 &&
        state.projected_gravity[2] == 0 && state.imu_ang_vel == msg.imu_state.gyroscope);
  for (int j = 0; j < 29; ++j)
    CHECK(state.q[j] == (28 - j) / 32.f && state.dq[j] == -(29 - j) / 64.f);

  adapter.write_command(targets);
  auto bytes = adapter.command_image();
  hg::LowCmd output{};
  CHECK(hg::unpack(bytes, output) && output.crc == cmd_crc);
  CHECK(output.mode_pr == 0 && output.mode_machine == 17 && output.motor_cmd[0].tau == 0.125f);
  for (int i = 29; i < 35; ++i) CHECK(output.motor_cmd[i].mode == 0);
  bytes[19] ^= std::byte{1};
  CHECK(!hg::unpack(bytes, output));
  targets.estop_active = true;
  adapter.write_command(targets);
  const auto& damped = adapter.last_wire_cmd().motor_cmd[0];
  CHECK(damped.mode == 1 && damped.kp == 0 && damped.kd == 0.5f && damped.dq == 0 && damped.tau == 0);
  targets.estop_active = false;
  auto invalid = targets;
  invalid.kp[2] = std::numeric_limits<float>::infinity();
  require_error([&] { adapter.write_command(invalid); });
  require_error([&] { adapter.command_image(); });

  CHECK(!adapter.ingest(pack(msg), 2000));  // Duplicate tick
  CHECK(!adapter.read_state(state));
  msg.tick = 0;  // Valid uint32 wrap
  CHECK(adapter.ingest(pack(msg), 4000));
  CHECK(adapter.read_state(state) && state.timestamp_us == 4000);
  msg.tick = 0xffffffffu;
  CHECK(!adapter.ingest(pack(msg), 6000));
  msg.tick = 1;
  CHECK(!adapter.ingest(pack(msg), 3999));
  auto bad = pack(msg);
  bad[2000] ^= std::byte{1};  // Unused motor slot is still covered by the CRC.
  CHECK(!adapter.ingest(bad, 6000));
  CHECK(!adapter.ingest(std::span(bad).first(2088), 6000));
  msg.mode_pr = 1;
  CHECK(!adapter.ingest(pack(msg), 6000));
  msg.mode_pr = 0;
  msg.mode_machine = 18;
  CHECK(!adapter.ingest(pack(msg), 6000));
  msg.mode_machine = 17;
  msg.imu_state.quaternion = {};
  CHECK(!adapter.ingest(pack(msg), 6000));
  msg.imu_state.quaternion[0] = 1;
  msg.motor_state[1].motorstate = 1;
  CHECK(!adapter.ingest(pack(msg), 6000));
  msg.motor_state[1].motorstate = 0;
  msg.imu_state.gyroscope[2] = std::numeric_limits<float>::quiet_NaN();
  CHECK(!adapter.ingest(pack(msg), 6000));
  msg.imu_state.gyroscope[2] = 0;
  msg.motor_state[7].dq = std::numeric_limits<float>::infinity();
  CHECK(!adapter.ingest(pack(msg), 6000));
  msg.motor_state[7].dq = 0;
  CHECK(adapter.ingest(pack(msg), 6000));
  CHECK(adapter.read_state(state) && state.projected_gravity[2] == -1);
#ifdef HG_REFERENCE
  UnitreeSdk2Adapter second(names);
  check_official(second, targets);
#endif
  std::cout << "HG offline checks passed, state CRC 93a5ac6b, command CRC 6e41a7da\n";
}
