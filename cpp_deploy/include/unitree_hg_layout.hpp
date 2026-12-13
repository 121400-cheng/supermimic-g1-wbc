#pragma once

// Fixed-width local images for Unitree HG CRC verification. These are not CDR packets.
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <span>
#include <type_traits>

namespace supermimic::hg {

static_assert(std::endian::native == std::endian::little);
static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559);
constexpr std::size_t slots = 35;

struct MotorCmd {
  uint8_t mode{};
  uint8_t pad[3]{};
  float q{}, dq{}, tau{}, kp{}, kd{};
  uint32_t reserve{};
};
struct LowCmd {
  uint8_t mode_pr{}, mode_machine{};
  uint8_t pad[2]{};
  std::array<MotorCmd, slots> motor_cmd{};
  std::array<uint32_t, 4> reserve{};
  uint32_t crc{};
};
struct Imu {
  std::array<float, 4> quaternion{};
  std::array<float, 3> gyroscope{}, accelerometer{}, rpy{};
  int16_t temperature{};
  uint8_t pad[2]{};
};
struct MotorState {
  uint8_t mode{};
  uint8_t pad[3]{};
  float q{}, dq{}, ddq{}, tau_est{};
  std::array<int16_t, 2> temperature{};
  float vol{};
  std::array<uint32_t, 2> sensor{};
  uint32_t motorstate{};
  std::array<uint32_t, 4> reserve{};
};
struct LowState {
  std::array<uint32_t, 2> version{};
  uint8_t mode_pr{}, mode_machine{};
  uint8_t pad[2]{};
  uint32_t tick{};
  Imu imu_state{};
  std::array<MotorState, slots> motor_state{};
  std::array<uint8_t, 40> wireless_remote{};
  std::array<uint32_t, 4> reserve{};
  uint32_t crc{};
};

static_assert(sizeof(MotorCmd) == 28 && sizeof(MotorState) == 56 && sizeof(Imu) == 56);
static_assert(sizeof(LowCmd) == 1004 && offsetof(LowCmd, motor_cmd) == 4 && offsetof(LowCmd, crc) == 1000);
static_assert(sizeof(LowState) == 2092 && offsetof(LowState, motor_state) == 72 &&
              offsetof(LowState, crc) == 2088);

template <class T>
using Image = std::array<std::byte, sizeof(T)>;

// SDK2 Crc32Core consumes aligned little-endian words MSB first. The final
// CRC word is excluded. All padding and reserve bytes preceding it count.
template <class T>
uint32_t crc32(const T& msg) noexcept {
  static_assert(std::is_same_v<T, LowCmd> || std::is_same_v<T, LowState>);
  const auto words = std::bit_cast<std::array<uint32_t, sizeof(T) / 4>>(msg);
  uint32_t crc = 0xffffffffu;
  for (std::size_t i = 0; i + 1 < words.size(); ++i) {
    crc ^= words[i];
    for (int b = 0; b < 32; ++b)
      crc = (crc << 1) ^ ((crc >> 31) ? 0x04c11db7u : 0u);
  }
  return crc;
}

template <class T>
bool unpack(std::span<const std::byte> bytes, T& result) noexcept {
  if (bytes.size() != sizeof(T)) return false;
  T value{};
  std::memcpy(static_cast<void*>(&value), bytes.data(), bytes.size());
  if (value.crc != crc32(value)) return false;
  result = value;
  return true;
}

}  // namespace supermimic::hg
