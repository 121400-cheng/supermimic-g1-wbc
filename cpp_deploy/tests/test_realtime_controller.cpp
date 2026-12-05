#include <atomic>
#include <cassert>
#include <cmath>
#include <iostream>
#include <limits>
#include <thread>

#include "g1_realtime_controller.hpp"
#include "lock_free_double_buffer.hpp"
#include "unitree_sdk2_adapter.hpp"

using namespace supermimic;

int main() {
  // Test 1: LockFreeLatestSlot SPSC high-frequency concurrency stress test (100k writes)
  {
    struct Payload {
      uint64_t a;
      uint64_t b;
      double val;
    };
    LockFreeLatestSlot<Payload> slot;
    std::atomic<bool> done{false};
    std::thread writer([&]() {
      for (uint64_t i = 1; i <= 100000; ++i) {
        slot.write(Payload{i, i * 2u, static_cast<double>(i) * 0.5});
      }
      done.store(true, std::memory_order_release);
    });
    uint64_t reads = 0;
    Payload p{};
    while (!done.load(std::memory_order_acquire)) {
      if (slot.read(p)) {
        ++reads;
        assert(p.a >= 1u && p.a <= 100000u);
      }
    }
    writer.join();
    assert(slot.read(p) && p.a == 100000u && p.b == 200000u);
    std::cout << "[PASS] LockFreeLatestSlot SPSC stress test (" << reads << " concurrent reads)\n";
  }

  // Test 2: UnitreeSdk2Adapter wire packing + CRC32 + E-Stop mode bit
  {
    UnitreeSdk2Adapter sdk("eth0");
    G1LowCmd cmd{};
    cmd.estop_active = false;
    cmd.q_des.fill(0.15f);
    cmd.kp.fill(80.0f);
    cmd.kd.fill(2.5f);
    sdk.write_command(cmd);
    const uint32_t crc_ok = sdk.last_wire_cmd().crc;
    assert(sdk.last_wire_cmd().motor_cmd[0].mode == 1);
    assert(crc_ok != 0u);

    cmd.estop_active = true;
    cmd.kp.fill(0.0f);
    cmd.kd.fill(4.0f);
    sdk.write_command(cmd);
    assert(sdk.last_wire_cmd().motor_cmd[0].mode == 0);
    assert(sdk.last_wire_cmd().crc != crc_ok);
    std::cout << "[PASS] UnitreeSdk2Adapter wire serialization, CRC32 & E-Stop mode bit\n";
  }

  // Test 3: LatencyStats quantile calculation
  {
    std::vector<double> v{10.0, 20.0, 30.0, 40.0, 50.0};
    auto st = G1RealtimeController::compute_stats(v);
    assert(st.count == 5 && std::abs(st.mean_us - 30.0) < 1e-9 && std::abs(st.p50_us - 30.0) < 1e-9);
    std::cout << "[PASS] LatencyStats quantile math\n";
  }

  std::cout << "ALL C++20 REALTIME UNIT TESTS PASSED!\n";
  return 0;
}
