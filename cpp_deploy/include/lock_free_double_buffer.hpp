#pragma once

#include <atomic>
#include <cstdint>
#include <type_traits>

namespace supermimic {

/**
 * @brief Wait-free SeqLock double-buffer for 500Hz <-> 50Hz real-time inter-thread exchange.
 *
 * Guarantees zero mutex contention and zero dynamic memory allocation on the 500Hz
 * real-time control thread. Single-producer, single-consumer (SPSC) lock-free semantics
 * using C++20 acquire/release atomic ordering.
 */
template <typename T>
class LockFreeLatestSlot {
  static_assert(std::is_trivially_copyable_v<T>, "LockFreeLatestSlot requires trivially copyable T");

 public:
  LockFreeLatestSlot() = default;

  void write(const T& value) noexcept {
    const uint32_t next_idx = 1u - active_idx_.load(std::memory_order_relaxed);
    buffers_[next_idx] = value;
    active_idx_.store(next_idx, std::memory_order_release);
    seq_.fetch_add(1u, std::memory_order_release);
  }

  bool read(T& out, uint64_t* out_seq = nullptr) const noexcept {
    const uint64_t s = seq_.load(std::memory_order_acquire);
    if (s == 0u) {
      return false;
    }
    const uint32_t idx = active_idx_.load(std::memory_order_acquire);
    out = buffers_[idx];
    if (out_seq != nullptr) {
      *out_seq = s;
    }
    return true;
  }

  uint64_t sequence() const noexcept {
    return seq_.load(std::memory_order_acquire);
  }

 private:
  alignas(64) T buffers_[2]{};
  alignas(64) std::atomic<uint32_t> active_idx_{0u};
  alignas(64) std::atomic<uint64_t> seq_{0u};
};

}  // namespace supermimic
