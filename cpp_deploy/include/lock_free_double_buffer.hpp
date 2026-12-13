#pragma once

#include <atomic>
#include <cstdint>
#include <type_traits>

namespace supermimic {

/**
 * Single producer, single consumer latest-value mailbox. Intermediate writes can be skipped.
 *
 * The writer and reader each own a private slot. One acq_rel exchange transfers ownership
 * through the middle slot. Even if the writer laps the reader, it can only overwrite an
 * unclaimed value. The sequence travels with its payload.
 */
template <typename T>
class LockFreeLatestSlot {
  static_assert(std::is_trivially_copyable_v<T>, "LockFreeLatestSlot requires trivially copyable T");
  static_assert(std::atomic<uint32_t>::is_always_lock_free && std::atomic<uint64_t>::is_always_lock_free);

 public:
  LockFreeLatestSlot() = default;

  void write(const T& value) noexcept {
    const uint64_t seq = published_.load(std::memory_order_relaxed) + 1;
    slots_[writer_] = {value, seq};
    writer_ = middle_.exchange(writer_ | kUnread, std::memory_order_acq_rel) & ~kUnread;
    published_.store(seq, std::memory_order_release);
  }

  // Repeated reads return the last snapshot until a new one is published.
  bool read(T& out, uint64_t* out_seq = nullptr) noexcept {
    if (middle_.load(std::memory_order_acquire) & kUnread) {
      reader_ = middle_.exchange(reader_, std::memory_order_acq_rel) & ~kUnread;
    }
    const auto& slot = slots_[reader_];
    if (!slot.seq) return false;
    out = slot.value;
    if (out_seq) *out_seq = slot.seq;
    return true;
  }

  // For statistics only. Use read's out_seq to identify the returned snapshot.
  uint64_t sequence() const noexcept {
    return published_.load(std::memory_order_acquire);
  }

  // Both threads must be quiescent during reset.
  void reset() noexcept {
    writer_ = 0;
    reader_ = 1;
    middle_.store(2, std::memory_order_relaxed);
    published_.store(0, std::memory_order_relaxed);
    for (auto& slot : slots_) slot.seq = 0;
  }

 private:
  static constexpr uint32_t kUnread = 4;
  struct alignas(64) Slot {
    T value{};
    uint64_t seq{0};
  };
  Slot slots_[3]{};
  alignas(64) std::atomic<uint32_t> middle_{2};
  alignas(64) uint32_t reader_{1};
  alignas(64) uint32_t writer_{0};
  std::atomic<uint64_t> published_{0};
};

}  // namespace supermimic
