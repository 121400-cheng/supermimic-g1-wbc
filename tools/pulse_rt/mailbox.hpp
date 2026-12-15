#pragma once
#include <atomic>
#include <thread>
#include <stdexcept>

namespace pulse {
// Single producer/consumer, one in-flight snapshot. The servo owns the slot
// while idle or ready. No locking, polling loop or thread creation on tick.
template<class Task>
class Mailbox {
    enum Phase : unsigned { idle, queued, ready, closing };
    static_assert(std::atomic<Phase>::is_always_lock_free);
    std::atomic<Phase> phase_{idle};
    std::thread worker_;
    Task slot_{};
    void publish(Phase p) noexcept {
        phase_.store(p,std::memory_order_release);
        phase_.notify_one();
    }
public:
    template<class Setup>
    void start(Setup setup) {
        std::atomic<int> boot{0};
        worker_=std::thread([&,this] {
            try { setup(); } catch (...) { boot.store(-1);return; }
            boot.store(1);
            for (;;) {
                auto p=phase_.load(std::memory_order_acquire);
                if(p==closing)return;
                if(p==queued){slot_.solve();publish(ready);}
                else phase_.wait(p,std::memory_order_acquire);
            }
        });
        // Only at construction, never in a control cycle.
        while(!boot.load())std::this_thread::yield();
        if(boot.load()<0){worker_.join();throw std::runtime_error("Worker setup");}
    }
    Task* writable() noexcept {
        return phase_.load(std::memory_order_relaxed)==idle ? &slot_ : nullptr;
    }
    void post(bool asynchronous) noexcept {
        if(asynchronous)publish(queued);
        else {slot_.solve();phase_.store(ready,std::memory_order_release);}
    }
    const Task* read() const noexcept {
        return phase_.load(std::memory_order_acquire)==ready ? &slot_ : nullptr;
    }
    void release() noexcept {phase_.store(idle,std::memory_order_release);}
    // Never replace queued with closing until the worker has published.
    ~Mailbox() {
        if(!worker_.joinable())return;
        phase_.wait(queued,std::memory_order_acquire);
        publish(closing);
        worker_.join();
    }
};
} // namespace pulse
