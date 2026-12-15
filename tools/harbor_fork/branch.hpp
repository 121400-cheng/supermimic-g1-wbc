#pragma once
// Linux, single-threaded deterministic SIL only. Never included in deployment.
#include <array>
#include <cerrno>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string_view>
#include <vector>
#include <openssl/sha.h>
#include <sys/prctl.h>
#include <sys/wait.h>
#include <unistd.h>

namespace split_sil {
namespace fs = std::filesystem;
constexpr int edge = 2044;
inline unsigned split_tasks = 0;
inline bool shadow = false;
inline bool suppressed = false;

inline bool withhold(std::uint64_t tick, std::uint64_t sent) {
    if (!shadow || tick != edge) return false;
    if (sent != 2041 || suppressed) throw std::logic_error("Wrong plan identity");
    suppressed = true;
    return true;
}

struct Output { std::ofstream& stream; fs::path path; };

inline void split(const char* mode, const fs::path& base, std::ofstream& audit,
                  std::initializer_list<Output> files) {
    const std::string_view choice(mode);
    if (choice != "noop" && choice != "shadow") throw std::invalid_argument("Unknown branch");
    const auto dir = base / "child";
    if (!fs::create_directory(dir)) throw std::logic_error("Child exists");
    for (const auto& file : files) {
        if (!file.stream.is_open() || !fs::equivalent(base, file.path.parent_path()))
            throw std::logic_error("Missing isolated log");
        file.stream.flush();
    }
    std::cout.flush();
    std::cerr.flush();
    for ([[maybe_unused]] const auto& task : fs::directory_iterator("/proc/self/task")) ++split_tasks;
    if (split_tasks != 1) throw std::logic_error("Branch requires exactly one task");
    const auto parent = ::getpid();
    const auto child = ::fork();
    if (child < 0) throw std::runtime_error("Failed to fork");
    if (child == 0) {
        if (::prctl(PR_SET_PDEATHSIG, SIGKILL) || ::getppid()!=parent) ::_exit(73);
        // All file buffers were drained at the boundary. Never write through
        // inherited descriptions. Report streams can have an empty prefix.
        for (const auto& file : files) {
            file.stream.close();
            const auto fresh = dir / file.path.filename();
            fs::copy_file(file.path, fresh);
            file.stream.open(fresh, std::ios::binary | std::ios::app);
        }
        shadow = choice == "shadow";
    } else {
        int status = 0;
        pid_t done;
        do { done = ::waitpid(child, &status, 0); } while (done < 0 && errno == EINTR);
        if (done != child || !WIFEXITED(status) || WEXITSTATUS(status))
            throw std::runtime_error("Child replay failed");
    }
    auto path = (child==0 ? dir : base) / "audit.csv";
    if (fs::exists(path)) throw std::logic_error("Existing audit");
    audit.exceptions(std::ios::badbit | std::ios::failbit);
    audit.open(path);
    audit << "tick,split_tasks,prefix_replies,shadow,skip,nstate,now,sensor,scan,source,packet,sent,rx_source,seq,applied_seq,pre,input,policy,tx,rx,applied,post\n";
}

inline std::string hash(const unsigned char* data, std::size_t n) {
    unsigned char h[SHA256_DIGEST_LENGTH];
    if (!SHA256(data,n,h)) throw std::runtime_error("SHA256 failed");
    std::string result;
    constexpr char hex[]="0123456789abcdef";
    for (unsigned char v : h) {result+=hex[v>>4]; result+=hex[v&15];}
    return result;
}

inline std::string state(const std::vector<double>& v) {
    return hash(reinterpret_cast<const unsigned char*>(v.data()),v.size()*sizeof(double));
}

// Hash fields individually, excluding structure padding, addresses and wall-clock samples.
template<class... Fields> std::string fields(const Fields&... f) {
    std::vector<unsigned char> bytes;
    const auto append = [&](const auto& x) {
        const auto* p = reinterpret_cast<const unsigned char*>(&x);
        bytes.insert(bytes.end(),p,p+sizeof(x));
    };
    (append(f),...);
    return hash(bytes.data(),bytes.size());
}
inline std::string command(const supermimic::G1LowCmd& c) {
    return fields(c.q_des,c.dq_des,c.kp,c.kd,c.tau_ff,c.tau_total,c.estop_active,c.policy_seq);
}
} // namespace split_sil
