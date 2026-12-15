#pragma once
#include <array>
#include <bit>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <ctime>
#include <fstream>
#include <optional>
#include <stdexcept>
#include <string_view>
#include <type_traits>
#include <vector>

namespace harbor_time {
using Clock = std::chrono::steady_clock;
inline std::int64_t cpu() noexcept {
    timespec ts{};
    if(clock_gettime(CLOCK_THREAD_CPUTIME_ID,&ts))std::abort();
    return 1000000000LL*ts.tv_sec+ts.tv_nsec;
}
inline std::int64_t ns(Clock::duration d) noexcept {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(d).count();
}

struct Settings {
    const char *name=std::getenv("HARBOR_TIME"), *probe=std::getenv("HARBOR_PROBE");
    const std::string_view mode=name?name:"base";
    const bool fast=mode!="base";
    explicit Settings(bool live) {
        if(mode!="base" && mode!="fast" &&
           (live || (mode!="prior" && mode!="stale" && mode!="edge" && mode!="expired")))
            throw std::invalid_argument("Invalid Harbor test mode");
        if(live && probe)throw std::invalid_argument("Offline probes only");
    }
};
inline thread_local bool optimized=false;

struct Tag {
    std::uint64_t generation{}, sent{};
    bool alternate{};
    bool operator==(const Tag&) const = default;
};

// Comparison requires a valid primary with an authoritative ticket. An
// alternate completing after the read boundary is discarded, even on this tick.
inline bool pair(Tag expected,Tag primary,Tag alternate,Clock::time_point finished,
                 Clock::time_point boundary,bool viable) noexcept {
    return viable && expected==primary && !expected.alternate &&
           alternate==Tag{expected.generation,expected.sent,true} && finished<=boundary;
}

template<class Response>
class LocalPaths {
    using Key=std::array<std::uint64_t,9>;
    struct Entry { Key key{}; std::optional<Response> response; };
    std::array<Entry,2> entries_;
    unsigned next_{};
public:
    const Response& get(double knee,double lag,double rise,const typename Response::Path& path) noexcept {
        Key key{};
        for(int j=0;j<6;j++)key[j]=std::bit_cast<std::uint64_t>(path[j]);
        key[6]=std::bit_cast<std::uint64_t>(knee);
        key[7]=std::bit_cast<std::uint64_t>(lag);
        key[8]=std::bit_cast<std::uint64_t>(rise);
        if(optimized)for(const auto& e:entries_)if(e.response && key==e.key)return *e.response;
        auto& entry=entries_[next_++%2];
        entry.key=key;
        return entry.response.emplace(knee,lag,rise,path);
    }
};

// Pre-fault the bounded numeric store before starting the trace. Serialize
// after shutdown, preserving integer identifiers and the original precision.
// The simulator still sends the very same command before stamping "write".
class Tape {
    enum class Kind { unused, real, integer, natural };
    static constexpr std::size_t columns=320;
    std::array<Kind,columns> schema_{};
    std::vector<std::uint64_t> cells_;
    std::ostream& out_;
    std::size_t count_{}, width_{}, row_{};
public:
    Tape(std::ostream& out,std::size_t steps,bool buffer):cells_(buffer?columns*steps:0),out_(out){}
    Tape& operator<<(char c) {
        if(cells_.empty())out_<<c;
        else if(c=='\n'){
            if(!row_)width_=count_;
            if(width_!=count_ || !width_)throw std::logic_error("Diagnostic row size");
            ++row_; count_=0;
        }else if(c!=',')throw std::logic_error("Unexpected separator");
        return *this;
    }
    template<class T>
    Tape& operator<<(T x) {
        static_assert(std::is_arithmetic_v<T> && sizeof(T)<=8);
        if(cells_.empty()){out_<<x;return *this;}
        constexpr Kind k=std::is_floating_point_v<T>?Kind::real:
                         std::is_signed_v<T>?Kind::integer:Kind::natural;
        if(count_>=columns || (row_ && schema_[count_]!=k))
            throw std::logic_error("Diagnostic schema mismatch");
        schema_[count_]=k;
        auto& value=cells_.at(row_*columns+count_++);
        if constexpr(k==Kind::real)value=std::bit_cast<std::uint64_t>(double(x));
        else value=std::uint64_t(x);
        return *this;
    }
    void flush(std::size_t steps) {
        if(cells_.empty())return;
        if(count_ || steps!=row_)throw std::logic_error("Incomplete diagnostics");
        for(std::size_t i=0;i<row_;++i){
            for(std::size_t j=0;j<width_;++j){
                if(j)out_<<',';
                const auto v=cells_[i*columns+j];
                if(schema_[j]==Kind::real)out_<<std::bit_cast<double>(v);
                else if(schema_[j]==Kind::integer)out_<<std::bit_cast<std::int64_t>(v);
                else out_<<v;
            }
            out_<<'\n';
        }
    }
};
} // namespace harbor_time
