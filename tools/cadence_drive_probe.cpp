// Dedicated 500 Hz receiver probe. No controller, simulation labels or policy inputs.
#include "cadence_rt/dynamic.hpp"
#include "drive_stress.hpp"
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <string>

int main() {
    std::ios::sync_with_stdio(false);
    std::cin.tie(nullptr);
    std::cout.precision(17);
    cadence::Dynamic drive;
    supermimic::DriveStress<29> legacy;
    try {
        drive.configure("combined");
        return 1; // A previous drive model must not be silently stacked here.
    } catch (const std::invalid_argument&) {}
    drive.configure("dynamic");
    if (drive.step(-1,1,0,2,0,.5) != 0 || drive.apply(29,1,0,2,0,.5) != 0 ||
        drive.step(1,1,0,0,0,.5) != 0 || drive.step(1,1,0,2,0,1.1) != 0 ||
        drive.step(1,1,std::numeric_limits<double>::quiet_NaN(),2,0,.5) != 0 ||
        drive.stats().invalid_inputs!=5) return 2;
    drive.reset();
    if (drive.stats().joint_ticks || drive.stats().invalid_inputs) return 3;

    int count;
    std::string profile;
    while (std::cin >> profile >> count) {
        if (count<1 || count>100000) return 4;
        drive.configure(profile);
        legacy.configure("nominal");
        std::array<double,29> memory{};
        for (int i=0; i<count; ++i) {
            std::size_t j;
            double limited, speed, limit, alpha;
            if (!(std::cin >> j >> limited >> speed >> limit >> alpha) || j>=memory.size()) return 5;
            const auto torque = drive.apply(j,limited,speed,limit,memory[j],alpha);
            if (profile=="nominal") {
                const auto old = legacy.apply(j,limited,speed,limit,memory[j],alpha);
                if (std::bit_cast<std::uint64_t>(old)!=std::bit_cast<std::uint64_t>(torque)) return 6;
            }
            if (!std::isfinite(torque) || std::abs(torque)>limit) return 7;
            memory[j]=torque;
            const auto& s=drive.last();
            std::cout << torque << ' ' << s.loss_nm << ' ' << s.heat_before << ' ' << s.thermal_scale
                      << ' ' << s.speed_scale << ' ' << s.bandwidth_scale << ' ' << s.alpha << ' '
                      << s.filtered << ' ' << s.heat_after << '\n';
        }
        if (drive.stats().invalid_inputs) return 8;
        drive.write_report(std::cout);
    }
    return std::cin.eof() ? 0 : 9;
}
