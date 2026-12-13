// Offline reference for tools/check_servo_training.py. No MuJoCo, robot or DDS.
#include <algorithm>
#include <array>
#include <cmath>
#include <iomanip>
#include <iostream>
#include "drive_stress.hpp"
#include "servo_stress.hpp"

int main() {
  constexpr int n = 29;
  std::array<double, n> kp{}, kd{}, limit{};
  for (int j = 0; j < n; ++j)
    if (!(std::cin >> kp[j] >> kd[j] >> limit[j])) return 1;
  std::cout << std::setprecision(17);
  int ticks;
  while (std::cin >> ticks) {
    double play, fraction, tau;
    if (!(std::cin >> play >> fraction >> tau) || ticks <= 0 || tau < 0) return 2;
    const double alpha = tau == 0 ? 1 : -std::expm1(-2. / tau);
    std::array<float, n> origin{};
    for (float& value : origin) if (!(std::cin >> value)) return 3;
    supermimic::ServoStress<n> servo(play, fraction, origin);
    supermimic::DriveStress<n> motor;
    std::array<double, n> memory{};
    for (int t = 0; t < ticks; ++t) {
      for (int j = 0; j < n; ++j) {
        double target, q, dq;
        if (!(std::cin >> target >> q >> dq)) return 4;
        const auto ref = servo.apply(j, target, dq, limit[j], false);
        const double pd = kp[j]*(ref.reference - q) - kd[j]*dq;
        const double clipped = std::clamp(pd, -limit[j], limit[j]);
        memory[j] = motor.apply(j, clipped, dq, limit[j], memory[j], alpha);
        std::cout << ref.reference << ' ' << memory[j] << ' ' << ref.passive_nm
                  << ' ' << (pd != clipped) << '\n';
      }
    }
  }
  return std::cin.eof() ? 0 : 5;
}
