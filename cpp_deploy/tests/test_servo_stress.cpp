#include "servo_stress.hpp"

#include <limits>
#include <sstream>

#define CHECK(x) do { if (!(x)) throw std::runtime_error("Failed: " #x); } while (false)

int main() {
  using Stress = supermimic::ServoStress<2>;
  const std::array<float, 2> initial{0, .5f};
  Stress nominal(0, 0, initial);
  auto identity = nominal.apply(0, .123, -2, 100, false);
  CHECK(identity.reference == .123 && identity.passive_nm == 0);
  Stress test(2, .0025, initial);
  auto sample = [&](double command) { return test.apply(0, command, 0, 100, false).reference; };
  CHECK(sample(.001) == 0);
  CHECK(sample(.010) == .008);
  CHECK(sample(.007) == .008);  // 3 mrad reversal inside a 4 mrad full play width
  CHECK(sample(.005) == .007);
  CHECK(test.stats().play_held == 2);
  CHECK(test.apply(1, .501, 0, 50, false).reference == .5);  // independent memory
  test.reset(initial);
  CHECK(test.stats().samples == 0 && sample(.001) == 0);
  const auto forward = test.apply(0, .01, .2, 100, false);
  const auto reverse = test.apply(0, .01, -.2, 100, false);
  CHECK(forward.passive_nm == -reverse.passive_nm);
  CHECK(std::abs(forward.passive_nm + .25 * std::tanh(1.)) < 1e-14);
  CHECK(test.stats().dissipation_j > 0 && test.stats().friction_active == 2);
  const auto fault = test.apply(0, -.2, 3, 100, true);
  CHECK(fault.reference == -.2 && fault.passive_nm == 0 && test.stats().bypass == 1);
  for (double v : {-20., -.01, 0., .01, 20.}) {
    const auto p = test.apply(1, .5, v, 139, false).passive_nm;
    CHECK(v*p <= 0 && std::abs(p) <= .0025*139);
  }
  auto rejected = [](auto action) {
    try { action(); } catch (const std::invalid_argument&) { return true; }
    return false;
  };
  CHECK(rejected([&] { Stress bad(-1, 0, initial); }));
  CHECK(rejected([&] { Stress bad(0, .06, initial); }));
  CHECK(rejected([&] { Stress bad(0, std::numeric_limits<double>::infinity(), initial); }));
  CHECK(rejected([&] { test.apply(0, 0, std::numeric_limits<double>::quiet_NaN(), 1, false); }));
  std::ostringstream report;
  test.report(report);
  CHECK(report.str().find("\"bypass\":1") != std::string::npos);
}
