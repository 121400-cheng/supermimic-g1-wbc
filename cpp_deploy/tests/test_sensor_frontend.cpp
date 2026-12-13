#include "sensor_frontend.hpp"
#include <iostream>
#include <limits>

using namespace supermimic;
#define CHECK(x) do { if (!(x)) throw std::runtime_error(#x); } while (false)
template<class F> bool rejects(F f) {
  try { f(); } catch (const std::invalid_argument&) { return true; }
  return false;
}
int main() {
  ScanHistory scans;
  ScanHistory::Grid raw{};
  ScanHistory::Mask mask{};
  raw[0] = -.60f;
  raw[1] = .65f;
  raw[2] = std::numeric_limits<float>::quiet_NaN();
  mask.fill(true);
  const auto frame = scans.update(0, raw, mask);
  CHECK(frame[0] == -.60f && frame[1] == .50f && frame[2] == 0);
  mask.fill(false);
  CHECK(scans.update(20000, raw, mask)[0] == -.60f);
  CHECK(scans.update(40000, raw, mask)[0] == -.60f);
  CHECK(scans.update(60000, raw, mask)[0] == 0);
  CHECK(rejects([&]{ scans.update(60000, raw, mask); }));
  CHECK(rejects([&]{ scans.update(1, raw, mask); }));
  scans.reset();
  CHECK(scans.update(0, raw, mask)[0] == 0);

  JointReference::Angles fixture{};
  fixture[0] = 1.2f;
  JointReference valid(fixture), unstable(fixture);
  G1LowState sample{};
  sample.q = fixture;
  sample.q[0] += .008f;
  sample.q[28] -= .005f;
  CHECK(rejects([&]{ valid.correction(); }));
  for (int i=0; i<1000; ++i) {
    sample.timestamp_us = 2000ULL*i;
    valid.observe(sample);
    auto moving = sample;
    moving.q[1] = i % 2 ? -.012f : .012f;
    unstable.observe(moving);
  }
  auto offsets = valid.correction();
  CHECK(std::abs(offsets[0]-.008f)<1e-6f && std::abs(offsets[28]+.005f)<1e-6f);
  CHECK(rejects([&]{ unstable.correction(); }));
  CHECK(rejects([&]{ valid.observe(sample); }));
  sample.timestamp_us += 2000;
  sample.q[1] = std::numeric_limits<float>::infinity();
  CHECK(rejects([&]{ valid.observe(sample); }));
  sample.q[1] = 0;
  sample.dq[19] = .36f;
  CHECK(rejects([&]{ valid.observe(sample); }));
  std::cout << "Fixture and timestamped scan history passed\n";
}
