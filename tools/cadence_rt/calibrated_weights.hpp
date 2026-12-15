#pragma once
// Frozen from tools/cadence_fit.py on Pivot SIL. Shared by both feet.
namespace cadence {
inline constexpr float threshold = 0.50f;
namespace calibration {
inline constexpr double weights[17] = {
    -0.681208392,
    0.146593555,
    0.333409208,
    -0.088462202,
    -0.426323176,
    -0.038229103,
    0.503841670,
    -0.584546954,
    0.452168067,
    -0.324836438,
    0.527424135,
    0.353533380,
    -0.399909905,
    0.673139332,
    1.389241004,
    -0.864386642,
    -1.012832904
};
}  // namespace calibration
}  // namespace cadence
