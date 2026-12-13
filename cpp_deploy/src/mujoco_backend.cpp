#include "mujoco_backend.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <fstream>
#include <limits>
#include <memory>
#include <numbers>
#include <unordered_set>
#include <sstream>
#include <stdexcept>
#include <type_traits>
#include <unordered_map>

namespace supermimic {

namespace {
constexpr double kAnkleSoleOffset = 0.0383;
constexpr double kScanXs[9] = {-0.30, -0.125, 0.05, 0.225, 0.40, 0.575, 0.75, 0.925, 1.10};
constexpr double kScanYs[7] = {-0.45, -0.30, -0.15, 0.00, 0.15, 0.30, 0.45};

std::string strip_prefix(const std::string& s) {
  const auto pos = s.rfind('/');
  return pos == std::string::npos ? s : s.substr(pos + 1);
}

struct FootLoads {
  double fz{}, moment_x{};
  bool pit{}, wall{};

  // Only count upward-dominant normal forces, excluding tangential friction.
  // A 1 N total threshold rejects negligible solver contacts.
  bool supported() const { return fz >= 1.0; }
  double support_x() const { return supported() ? moment_x / fz : 0.0; }
};

double tilt_deg(const mjData* data, int body) {
  if (body < 0) return -1.0;  // optional torso unavailable
  const double up = data->xmat[9 * body + 8];
  return std::acos(std::clamp(up, -1.0, 1.0)) * 180.0 / std::numbers::pi;
}
}  // namespace

G1ModelMeta MuJoCoBackend::load_meta_file(const std::string& path) {
  std::ifstream fin(path);
  if (!fin) {
    throw std::runtime_error("Cannot open G1 metadata file: " + path);
  }
  G1ModelMeta meta{};
  std::unordered_set<std::string> required{
      "joint_names", "default_joint_pos", "action_scale", "joint_stiffness", "joint_damping"};
  std::string line;
  auto parse_csv_str = [](const std::string& s) {
    std::vector<std::string> out;
    std::stringstream ss(s);
    std::string tok;
    while (std::getline(ss, tok, ',')) {
      while (!tok.empty() && (tok.front() == ' ' || tok.front() == '\r')) tok.erase(tok.begin());
      while (!tok.empty() && (tok.back() == ' ' || tok.back() == '\r')) tok.pop_back();
      if (tok.empty()) throw std::runtime_error("Empty G1 metadata value");
      out.push_back(tok);
    }
    return out;
  };
  while (std::getline(fin, line)) {
    const auto eq = line.find('=');
    if (eq == std::string::npos) throw std::runtime_error("Expected key=value");
    const std::string key = line.substr(0, eq);
    const std::string val = line.substr(eq + 1);
    const auto toks = parse_csv_str(val);
    if (!required.erase(key) || toks.size() != kNumJoints || val.back() == ',')
      throw std::runtime_error("Invalid or duplicate metadata field " + key);
    if (key == "joint_names") {
      if (std::unordered_set<std::string>(toks.begin(), toks.end()).size() != kNumJoints)
        throw std::runtime_error("Duplicate ONNX joint name");
      for (int i = 0; i < kNumJoints; ++i) meta.joint_names[i] = toks[i];
    } else {
      auto& values = key == "default_joint_pos" ? meta.default_jpos :
                     key == "action_scale" ? meta.action_scale :
                     key == "joint_stiffness" ? meta.kp : meta.kd;
      for (int i = 0; i < kNumJoints; ++i) {
        size_t len = 0;
        values[i] = std::stof(toks[i], &len);
        if (len != toks[i].size() || !std::isfinite(values[i]) ||
            (key != "default_joint_pos" && values[i] <= 0))
          throw std::runtime_error("Invalid number in " + key);
      }
    }
  }
  if (!required.empty()) throw std::runtime_error("Missing metadata field " + *required.begin());
  return meta;
}

G1RealtimeController::Config MuJoCoBackend::config() const {
  return {meta_.default_jpos, meta_.action_scale, meta_.kp, meta_.kd, limits_};
}

MuJoCoBackend::MuJoCoBackend(const std::string& model_path, const G1ModelMeta& meta)
    : meta_(meta) {
  char err[1024] = {0};
  if (model_path.size() >= 4 && model_path.substr(model_path.size() - 4) == ".mjb") {
    m_ = mj_loadModel(model_path.c_str(), nullptr);
  } else {
    m_ = mj_loadXML(model_path.c_str(), nullptr, err, sizeof(err));
  }
  if (!m_) {
    throw std::runtime_error(std::string("Failed to load MuJoCo model: ") + model_path + " (" + err + ")");
  }
  std::unique_ptr<mjModel, decltype(&mj_deleteModel)> guard(m_, mj_deleteModel);
  if (m_->nu != kNumJoints || m_->njnt != kNumJoints + 1 ||
      m_->jnt_type[0] != mjJNT_FREE || std::abs(m_->opt.timestep - 0.002) > 1e-9)
    throw std::runtime_error("Expected a floating-base 29-joint G1 with a 2 ms timestep");

  std::unordered_map<std::string, int> act_map;
  for (int i = 0; i < m_->nu; ++i) {
    const char* nm = mj_id2name(m_, mjOBJ_ACTUATOR, i);
    if (!nm || !act_map.emplace(strip_prefix(nm), i).second)
      throw std::runtime_error("Missing or ambiguous actuator name");
  }
  std::unordered_map<std::string, int> jnt_map;
  for (int i = 1; i < m_->njnt; ++i) {
    const char* nm = mj_id2name(m_, mjOBJ_JOINT, i);
    if (!nm || !jnt_map.emplace(strip_prefix(nm), i).second)
      throw std::runtime_error("Missing or ambiguous joint name");
  }

  for (int i = 0; i < kNumJoints; ++i) {
    const auto& jn = meta_.joint_names[i];
    if (!jnt_map.count(jn) || !act_map.count(jn)) {
      throw std::runtime_error("Missing joint or actuator in MuJoCo model: " + jn);
    }
    const int jid = jnt_map[jn];
    qpos_idx_[i] = m_->jnt_qposadr[jid];
    qvel_idx_[i] = m_->jnt_dofadr[jid];
    ctrl_idx_[i] = act_map[jn];
    const int ci = ctrl_idx_[i];
    auto* gain = m_->actuator_gainprm + mjNGAIN * ci;
    auto* bias = m_->actuator_biasprm + mjNBIAS * ci;
    const auto* bounds = m_->actuator_forcerange + 2 * ci;
    // Original G1 position servos must agree with the ONNX metadata (rounded to 3 decimals).
    if (m_->jnt_type[jid] != mjJNT_HINGE || m_->actuator_trntype[ci] != mjTRN_JOINT ||
        m_->actuator_trnid[2 * ci] != jid || m_->actuator_gear[6 * ci] != 1 ||
        m_->actuator_dyntype[ci] != mjDYN_NONE || m_->actuator_gaintype[ci] != mjGAIN_FIXED ||
        m_->actuator_biastype[ci] != mjBIAS_AFFINE || bias[0] != 0 ||
        !(std::abs(gain[0] - meta_.kp[i]) <= 0.001 && std::abs(bias[1] + meta_.kp[i]) <= 0.001 &&
          std::abs(bias[2] + meta_.kd[i]) <= 0.001) || !m_->actuator_forcelimited[ci] ||
        !std::isfinite(bounds[1]) || bounds[1] <= 0 || bounds[0] != -bounds[1])
      throw std::runtime_error("G1 transmission, gain or torque limit mismatch: " + jn);
    limits_[i] = static_cast<float>(bounds[1]);
    // Convert to direct torque to avoid a second PD loop when applying LowCmd.
    gain[0] = 1;
    bias[1] = bias[2] = 0;
    m_->actuator_ctrllimited[ci] = 0;
  }

  pelvis_id_ = mj_name2id(m_, mjOBJ_BODY, "robot/pelvis");
  torso_id_ = mj_name2id(m_, mjOBJ_BODY, "robot/torso_link");
  for (int i = 0; i < 3; ++i) {
    const auto name = "gap_deck_" + std::to_string(i);
    gap_decks_[i] = mj_name2id(m_, mjOBJ_GEOM, name.c_str());
  }
  la_id_ = mj_name2id(m_, mjOBJ_BODY, "robot/left_ankle_roll_link");
  ra_id_ = mj_name2id(m_, mjOBJ_BODY, "robot/right_ankle_roll_link");
  const int imu_sid = mj_name2id(m_, mjOBJ_SENSOR, "robot/imu_ang_vel");
  if (pelvis_id_ < 0 || la_id_ < 0 || ra_id_ < 0 || imu_sid < 0) {
    throw std::runtime_error("Missing required G1 bodies or IMU sensor in MuJoCo model");
  }
  if (m_->sensor_dim[imu_sid] != 3) throw std::runtime_error("Expected 3-axis IMU");
  imu_adr_ = m_->sensor_adr[imu_sid];
  d_ = mj_makeData(m_);
  if (!d_) throw std::runtime_error("mj_makeData failed");
  guard.release();
  reset();
}

MuJoCoBackend::~MuJoCoBackend() {
  if (d_) mj_deleteData(d_);
  if (m_) mj_deleteModel(m_);
}

void MuJoCoBackend::reset() {
  drive_.reset();
  mj_resetData(m_, d_);
  d_->qpos[0] = 0.0;
  d_->qpos[1] = 0.0;
  d_->qpos[2] = 0.76;
  d_->qpos[3] = 1.0;
  d_->qpos[4] = 0.0;
  d_->qpos[5] = 0.0;
  d_->qpos[6] = 0.0;
  for (int i = 0; i < m_->nu; ++i) d_->ctrl[i] = 0.0;
  for (int i = 0; i < kNumJoints; ++i) {
    d_->qpos[qpos_idx_[i]] = static_cast<mjtNum>(meta_.default_jpos[i]);
  }
  mj_forward(m_, d_);
}

void MuJoCoBackend::compute_height_scan(std::array<float, kHeightScanDim>& out,
                                       std::array<bool, kHeightScanDim>* valid) const {
  const mjtNum* p_pos = d_->xpos + 3 * pelvis_id_;
  const mjtNum* q = d_->qpos + 3;
  const double yaw = std::atan2(2.0 * (q[0] * q[3] + q[1] * q[2]),
                                1.0 - 2.0 * (q[2] * q[2] + q[3] * q[3]));
  const double cy = std::cos(yaw);
  const double sy = std::sin(yaw);

  // Terrain group 0 only (excludes robot visual group 2 & collision group 3)
  static constexpr mjtByte kGeomGroup[6] = {1, 0, 0, 0, 0, 0};
  static constexpr mjtNum kRayDir[3] = {0.0, 0.0, -1.0};
  mjtNum ray_orig[3] = {0.0, 0.0, p_pos[2]};

  int idx = 0;
  for (int yi = 0; yi < 7; ++yi) {
    for (int xi = 0; xi < 9; ++xi) {
      ray_orig[0] = p_pos[0] + cy * kScanXs[xi] - sy * kScanYs[yi];
      ray_orig[1] = p_pos[1] + sy * kScanXs[xi] + cy * kScanYs[yi];
      int geomid = -1;
      const mjtNum dist = mj_ray(m_, d_, ray_orig, kRayDir, kGeomGroup, 1, -1, &geomid, nullptr);
      const bool hit = dist > 0.0 && dist < 3.5;
      if (valid) (*valid)[idx] = hit;
      double val = hit ? (0.72 - static_cast<double>(dist)) : -0.60;
      out[idx++] = static_cast<float>(std::clamp(val, -0.60, 0.50));
    }
  }
}

bool MuJoCoBackend::read_state(G1LowState& state_out,
                               std::array<float, kHeightScanDim>* scan_out) {
  const mjtNum* r = d_->xmat + 9 * pelvis_id_;
  // Projected gravity = R^T * [0, 0, -1] = [-R[2,0], -R[2,1], -R[2,2]]
  state_out.projected_gravity = {
      static_cast<float>(-r[6]),
      static_cast<float>(-r[7]),
      static_cast<float>(-r[8]),
  };
  state_out.imu_ang_vel = {
      static_cast<float>(d_->sensordata[imu_adr_ + 0]),
      static_cast<float>(d_->sensordata[imu_adr_ + 1]),
      static_cast<float>(d_->sensordata[imu_adr_ + 2]),
  };
  for (int i = 0; i < kNumJoints; ++i) {
    state_out.q[i] = static_cast<float>(d_->qpos[qpos_idx_[i]]);
    state_out.dq[i] = static_cast<float>(d_->qvel[qvel_idx_[i]]);
  }
  state_out.timestamp_us = static_cast<uint64_t>(std::llround(d_->time * 1e6));
  if (scan_out != nullptr) {
    compute_height_scan(*scan_out);
  }
  return true;
}

void MuJoCoBackend::set_motor_tau_ms(double tau_ms) {
  if (!std::isfinite(tau_ms) || tau_ms < 0 || tau_ms > 100)
    throw std::invalid_argument("Motor time constant must be in [0, 100] ms");
  motor_alpha_ = tau_ms == 0 ? 1.0 : -std::expm1(-1000.0 * m_->opt.timestep / tau_ms);
}

void MuJoCoBackend::write_command(const G1LowCmd& cmd) {
  write_command(cmd, nullptr);
}

void MuJoCoBackend::write_command(const G1LowCmd& cmd, ServoStress<kNumJoints>* stress) {
  saturated_joints_ = 0;
  peak_demand_ratio_ = 0;
  for (int i = 0; i < kNumJoints; ++i) {
    // The receiving servo uses *current* motor feedback, even under bus delay.
    const int dof = qvel_idx_[i];
    const double limit = limits_[i];
    const auto received = stress ? stress->apply(i, cmd.q_des[i], d_->qvel[dof], limit, cmd.estop_active)
                                 : ServoStress<kNumJoints>::Output{cmd.q_des[i], 0};
    // This external generalized load is outside the motor response and saturation.
    // Overwrite every step, including damping, so no stale load can persist.
    d_->qfrc_applied[dof] = received.passive_nm;
    const double tau = cmd.tau_ff[i] + cmd.kp[i] * (received.reference - d_->qpos[qpos_idx_[i]])
                                    + cmd.kd[i] * (cmd.dq_des[i] - d_->qvel[dof]);
    if (!std::isfinite(tau)) throw std::runtime_error("Non-finite motor torque");
    saturated_joints_ += std::abs(tau) > limit;
    peak_demand_ratio_ = std::max(peak_demand_ratio_, std::abs(tau) / limit);
    const double limited = std::clamp(tau, -limit, limit);
    // ctrl holds the previous applied torque and is cleared by reset().
    auto& applied = d_->ctrl[ctrl_idx_[i]];
    applied = drive_.apply(i, limited, d_->qvel[qvel_idx_[i]], limit, applied, motor_alpha_);
  }
}

void MuJoCoBackend::step_physics() {
  const double before = d_->time;
  mj_step(m_, d_);
  if (!(d_->time > before)) throw std::runtime_error("Unexpected MuJoCo time reset");
  // Refresh derived transforms and gyro so they describe the same tick as q and dq.
  mj_forward(m_, d_);
}

void MuJoCoBackend::write_pose(std::ostream& out) const {
  static_assert(std::endian::native == std::endian::little && std::is_same_v<mjtNum, double> &&
                sizeof(double) == 8 && std::numeric_limits<double>::is_iec559);
  if (m_->nq != 7 + kNumJoints) throw std::runtime_error("Unexpected qpos length");
  out.write(reinterpret_cast<const char*>(&d_->time), sizeof(double));
  out.write(reinterpret_cast<const char*>(d_->qpos), m_->nq * sizeof(double));
}

MuJoCoTelemetry MuJoCoBackend::read_telemetry() const {
  MuJoCoTelemetry tel{};
  tel.t = d_->time;
  const mjtNum* p = d_->xpos + 3 * pelvis_id_;
  tel.x = p[0];
  tel.y = p[1];
  tel.z_pelvis = p[2];
  const double z_l = d_->xpos[3 * la_id_ + 2] - kAnkleSoleOffset;
  const double z_r = d_->xpos[3 * ra_id_ + 2] - kAnkleSoleOffset;
  tel.z_stance = std::min(z_l, z_r);
  tel.trailing_ankle_x = std::min(d_->xpos[3 * la_id_], d_->xpos[3 * ra_id_]);
  tel.h_rel = tel.z_pelvis - tel.z_stance;

  const mjtNum* q = d_->qpos + 3;
  tel.yaw = std::atan2(2.0 * (q[0] * q[3] + q[1] * q[2]),
                       1.0 - 2.0 * (q[2] * q[2] + q[3] * q[3]));
  tel.vx_heading = std::cos(tel.yaw) * d_->qvel[0] + std::sin(tel.yaw) * d_->qvel[1];

  double pow_w = 0.0;
  for (int i = 0; i < kNumJoints; ++i) {
    pow_w += std::abs(d_->actuator_force[ctrl_idx_[i]] * d_->qvel[qvel_idx_[i]]);
  }
  tel.power_W = pow_w;

  const double u_z = -d_->xmat[9 * pelvis_id_ + 8];
  tel.survived = (tel.h_rel >= 0.27) && ((1.0 + u_z) <= 0.72) && (tel.z_stance >= -0.35);
  tel.fail_height = !(tel.h_rel >= 0.27);
  tel.fail_tilt = !((1.0 + u_z) <= 0.72);
  tel.fail_drop = !(tel.z_stance >= -0.35);
  tel.pelvis_tilt_deg = tilt_deg(d_, pelvis_id_);
  tel.torso_tilt_deg = tilt_deg(d_, torso_id_);
  tel.left_ankle_x = d_->xpos[3 * la_id_];
  tel.right_ankle_x = d_->xpos[3 * ra_id_];
  tel.left_sole_z = z_l;
  tel.right_sole_z = z_r;

  // All seven foot collision capsules in each G1 foot belong to the ankle
  // roll body. Use the current solver forces after mj_forward, excluding
  // self-contact, inactive contacts, and non-rigid/flex contact endpoints.
  FootLoads left, right;
  for (int i = 0; i < d_->ncon; ++i) {
    const auto& c = d_->contact[i];
    if (c.efc_address < 0 || c.geom[0] < 0 || c.geom[1] < 0) continue;
    const int body0 = m_->geom_bodyid[c.geom[0]];
    const int foot_slot = (body0 == la_id_ || body0 == ra_id_) ? 0 : 1;
    const int body = m_->geom_bodyid[c.geom[foot_slot]];
    const int terrain = c.geom[1 - foot_slot];
    if ((body != la_id_ && body != ra_id_) || m_->body_weldid[m_->geom_bodyid[terrain]] != 0) continue;

    mjtNum force[6]{};
    mj_contactForce(m_, d_, i, force);
    if (!(force[0] > 0)) continue;
    auto& loads = body == la_id_ ? left : right;
    // MuJoCo's normal points from geom[0] to geom[1]. Orient it toward the foot.
    const double sign = foot_slot == 1 ? 1.0 : -1.0;
    const double nx = sign * c.frame[0], nz = sign * c.frame[2];
    constexpr double dominant = std::numbers::sqrt2 / 2;
    if (nz > dominant) {
      const double fz = force[0] * nz;
      loads.fz += fz;
      loads.moment_x += c.pos[0] * fz;
    }
    // Specific to the three axis-aligned decks in build_deploy_scene("gap_28cm").
    // Exclude the outer front/back faces and lateral boundaries of this course.
    if (gap_decks_[0] >= 0 && gap_decks_[1] >= 0 && gap_decks_[2] >= 0) {
      if (m_->geom_type[terrain] == mjGEOM_PLANE && d_->geom_xpos[3 * terrain + 2] < -0.5)
        loads.pit = true;
      if ((nx > dominant && (terrain == gap_decks_[0] || terrain == gap_decks_[1])) ||
          (nx < -dominant && (terrain == gap_decks_[1] || terrain == gap_decks_[2])))
        loads.wall = true;
    }
  }
  tel.left_support = left.supported();
  tel.left_support_x = left.support_x();
  tel.left_support_fz = left.fz;
  tel.left_pit = left.pit;
  tel.left_wall = left.wall;
  tel.right_support = right.supported();
  tel.right_support_x = right.support_x();
  tel.right_support_fz = right.fz;
  tel.right_pit = right.pit;
  tel.right_wall = right.wall;
  return tel;
}

}  // namespace supermimic
