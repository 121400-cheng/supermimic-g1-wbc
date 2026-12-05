#include "mujoco_backend.hpp"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <sstream>
#include <stdexcept>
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
}  // namespace

G1ModelMeta MuJoCoBackend::load_meta_file(const std::string& path) {
  std::ifstream fin(path);
  if (!fin) {
    throw std::runtime_error("Cannot open G1 metadata file: " + path);
  }
  G1ModelMeta meta{};
  std::string line;
  auto parse_csv_str = [](const std::string& s) {
    std::vector<std::string> out;
    std::stringstream ss(s);
    std::string tok;
    while (std::getline(ss, tok, ',')) {
      while (!tok.empty() && (tok.front() == ' ' || tok.front() == '\r')) tok.erase(tok.begin());
      while (!tok.empty() && (tok.back() == ' ' || tok.back() == '\r')) tok.pop_back();
      if (!tok.empty()) out.push_back(tok);
    }
    return out;
  };
  while (std::getline(fin, line)) {
    const auto eq = line.find('=');
    if (eq == std::string::npos) continue;
    const std::string key = line.substr(0, eq);
    const std::string val = line.substr(eq + 1);
    const auto toks = parse_csv_str(val);
    if (toks.size() != kNumJoints) continue;
    if (key == "joint_names") {
      for (int i = 0; i < kNumJoints; ++i) meta.joint_names[i] = toks[i];
    } else if (key == "default_joint_pos") {
      for (int i = 0; i < kNumJoints; ++i) meta.default_jpos[i] = std::stof(toks[i]);
    } else if (key == "action_scale") {
      for (int i = 0; i < kNumJoints; ++i) meta.action_scale[i] = std::stof(toks[i]);
    }
  }
  return meta;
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
  m_->opt.timestep = 0.002;
  d_ = mj_makeData(m_);

  std::unordered_map<std::string, int> act_map;
  for (int i = 0; i < m_->nu; ++i) {
    const char* nm = mj_id2name(m_, mjOBJ_ACTUATOR, i);
    if (nm) act_map[strip_prefix(nm)] = i;
  }
  std::unordered_map<std::string, int> jnt_map;
  for (int i = 1; i < m_->njnt; ++i) {
    const char* nm = mj_id2name(m_, mjOBJ_JOINT, i);
    if (nm) jnt_map[strip_prefix(nm)] = i;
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
  }

  pelvis_id_ = mj_name2id(m_, mjOBJ_BODY, "robot/pelvis");
  la_id_ = mj_name2id(m_, mjOBJ_BODY, "robot/left_ankle_roll_link");
  ra_id_ = mj_name2id(m_, mjOBJ_BODY, "robot/right_ankle_roll_link");
  const int imu_sid = mj_name2id(m_, mjOBJ_SENSOR, "robot/imu_ang_vel");
  if (pelvis_id_ < 0 || la_id_ < 0 || ra_id_ < 0 || imu_sid < 0) {
    throw std::runtime_error("Missing required G1 bodies or IMU sensor in MuJoCo model");
  }
  imu_adr_ = m_->sensor_adr[imu_sid];
  reset();
}

MuJoCoBackend::~MuJoCoBackend() {
  if (d_) mj_deleteData(d_);
  if (m_) mj_deleteModel(m_);
}

void MuJoCoBackend::reset() {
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
    d_->ctrl[ctrl_idx_[i]] = static_cast<mjtNum>(meta_.default_jpos[i]);
  }
  mj_forward(m_, d_);
}

void MuJoCoBackend::compute_height_scan(std::array<float, kHeightScanDim>& out) const {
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
      double val = (dist > 0.0 && dist < 3.5) ? (0.72 - static_cast<double>(dist)) : -0.60;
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
  state_out.timestamp_us = static_cast<uint64_t>(d_->time * 1e6);
  if (scan_out != nullptr) {
    compute_height_scan(*scan_out);
  }
  return true;
}

void MuJoCoBackend::write_position_targets(const std::array<float, kNumJoints>& q_des) {
  for (int i = 0; i < kNumJoints; ++i) {
    const int ci = ctrl_idx_[i];
    const mjtNum lo = m_->actuator_ctrlrange[2 * ci + 0];
    const mjtNum hi = m_->actuator_ctrlrange[2 * ci + 1];
    d_->ctrl[ci] = std::clamp(static_cast<mjtNum>(q_des[i]), lo, hi);
  }
}

void MuJoCoBackend::write_command(const G1LowCmd& cmd) {
  write_position_targets(cmd.q_des);
}

void MuJoCoBackend::step_physics() {
  mj_step(m_, d_);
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
  return tel;
}

}  // namespace supermimic
