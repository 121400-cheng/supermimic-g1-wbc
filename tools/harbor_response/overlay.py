"""Generate the instrumented backend in the CMake tree, never in deployment."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.harbor_next.overlay import substitute  # noqa: E402


def generate(out):
    header = out / "mujoco_backend.hpp"
    s = substitute(
        header.read_text(),
        "  void step_physics() override;",
        """  void step_physics() override;
  mjData* tap_data() {return d_;}
  const mjModel* tap_model() const {return m_;}""",
    )
    header.write_bytes(s.encode())
    s = (ROOT / "cpp_deploy/src/mujoco_backend.cpp").read_text()
    s = substitute(
        s,
        '#include "mujoco_backend.hpp"',
        '#include "mujoco_backend.hpp"\n#include "tap.hpp"',
    )
    site = "    applied = drive_.apply(i, limited, d_->qvel[qvel_idx_[i]], limit, applied, motor_alpha_);"
    s = substitute(
        s,
        site,
        "    const double prior=applied;\n"
        + site
        + """
    response::joints[i]={cmd.q_des[i],cmd.dq_des[i],cmd.kp[i],cmd.kd[i],cmd.tau_ff[i],cmd.tau_total[i],
        d_->qpos[qpos_idx_[i]],d_->qvel[dof],received.reference,received.passive_nm,
        tau,limit,limited,prior,drive_.last().filtered,applied,double(dof),double(ctrl_idx_[i])};""",
    )
    (out / "backend.cpp").write_bytes(s.encode())
    f = out / "main.cpp"
    s = substitute(
        f.read_text(),
        '#include "branch.hpp"',
        '#include "branch.hpp"\n#include "tap.hpp"',
    )
    s = substitute(
        s,
        "  std::ofstream audit;",
        """  std::ofstream audit;
  if(!split_mode || (opt.seed!=966326 && opt.seed!=983211))
    throw std::logic_error("Unapproved SIL condition");
  response::Tape tape;
  const auto origin_pid=::getpid();""",
    )
    s = substitute(
        s,
        "      runner.resume();",
        """      runner.resume();
      tape.begin(std::filesystem::path(argv[9]).parent_path(),::getpid()!=origin_pid,opt.seed);""",
    )
    s = substitute(
        s,
        "    ctrl.begin_tick(k);",
        """    if(tape.remote && k>=tape.start+response::width) break;
    ctrl.begin_tick(k);""",
    )
    s = substitute(
        s,
        "    plant.step_physics();",
        """    tape.prepare(k,plant.tap_model(),plant.tap_data(),rx.seq,rx.sent_us,rx.source_us,applied.policy_seq,applied.estop_active);
    if(tape.remote && k>=tape.start) tape.exchange(plant.tap_model(),plant.tap_data());
    else plant.step_physics();
    tape.finish(k,plant.tap_data());""",
    )
    f.write_bytes(s.encode())


if __name__ == "__main__":
    generate(Path(sys.argv[1]))
