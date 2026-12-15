"""Extend only CMake's isolated generated runner. Never edit the parent source."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.pact_rt.overlay import change  # noqa: E402


def patch(out):
    def edit(name, *pairs):
        f = out / name
        data = f.read_text()
        for src, dst in pairs:
            data = change(data, src, dst)
        f.write_bytes(data.encode())

    edit(
        "mujoco_backend.hpp",
        (
            "  void write_pose(std::ostream& out) const;",
            """
  void write_pose(std::ostream& out) const;
  std::vector<double> audit_integration() const {
    std::vector<double> v(mj_stateSize(m_,mjSTATE_INTEGRATION));
    mj_getState(m_,d_,v.data(),mjSTATE_INTEGRATION);
    return v;
  }""",
        ),
    )
    edit(
        "control.hpp",
        (
            "using Runner = supermimic::OnnxPolicyRunner;",
            "using Runner = split_sil::PrefixRunner;",
        ),
        (
            "    void begin_tick(int k) {",
            """
    std::ofstream& split_log() {
        if(live_ || worker_.joinable())throw std::logic_error("Live worker");
        return log_;
    }
    void begin_tick(int k) {""",
        ),
    )
    edit(
        "guarded.hpp",
        (
            "e.plan.stage || !planner.adopt(job->planner))log.planDrop=4;",
            """e.plan.stage)log.planDrop=4;
        else if(split_sil::withhold(tick,sent_))log.planDrop=5;
        else if(!planner.adopt(job->planner))log.planDrop=4;""",
        ),
    )
    edit(
        "main.cpp",
        (
            "OnnxPolicyRunner runner(argv[2], 1);",
            "split_sil::PrefixRunner runner(argv[2], 1);",
        ),
        (
            '#include "control.hpp"',
            '#include "branch.hpp"\n#include "prefix_runner.hpp"\n#include "control.hpp"',
        ),
        (
            "  for (int k = 0; k < steps; ++k) {\n    ctrl.begin_tick(k);",
            """
  const char* split_mode = std::getenv("G1_HARBOR_FORK");
  std::ofstream audit;
  if(split_mode && (opt.async || !opt.trace.empty() || opt.response!="hexpire@8" ||
                    opt.seed!=966326 || steps!=3500 || !waits.empty()))
    throw std::invalid_argument("Unsupported split configuration");
  for (int k = 0; k < steps; ++k) {
    if (split_mode && k==split_sil::edge) {
      runner.quiesce();
      split_sil::split(split_mode, std::filesystem::path(argv[9]).parent_path(), audit,
         {{csv,argv[9]},{ctrl.split_log(),opt.diagnostics},{poses,opt.pose_log},
          {servo_report,opt.servo_report},{drive_report,opt.drive_report}});
      runner.resume();
    }
    const auto before = audit.is_open()?plant.audit_integration():std::vector<double>{};
    ctrl.begin_tick(k);""",
        ),
        (
            "    plant.step_physics();",
            r"""    plant.step_physics();
    if (audit.is_open()) {
      audit << k << ',' << split_sil::split_tasks << ',' << runner.replies() << ',' << split_sil::shadow << ',' << (split_sil::suppressed && k==split_sil::edge)
            << ',' << before.size() << ',' << now << ',' << state.timestamp_us << ',' << scan.stamp
            << ',' << ctrl.action_source_us() << ',' << rx.seq << ',' << rx.sent_us << ',' << rx.source_us
            << ',' << out.policy_seq << ',' << applied.policy_seq
            << ',' << split_sil::state(before)
            << ',' << split_sil::fields(now,state.timestamp_us,state.q,state.dq,state.projected_gravity,
                 state.imu_ang_vel,scan.grid,scan.stamp,cmd.vx,cmd.vy,cmd.wz,cmd.h_pelvis)
            << ',' << split_sil::fields(ctrl.last_action())
            << ',' << split_sil::command(out) << ',' << split_sil::command(rx.cmd)
            << ',' << split_sil::command(applied) << ',' << split_sil::state(plant.audit_integration()) << '\n';
    }""",
        ),
        (
            "  ctrl.stop_policy_thread();",
            """  if (split_mode && (!audit.is_open() || split_sil::shadow!=split_sil::suppressed))
    throw std::runtime_error("Branch not reached");
  if(audit.is_open())audit.close();
  ctrl.stop_policy_thread();""",
        ),
    )


if __name__ == "__main__":
    patch(Path(sys.argv[1]))
