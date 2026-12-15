"""Isolated solver, data-age guards and write-path timing experiment."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.confluence_parallel.overlay import build  # noqa: E402
from tools.pact_rt.overlay import change  # noqa: E402


def generate(out):
    build(out)

    def patch(name, *edits):
        path = out / name
        code = path.read_text()
        for before, after in edits:
            code = change(code, before, after)
        path.write_bytes(code.encode())

    # A single factorization is already shared. For repeated RHSs, form
    # M_eff^-1 once and validate it against the unfactored mass matrix.
    patch(
        "contact.hpp",
        ("namespace pact {", '#include "../harbor_rt/timing.hpp"\nnamespace pact {'),
        (
            "std::array<double,N*N> mass{};",
            """std::array<double,N*N> mass{}, inverse{};
    bool dense{};
    bool checkedInverse(const std::array<double,N*N>& original) noexcept {
        Joint unit{};
        for(int j=0;j<N;++j){
            unit[j]=1.;
            Joint col{},test{};
            mju_cholSolve(col.data(),mass.data(),unit.data(),N);
            mju_mulMatVec(test.data(),original.data(),col.data(),N,N);
            for(int i=0;i<N;++i){
                if(!(std::abs(test[i]-unit[i])<=1.e-10))return false;
                inverse[i*N+j]=col[i];
            }
            unit[j]=0.;
        }
        return true;
    }""",
        ),
        ("if(!(weight>0.)", "const auto original=mass;\n        if(!(weight>0.)"),
        (
            "stance=6+6*(1-side);",
            """dense=harbor_time::optimized && checkedInverse(original);
        stance=6+6*(1-side);""",
        ),
        (
            "mju_cholSolve(dv.data(),mass.data(),force.data(),N);",
            """if(dense)mju_mulMatVec(dv.data(),inverse.data(),force.data(),N,N);
            else mju_cholSolve(dv.data(),mass.data(),force.data(),N);""",
        ),
    )
    patch(
        "anchor_plan.hpp",
        (
            "accord_timing::Memo memo;",
            "harbor_time::LocalPaths<Response> paths;accord_timing::Memo memo;",
        ),
        (
            "        const Response motor(q[3],bus,rise,path);\n        if(!motor.valid())return;\n        ++tr.tested;",
            """        const auto& motor=paths.get(q[3],bus,rise,path);
        if(!motor.valid())return;
        ++tr.tested;""",
        ),
    )
    patch(
        "guarded.hpp",
        (
            "struct PlanJob {",
            """struct PlanJob {
    harbor_time::Tag tag{};
    bool fast{};
    std::int64_t cpuNs{};
    harbor_time::Clock::time_point began{},ended{};""",
        ),
        (
            "const auto start=Clock::now();",
            """const auto start=began=Clock::now();
        const auto cpu=harbor_time::cpu();
        harbor_time::optimized=fast;""",
        ),
        (
            "micros=std::chrono::duration<double,std::micro>(Clock::now()-start).count();",
            """cpuNs=harbor_time::cpu()-cpu;
        ended=Clock::now();
        micros=std::chrono::duration<double,std::micro>(ended-start).count();""",
        ),
        (
            "struct DispatchLog {",
            """struct DispatchLog {
    std::int64_t queueNs{},primaryCpuNs{},readNs{},altCpuNs{};
    int orphanReleased{},stalePrimary{},refusedAlt{};""",
        ),
        (
            "class Dispatch {",
            """class Dispatch {
    std::uint64_t generation_{};
    harbor_time::Tag expectedTag_{};
    const harbor_time::Settings settings_;
    static void probe(const PlanJob& snapshot,const char* output) {
        std::ofstream file(output,std::ios::app);
        if(!file)std::abort();
        // Synchronous, fixed-clock only. The exact same job enters both paths.
        // Warmups are included and labelled -1. ABBA ordering for retained runs.
        for(int repeat=-1;repeat<12;++repeat)for(int i=0;i<2;++i){
            auto copy=snapshot;
            copy.fast=bool(i^(repeat&1));
            copy.solve();
            file<<copy.tag.generation<<' '<<copy.tag.sent<<' '<<copy.tag.alternate<<' '
                <<repeat<<' '<<copy.fast<<' '<<copy.audit.signature<<' '
                <<copy.cpuNs<<' '<<harbor_time::ns(copy.ended-copy.began)<<' '
                <<copy.result.stage<<' '<<copy.result.rejected<<' '<<copy.trace.variant<<' '
                <<copy.trace.tested<<' '<<copy.trace.projected<<' '<<copy.trace.installSolves<<' '
                <<copy.trace.maxResidual<<'\\n';
        }
        file.close();
        if(!file)std::abort();
    }""",
        ),
        (
            "strategy(confluence::mode(s))",
            "settings_(async(s)),strategy(confluence::mode(s))",
        ),
        (
            "secondary_.release();orphan_=false;",
            "secondary_.release();orphan_=false;log.orphanReleased=1;",
        ),
        (
            "job.strategy=strategy;",
            """job.strategy=strategy;
            job.fast=settings_.fast;
            job.tag=expectedTag_={++generation_,tick,false};
            if(settings_.mode=="prior")--job.tag.generation;""",
        ),
        (
            "secondary_.post(live);",
            """alt->tag={generation_,tick,true};
                if(settings_.mode=="stale")--alt->tag.generation;
                if(settings_.probe)probe(*alt,settings_.probe);
                secondary_.post(live);""",
        ),
        (
            "box_.post(live);",
            """if(settings_.probe)probe(job,settings_.probe);
            box_.post(live);""",
        ),
        (
            "const auto* job=box_.read();",
            """// Take the optional publication snapshot before the primary.
        // No result published after the primary poll enters this comparison.
        const auto* arrived=racing_ ? secondary_.read():nullptr;
        const auto fence=PlanJob::Clock::now();
        const auto* job=box_.read();""",
        ),
        (
            "const auto* alt=racing_ ? secondary_.read():nullptr;",
            """const bool valid=primary->tag==expectedTag_;
        log.stalePrimary=!valid;
        if(live){
            log.queueNs=harbor_time::ns(primary->began-start_);
            log.primaryCpuNs=primary->cpuNs;
            log.readNs=harbor_time::ns(PlanJob::Clock::now()-primary->ended);
            if(arrived)log.altCpuNs=arrived->cpuNs;
        }
        const auto* alt=arrived && harbor_time::pair(expectedTag_,primary->tag,arrived->tag,
            settings_.mode=="edge"?fence+std::chrono::nanoseconds(1):arrived->ended,
            fence,primary->result.stage && !primary->result.rejected &&
            primary->audit.signature==arrived->audit.signature)?arrived:nullptr;
        log.refusedAlt=arrived && !alt;""",
        ),
        (
            "e.plan.stage || !planner.adopt(job->planner))log.planDrop=4;",
            """e.plan.stage)log.planDrop=4;
        else if(live && (log.wallMs=std::chrono::duration<double,std::milli>(
            PlanJob::Clock::now()-start_).count())>10.)log.planDrop=2;
        else if(!planner.adopt(job->planner))log.planDrop=4;""",
        ),
        (
            "if(cancelled_)log.planDrop=1;",
            """if(cancelled_ || !valid)log.planDrop=1;""",
        ),
        (
            "const double wall=live?",
            'const double wall=settings_.mode=="expired"?10.001:live?',
        ),
        ("if(alt)secondary_.release();", "if(arrived)secondary_.release();"),
    )
    patch(
        "main.cpp",
        ("opt.fallback, opt.diagnostics);", "opt.fallback, opt.diagnostics, steps);"),
    )
    patch(
        "control.hpp",
        (
            ",raced,ready,",
            ",queueNs,primaryCpuNs,readNs,altCpuNs,orphanReleased,stalePrimary,refusedAlt,raced,ready,",
        ),
        (
            " << e.raced",
            " << e.queueNs << ',' << e.primaryCpuNs << ',' << e.readNs << ',' << e.altCpuNs << ',' << e.orphanReleased << ',' << e.stalePrimary << ',' << e.refusedAlt << ',' << e.raced",
        ),
        ("std::ofstream log_;", "std::ofstream log_;\n    harbor_time::Tape tape_;"),
        (
            "std::string fallback, std::string path)",
            "std::string fallback, std::string path, int steps)",
        ),
        (
            "path_(path), live_",
            'tape_(log_,steps,harbor_time::Settings(timing=="live").fast),path_(path), live_',
        ),
        ("log_.close();", "tape_.flush(tick_);\n        log_.close();"),
        ("finished{}, write{};", "finished{}, write{},cpuBegin{},cpuElapsed{};"),
        (
            "stamps_.at(k).begin = ns();",
            "stamps_.at(k).begin = ns(); stamps_.at(k).cpuBegin=harbor_time::cpu();",
        ),
        (
            "if (live_) stamps_.at(tick_-1).write = ns();",
            """if(live_){
            auto& s=stamps_.at(tick_-1);
            s.write=ns();
            s.cpuElapsed=harbor_time::cpu()-s.cpuBegin;
        }""",
        ),
        ("finished,write\\n", "finished,write,cpu\\n"),
        (" << t.write << ", " << t.write << ',' << t.cpuElapsed << "),
    )
    f = out / "control.hpp"
    pre, post = f.read_text().split("    void mark(")
    f.write_bytes((pre + "    void mark(" + post.replace("log_", "tape_")).encode())


if __name__ == "__main__":
    generate(Path(sys.argv[1]))
