"""Render the complete held-out sweep comparison and two fixed-time telemetry excerpts."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from tools.fit_anchor_g1 import JOINTS, read
from tools.predict_servo import predict_one
from tools.stairs import sha

CN = dict(zip(JOINTS, ("髋俯仰","髋横滚","髋偏航","膝","踝俯仰","踝横滚")))
MODELS = {"physics": ("物理模型","#C25426","s"),
          "actuator_v2": ("纯网络 V2","#137F7A","o"),
          "residual_v2": ("残差模型 V2","#614EB3","^")}


def draw(font, dest):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager as fm

    fm.fontManager.addfont(str(font))
    plt.rcParams.update({"font.family":fm.FontProperties(fname=font).get_name(),
                         "font.size":11,"axes.unicode_minus":False,"axes.spines.top":False,
                         "axes.spines.right":False,"axes.spines.left":False,"axes.edgecolor":"#cbd2dc",
                         "axes.labelcolor":"#344865","xtick.color":"#506175","ytick.color":"#283d54",
                         "text.color":"#102942","xtick.major.size":0,"ytick.major.size":0})
    root = Path("review/g1-servo-transfer")
    report = json.loads((root/"summary.json").read_bytes())
    if sha(root/"scores.csv")!=report["scores_sha256"]:
        raise ValueError("Changed scores")
    rows = list(csv.DictReader((root/"scores.csv").read_text().splitlines()))
    rows.sort(key=lambda r: (r["wave"]!="sine-sweep",JOINTS.index(r["joint"]),r["file"]))
    fig = plt.figure(figsize=(14,8.7),facecolor="white")
    fig.text(.04,.932,"右腿六关节  /  台架实测与模型预测",fontsize=21,fontweight="bold")
    fig.text(.041,.89,"NVIDIA Anchor-Lab    ·    姿态 C，12 条独立留出记录    ·    第一秒校正位置偏差，余下整段计分",color="#475d74")
    ax = fig.add_axes([.145,.185,.32,.59])
    ax.set_axisbelow(True)
    ax.grid(axis="x",color="#e2e7ee")
    ypos = np.arange(len(rows),dtype=float)
    ypos[7:]+=.5
    for i,(key,(name,col,sym)) in enumerate(MODELS.items()):
        vals = [float(r[key]) for r in rows]
        ax.scatter(vals,ypos+(i-1)*.20,s=42,c=col,marker=sym,label=name,edgecolors="white",linewidth=.5)
    ax.axhline(6.75,color="#cbd2dc",lw=.9)
    labels = [CN[r["joint"]] for r in rows]
    labels[0]+=" ①"
    labels[1]+=" ②"
    ax.set_yticks(ypos,labels)
    ax.set_ylim(13.1,-.6)
    ax.set_xlim(0,.052)
    ax.set_xticks(np.arange(6)*.01)
    ax.set_xlabel("位置 RMSE  ·  源字段单位，越低越好",labelpad=10)
    ax.legend(loc="lower left",bbox_to_anchor=(-.06,1.035),ncols=3,frameon=False,handletextpad=.25,
              borderaxespad=0,columnspacing=1.1,fontsize=10.5)
    fig.text(.043,.605,"正弦扫频",rotation=90,ha="center",va="center",color="#365979",fontsize=12)
    fig.text(.043,.302,"Chirp",rotation=90,ha="center",va="center",color="#365979",fontsize=12)
    fig.text(.54,.815,"记录中点前后各 1.5 秒",fontsize=13,fontweight="bold")
    fig.text(.815,.815,"黑线为台架实测位置",color="#33465c")
    for y,field,wave in ((.51, "right_hip_pitch","sine-sweep"),(.165,"right_knee","chirp")):
        row = next(r for r in rows if r["joint"]==field and r["wave"]==wave)
        path = Path("runs/g1_external/servo_transfer")/row["file"]
        if sha(path) not in {s["sha256"] for s in report["trials"]}:
            raise ValueError("Unexpected trial")
        _,t,x = read(path)
        u,q = x[:,JOINTS.index(field),0],x[:,JOINTS.index(field),1]
        out = predict_one(Path("runs/g1_sysid"),field,t,u,q[t<1_000_000_000])
        seconds = out["relative_ns"]/1e9
        mid = round(t[-1]/2e9,1)
        use = abs(seconds-mid)<=1.5
        r = fig.add_axes([.545,y,.413,.212])
        actual = q[t>=1e9]
        r.plot(seconds[use],actual[use],lw=2.2,c="#142335")
        for key,(_,col,_) in MODELS.items():
            if not np.isclose(np.mean((out[key]-actual)**2)**.5,float(row[key]),rtol=0,atol=1e-10):
                raise ValueError("Changed prediction")
            r.plot(seconds[use],out[key][use],lw=1.5,c=col)
        r.set_title(("髋俯仰 ①  ·  正弦扫频" if wave=="sine-sweep" else "膝  ·  Chirp"),loc="left",fontsize=11,pad=8)
        r.set_xlim(mid-1.5,mid+1.5)
        r.grid(axis="y",color="#e2e7ee")
        r.set_ylabel("位置",labelpad=8)
        if wave=="chirp":
            r.set_xlabel("采集时间（秒）",labelpad=6)
    fig.text(.04,.036,"髋俯仰两条记录均标为正弦扫频。台架模型预测闭环关节位置，不能据此推断负重行走通过率。",color="#576b80",fontsize=10)
    fig.savefig(dest,dpi=140)
    plt.close(fig)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--font",type=Path,default=Path("C:/Windows/Fonts/msyh.ttc"))
    p.add_argument("--out",type=Path,default=Path("review/g1-servo-transfer/comparison.png"))
    a = p.parse_args()
    draw(a.font,a.out)
