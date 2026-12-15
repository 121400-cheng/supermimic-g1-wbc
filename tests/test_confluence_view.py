"""Coverage, paired alignment and browser-free interaction tests for the offline view."""

import hashlib
import json
import re
import shutil
import subprocess

import pytest

from tools import confluence_view as view


def test_offline_matrix():
    src = (view.REPORT / "sweep.json").read_bytes()
    doc = json.loads(src)
    raw = (view.REPORT / "index.html").read_bytes()
    text = raw.decode()
    assert view.render() == raw
    assert "fetch(" not in text and "__SWEEP__" not in text
    assert not re.search(r"<(?:img|script|link) [^>]*(?:src|href)=", text)
    payload = json.loads(
        re.search('<script type="application/json" id="records">(.*?)</script>', text)[
            1
        ]
    )
    assert payload["sha256"] == hashlib.sha256(src).hexdigest()
    assert payload["groups"] == view.matrix(doc)
    for g in payload["groups"]:
        for arm, r in g["items"].items():
            srcrow = next(
                row
                for row in doc["rows"]
                if row["case"] == g["name"] and row["actor"] == arm + "_" + g["policy"]
            )
            assert r["lead"] == srcrow["requests"][0]["lead"] == int(arm[3])
            assert (
                r["post"] == srcrow["post"]
                and r["support"] == srcrow["preview"]["alternatesupport"]
            )
    a, b = payload["groups"][:2]
    assert (a["width"], b["width"]) == (246, 250) and a["ack"] == b["ack"]
    assert a["items"]["cfL6"]["fall"] and b["items"]["cfL6"]["passed"]
    assert a["items"]["cfL0"]["passed"] and b["items"]["cfL0"]["fall"]


@pytest.mark.parametrize("problem", ["seed", "lead", "clock", "ack", "duplicate"])
def test_refuse_corrupt_matrix(problem):
    doc = json.loads((view.REPORT / "sweep.json").read_bytes())
    r = doc["rows"][0]
    if problem == "lead":
        r["requests"][0]["lead"] += 1
    elif problem == "seed":
        r["actor"] = r["actor"][:-2] + "s0"
    elif problem == "ack":
        r["requests"][0]["ack"][0] += 2
    elif problem == "clock":
        r["events"][0]["age"] = 12
    else:
        doc["rows"][1] = r
    with pytest.raises(ValueError):
        view.matrix(doc)


@pytest.mark.skipif(not shutil.which("node"), reason="Optional Node.js runtime")
def test_all_controls():
    # The script is executed verbatim against the committed embedded records.
    shim = r"""
const assert=require("node:assert/strict"),fs=require("node:fs"),vm=require("node:vm");
const html=fs.readFileSync(process.argv[1],"utf8");
const elem=()=>({children:[],attrs:{},append(x){this.children.push(x)},setAttribute(k,v){this.attrs[k]=v},toggleAttribute(k,v){this.attrs[k]=v}});
const byId=Object.fromEntries([...html.matchAll(/ id="([a-z]+)"/g)].map(m=>[m[1],elem()]));
const doc={getElementById(id){assert.ok(byId[id],id);return byId[id]},createElement:elem};
byId.records.textContent=html.match(/id="records">(.+?)<\/script>/s)[1];
vm.runInNewContext(html.match(/<script>(.+?)<\/script>/s)[1],{document:doc});
const buttons=byId.matrix.children.flatMap(c=>c.children[0].children.filter(b=>b.onclick));
assert.equal(buttons.length,70);
const data=JSON.parse(byId.records.textContent);
for(let i=0;i<70;i++){
    const btn=buttons[i],group=data.groups[Math.floor(i/14)];
    const receiver=i%14<7?"L":"R";
    const r=group.items["cf"+receiver+(i%7)];
    btn.onclick();
    assert.equal(buttons.filter(b=>b.attrs["aria-pressed"]==="true").length,1);
    assert.equal(btn.attrs["aria-pressed"],"true");
    assert.ok(byId.case.textContent.includes(group.width+" mm"));
    assert.ok(byId.selected.textContent.includes(r.lead+" ms"));
    assert.equal(byId.support.textContent,(100*r.support).toFixed(2)+"%");
    for(const [id,duration] of [["early",200],["late",800]]){
        byId[id].onclick();
        assert.equal(byId[id].attrs["aria-pressed"],"true");
        const body=byId.outcomes.innerHTML;
        assert.ok(!/undefined|NaN|null/.test(body));
        assert.ok(body.includes("<td>"+r.post[duration].impulse[0].toFixed(2)+"</td>"));
        assert.ok(body.includes("<td>"+r.post[duration].tilt.toFixed(2)+"</td>"));
    }
}
"""
    subprocess.run(
        ["node", "-e", shim, str(view.REPORT / "index.html")], check=True, timeout=25
    )
