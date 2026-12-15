"""Check the evidence behind each interactive comparison without a browser."""

import json
import shutil
import subprocess

import pytest
from tools import harbor_view as view, harbor_confirm as confirm


def test_followup():
    summary = confirm.analyze()
    assert json.loads((view.OUT / "confirmation-summary.json").read_bytes()) == summary
    assert len(summary["per_seed"]) == 6 and summary["recency_offline"]["n"] == 48
    assert not confirm.prefer({"requests": [{"ack": [8, 14, 10, 3, 14]}]})
    assert not confirm.prefer({"requests": [{"ack": [10, 14, 4, 0, 10]}]})
    assert confirm.prefer({"requests": [{"ack": [8, 16, 8, 3, 16]}]})


def test_offline_view():
    raw = (view.OUT / "index.html").read_bytes()
    assert raw == view.render()
    assert b"fetch(" not in raw and b"__HARBOR__" not in raw


@pytest.mark.skipif(not shutil.which("node"), reason="Node.js required")
def test_filters_and_regressions():
    js = r"""
const assert=require("node:assert/strict"),vm=require("node:vm"),fs=require("node:fs");
const html=fs.readFileSync(process.argv[1],"utf8");
const ids=Object.fromEntries([...html.matchAll(/ id="([a-z]+)"/g)].map(m=>
 [m[1],{selectedIndex:0,checked:false,replaceChildren(...options){this.options=options}}]));
function Option(label,value){this.value=value;this.text=label}
const document={getElementById(id){assert.ok(ids[id]);return ids[id]}};
vm.runInNewContext(html.match(/<script>(.+?)<\/script>/s)[1],{document,Option});
assert.match(ids.summary.innerHTML,/28 → 27/);
assert.match(ids.rows.innerHTML,/gap248_offset100_v82_stress/);
ids.example.onclick();
assert.match(ids.counter.innerHTML,/新增跌倒 2/);
assert.match(ids.rows.innerHTML,/gap219_offset-103_v81_stress/);
let n=0;
for(const branch of [0,1]){
 ids.branch.selectedIndex=branch;ids.branch.onchange();
 for(const p of ids.panel.options){
  ids.panel.value=p.value;
  for(const a of ids.method.options){
   ids.method.value=a.value;
   for(const state of [false,true]){
    ids.changes.checked=state;ids.changes.onchange();n++;
    assert.doesNotMatch(ids.rows.innerHTML+ids.summary.innerHTML,/undefined|NaN|null/);
    if(!state)assert.equal(ids.rows.innerHTML.match(/<tr>/g).length,+p.text.split(" · ")[1]);
   }
  }
 }
}
assert.equal(n,58);
"""
    subprocess.run(
        ["node", "-e", js, str(view.OUT / "index.html")], check=True, timeout=15
    )


def test_bound_misses():
    import xml.etree.ElementTree as et
    from tools import harbor_chart as chart

    svg = (view.OUT / "misses.svg").read_bytes()
    assert svg == chart.render()
    text = "".join(et.fromstring(svg).itertext())
    assert text.count("保留原动作") == 2 and text.count("切换后丢失通过") == 1
