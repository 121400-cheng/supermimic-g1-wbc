"""Verify the published viewer with no simulator or browser dependency."""

import json
import shutil
import subprocess

import pytest

from tools.harbor_edge import view


def page():
    html = view.build()
    assert html == (view.OUT / "index.html").read_bytes()
    data, script = (
        html.decode()
        .split('<script id="archive" type="application/json">')[1]
        .split("</script>\n<script>\n")
    )
    return json.loads(data), script.split("</script>")[0]


def test_static_view_matches_four_windows():
    data, _ = page()
    assert not data["window_parity"]
    assert len(data["windows"]) == 4
    assert sum(w["extra"] for w in data["windows"]) == 1
    assert sum(w["matched_over"] for w in data["windows"]) == 1
    assert sum(w["closed_over"] for w in data["windows"]) == 21
    assert len(data["probes"]) == 7
    html = view.build().decode()
    assert "default-src 'none'" in html and "https://" not in html
    assert "__EDGE_DATA__" not in html


@pytest.mark.skipif(not shutil.which("node"), reason="Optional offline UI runtime")
def test_first_selection_controls_and_false_alarm():
    data, script = page()
    stub = """
    const assert = require('node:assert/strict');
    const elements = {};
    function element() {
      return { children: [], appendChild(e){this.children.push(e)}, setAttribute(k,v){this[k]=v} };
    }
    const document = {
      createElement:element,
      getElementById: id=>elements[id]??=element()
    };
    document.getElementById('archive').textContent=JSON.stringify(INPUT);
    """
    checks = r"""
    assert.equal(el('tabs').children.length,4);
    assert.match(el('clock').textContent,/4442 → 4444/);
    assert.match(el('loads').innerHTML,/63.4819/);
    assert.match(el('probes').innerHTML,/屏蔽/);
    assert.equal(el('flag').textContent,'预警命中');
    assert.match(el('verdict').textContent,/未通过/);
    for(const button of el('tabs').children){
      button.onclick();
      assert.equal(button['aria-pressed'],'true');
      el('peak').onclick();
      assert.equal(current.rows[el('step').value].matched_rad_s,current.matched_peak);
      el('step').oninput({target:{value:'39'}});
      assert.match(el('clock').textContent,/40 \/ 40/);
      assert.doesNotMatch(el('plot').innerHTML,/NaN|Infinity/);
    }
    select(windows.find(w=>w.pair==='267-half'&&w.side==='normal'));
    el('alert').onclick();
    assert.equal(el('flag').textContent,'预警误报');
    assert.match(el('clock').textContent,/4468/);
    """
    subprocess.run(
        ["node", "-"],
        input=(stub.replace("INPUT", json.dumps(data)) + script + checks).encode(),
        check=True,
        timeout=15,
    )
