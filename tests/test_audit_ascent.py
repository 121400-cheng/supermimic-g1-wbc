import pytest

from tools.audit_ascent import comparison_data, paired
from tools.eval_ascent import matrix


def evidence():
    return {c["case"]: dict(c, passed=False, fall=True, max_lateral_m=.25, actor="control")
            for c in matrix()}


def test_contrast_tracks_tradeoffs_not_just_net():
    control = evidence()
    a, b = list(control)[:2]
    control[a].update(passed=True, fall=False)
    support = {key:dict(value) for key, value in reversed(list(control.items()))}
    support[a].update(passed=False, fall=True)
    support[b].update(passed=True, fall=False)
    delta = paired(control, support)
    assert delta["stairs"]["delta"] == 0
    assert delta["stairs"]["gained"] == [b]
    assert delta["stairs"]["lost"] == delta["stairs"]["new_falls"] == [a]
    assert delta["stairs_5cm_16ms"]["delta"] == 1
    support.pop(b)
    with pytest.raises(ValueError, match="complete"):
        paired(control, support)


def test_offline_report_requires_full_coverage():
    rows = list(evidence().values())
    st = dict(both_first=0,passed=0,fall=32,mean_max_lateral_m=.25)
    stats = {"control": dict(stairs=st,flat=dict(passed=0),gap=dict(passed=0,clean_pass=0))}
    data = comparison_data(dict(stats=stats),rows)
    assert data["control"]["trials"]["8/16/98/47"] == [1, .25]
    assert data["control"]["stats"][3] == 25
    with pytest.raises(ValueError, match="Incomplete"):
        comparison_data(dict(stats=stats), rows[1:])
