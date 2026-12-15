"""Build one self-contained comparison of the two independent Harbor control trials."""

import csv
import io
import json
from pathlib import Path
from tools import harbor_review as review, harbor_contact_review as contact
from tools.bridge_review import group, require
from tools.harbor_risk import OUT


def render():
    outputs = review.exports()
    for name, data in outputs.items():
        require((OUT / name).read_bytes() == data, "Stale planning report")
    records = list(csv.DictReader(io.StringIO(outputs["plan-scores.csv"].decode())))
    track = {}

    def entry(key, values, remark):
        return [key, *values, remark]

    def fields(r, prefix=""):
        return [
            int(r[prefix + m])
            for m in ("passed", "clean_pass", "fall", "stop", "above950")
        ]

    for r in records:
        track.setdefault(r["panel"], []).append(
            entry(
                r["key"],
                [
                    fields(r, a + "_")
                    for a in ("base", "zero", "guard", "robust", "risk")
                ],
                [r["reason"], r["gain"], r["upper_mrad"], r["observed_mrad"]],
            )
        )
    support = {}
    table = group(contact.verify()["rows"])
    for k, r in table["hwatch"].items():
        arms = [table[a][k] for a in ("hwatch", "hshort", "hlong", "hblend")]
        support.setdefault(contact.cohort(r), []).append(
            entry(
                k,
                [fields(row) for row in arms],
                [sum(p["acted"] for p in row["plans"]) for row in arms],
            )
        )
    for tag in ("novel", "repeat"):
        require(
            {r[0]: r[1] for r in track[tag]} == {r[0]: r[1] for r in support[tag]},
            "Different starting comparisons",
        )
    payload = json.dumps([track, support], separators=(",", ":"), allow_nan=False)
    template = Path(__file__).with_suffix(".html").read_text(encoding="utf-8")
    require(
        template.count("__HARBOR__") == 1 and "<" not in payload, "Embedding failed"
    )
    return template.replace("__HARBOR__", payload).encode()


if __name__ == "__main__":
    (OUT / "index.html").write_bytes(render())
