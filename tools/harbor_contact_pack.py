"""Rebuild the exact C++ constants without the Pact trajectory cache."""

import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from tools import confluence_contact_native as cn
from tools.harbor_contact import overlay
from tools.pulse_contact_data import check

OUT = cn.cm.OUT.parent.parent / "g1-harbor/contact-prior.json"


def encode(kernel):
    # Only admission covariates, route-balancing masses and stable double
    # support bits from training. No held-out observations or force traces.
    mask = kernel.bank[:, 18:]
    check(np.isin(mask, [0.0, 1.0]).all(), "Invalid bank")
    return dict(
        pact=cn.raw.SIGN["pact"],
        width=kernel.h,
        pack=hashlib.sha256(overlay.constants(kernel)).hexdigest(),
        admission=kernel.bank[:, :18].tolist(),
        labels=[bytes(row).hex() for row in np.packbits(mask.astype(np.uint8), axis=1)],
    )


def restore(doc):
    x = np.asarray(doc["admission"], float)
    bits = np.stack([np.frombuffer(bytes.fromhex(s), np.uint8) for s in doc["labels"]])
    y = np.unpackbits(bits, axis=1)
    check(
        doc["pact"] == cn.raw.SIGN["pact"]
        and doc["width"] == 0.2
        and x.shape == (619, 18)
        and y.shape == (619, 104)
        and not y[:, 100:].any()
        and np.isfinite(x).all()
        and np.all(x[:, 17] > 0),
        "Invalid Pact admission bank",
    )
    mode = np.zeros((len(x), 100, 4))
    mode[..., 3] = y[:, :100]
    lib = SimpleNamespace(
        x=x[:, :17], prior=x[:, 17], bank={"mode": mode}, h=doc["width"]
    )
    k = cn.Kernel(None, lib, cn.bc.load()["weights"]["bus"], cn.cm.load())
    result = overlay.constants(k)
    check(hashlib.sha256(result).hexdigest() == doc["pack"], "Compiled constant drift")
    return result


def verify():
    doc = json.loads(OUT.read_bytes())
    check(
        doc["pack"]
        == json.loads(OUT.with_name("contact.json").read_bytes())["protocol"]["pack"],
        "Not the SIL weights",
    )
    return restore(doc)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--archive", action="store_true", help="Read the validated Pact local cache"
    )
    p.add_argument(
        "--export", type=Path, help="Write harbor_pack.inc to this directory"
    )
    args = p.parse_args()
    if args.archive:
        doc = encode(overlay.predictor())
        pack = restore(doc)
        OUT.parent.mkdir(parents=True, exist_ok=True)
        OUT.write_bytes(
            (json.dumps(doc, separators=(",", ":"), allow_nan=False) + "\n").encode()
        )
    else:
        pack = verify()
    if args.export:
        (args.export / "harbor_pack.inc").write_bytes(pack)
    print(OUT, hashlib.sha256(pack).hexdigest())
