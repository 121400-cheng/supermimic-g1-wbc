"""Extend the temporary handoff build. Never patch the parent tree."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.harbor_handoff.overlay import generate, change  # noqa: E402


def extend(out):
    generate(out)

    def patch(name, old, new):
        path = out / name
        path.write_bytes(change(path.read_text(), old, new).encode())

    patch("handoff.hpp", '#include "grant.hpp"', '#include "expiry.hpp"')
    patch("handoff.hpp", "handoff::Transfer taper_", "handoff::Expiring taper_")
    patch(
        "control_reach.hpp",
        'mode_=="hpersist"',
        'mode_=="hpersist" || mode_=="hexpire"',
    )
    patch(
        "main.cpp",
        'opt.response.starts_with("hpersist@")',
        'opt.response.starts_with("hpersist@") || opt.response.starts_with("hexpire@")',
    )
    guard = out / "guarded.hpp"
    mode = 's=="hpersist"'
    content = guard.read_text()
    if content.count(mode) != 2:
        raise ValueError("Receiver routing changed")
    guard.write_bytes(content.replace(mode, mode + ' || s=="hexpire"').encode())


if __name__ == "__main__":
    extend(Path(sys.argv[1]))
