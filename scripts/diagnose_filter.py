"""Measure effective sample size, then lock the filter likelihood.

The lock looks only at the current sum-of-beams model at 300 particles. If the
median across the four drives is below 2, later sweeps must use the mean beam
likelihood. Navigation success is not computed here.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from nav.confirm import LOCK_COUNT, PARTICLE_COUNTS, lock_likelihood
from nav.drives import DRIVES, neff_trace

COUNTS = tuple(dict.fromkeys((*PARTICLE_COUNTS, LOCK_COUNT)))


def main() -> None:
    rows: list[dict] = []
    path = ROOT / "outputs" / "filter_neff.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    for likelihood in ("sum", "mean"):
        for count in COUNTS:
            for drive in DRIVES.values():
                print(f"{likelihood} n={count} {drive.name}", flush=True)
                row = neff_trace(drive, count, likelihood)
                rows.append(row)
                print(
                    f"  mean_neff={row['mean_neff']:.2f} min_neff={row['min_neff']:.2f}",
                    flush=True,
                )
                _write(path, rows, locked=None)
    locked = lock_likelihood(rows)
    _write(path, rows, locked=locked)
    print(f"locked_likelihood={locked}", flush=True)


def _write(path: Path, rows: list[dict], locked: str | None) -> None:
    payload = {
        "rule": "lock mean when the median 300-particle sum-model n_eff is below 2",
        "locked_likelihood": locked,
        "rows": rows,
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
