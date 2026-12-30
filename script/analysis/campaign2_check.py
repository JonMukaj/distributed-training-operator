#!/usr/bin/env python3
"""Numbers behind the hand-entered tables of thesis chapters 5 and 6 that `analyze.py` does not produce.

1. Campaign 2 against the predictions recorded on 2026-12-26 (EXPERIMENTS.md section 1d): the three exchange
   models with the parameters frozen on campaign 1, per run and summarised by the rules fixed there.
2. Lifecycle intervals of every archived run from the status timestamps in cr.yaml.

Usage: script/venv/bin/python script/analysis/campaign2_check.py [results dir]
"""
import datetime as dt
import json
import re
import statistics as st
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import solver_whatif as sw  # noqa: E402

RESULTS = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[2] / "results"

# Frozen on the 13 multi-node runs of campaign 1 (EXPERIMENTS.md 1d, "Frozen models"). S in GB, result in seconds.
FROZEN = {
    "bytes": lambda S, n: S * (2.048 + 0.443 * (n - 2)),
    "ring": lambda S, n: 2 * (n - 1) * 0.142 + 2 * (n - 1) / n * S / 0.546,
    "bandwidth": lambda S, n: 2 * (n - 1) / n * S / 0.420,
}
# Compute and data load per step assumed by the predictions: Pythia-410M from the five E2 runs, Pythia-1B from e7-n1.
COMPUTE = {"EleutherAI/pythia-410m": 3.070, "EleutherAI/pythia-1b": 5.4407}
DATALOAD = 0.054


def seconds(s):
    m = re.fullmatch(r"(?:(\d+)h)?(?:(\d+)m)?(?:(\d+(?:\.\d+)?)s)?", s)
    return int(m.group(1) or 0) * 3600 + int(m.group(2) or 0) * 60 + float(m.group(3) or 0)


def ts(s):
    return dt.datetime.strptime(s, "%Y-%m-%dT%H:%M:%SZ")


def load():
    runs = {}
    for d in sorted(RESULTS.iterdir()):
        if not (d / "cr.yaml").exists() or sw.is_warmup(d.name):
            continue
        cr = yaml.safe_load((d / "cr.yaml").read_text())
        tp = json.loads((d / "transfer_profile.json").read_text())
        ar = json.loads((d / "all_results.json").read_text())
        st_, n = cr["status"], tp["world_size"]
        bf16 = tp.get("grad_comm_dtype") == "bf16"
        runs[d.name] = {
            "n": n, "model": tp["model"], "bf16": bf16, "samples": ar["train_samples"],
            "inner": ar["train_runtime"], "train": seconds(st_["results"]["trainingTime"]),
            "prov": seconds(st_["results"]["provisioningTime"]),
            "exchange": tp["total_allreduce_s"] / tp["num_steps"] if n > 1 else 0.0,
            "gb": tp["grad_size_bytes"] / 1e9 * (0.5 if bf16 else 1.0),
            "loss": ar.get("eval_loss"), "status": st_, "degraded": sw.is_degraded(d),
        }
    return runs


def frozen(runs):
    c2 = [k for k, r in runs.items() if re.match(r"(e[5-8]-|obj-e[57])", k) and r["n"] > 1]
    err = {m: {} for m in FROZEN}
    print("Campaign 2 against the frozen models (signed error = (predicted - measured) / measured)\n")
    print(f"{'run':13s} n  exch.  " + "  ".join(f"{m:>16s}" for m in FROZEN) + "   inner  " + "  ".join(f"{m:>15s}" for m in FROZEN))
    for k in sorted(c2, key=lambda k: (runs[k]["model"], runs[k]["bf16"], runs[k]["n"], k)):
        r = runs[k]
        ex, inn = [], []
        for m, f in FROZEN.items():
            a = f(r["gb"], r["n"])
            t = r["samples"] / (256 * r["n"]) * (COMPUTE[r["model"]] + DATALOAD + a)
            err[m][k] = ((a - r["exchange"]) / r["exchange"] * 100, (t - r["inner"]) / r["inner"] * 100)
            ex.append(f"{a:6.2f} ({err[m][k][0]:+5.1f}%)")
            inn.append(f"{t:5.0f} ({err[m][k][1]:+5.1f}%)")
        tag = " degraded" if r["degraded"] else ""
        print(f"{k:13s} {r['n']} {r['exchange']:6.2f}  " + "  ".join(ex) + f"  {r['inner']:6.0f}  " + "  ".join(inn) + tag)

    def summary(label, sel):
        print(f"\n{label} ({len(sel)} runs)")
        for m in FROZEN:
            i = [abs(err[m][k][1]) for k in sel]
            e = [abs(err[m][k][0]) for k in sel]
            print(f"  {m:10s} inner loop: mean {st.mean(i):4.1f}%, max {max(i):4.1f}%   exchange: mean {st.mean(e):4.1f}%, max {max(e):4.1f}%")

    ok = [k for k in c2 if not runs[k]["degraded"]]
    p410 = [k for k in ok if "410m" in runs[k]["model"]]
    summary("Rule 1: multi-node Pythia-410M runs, fp32 and bf16", p410)
    summary("Rule 1, fp32 only", [k for k in p410 if not runs[k]["bf16"]])
    summary("Rule 2: Pythia-1B", [k for k in ok if "1b" in runs[k]["model"]])
    summary("Rule 3: runs where the forms differ by more than 6 %",
            [k for k in ok if k in ("e5-n2", "e5-n2-rep", "e5-n2-rep2", "e5-n3", "obj-e5-cold", "e5-n4", "obj-e5-warm", "e6-n4", "e6-n7")])
    summary("All campaign-2 multi-node runs", ok)

    print("\nbf16 against fp32 at the same node count (base: mean of the fp32 runs)")
    for label, fp, bf in (("410M n=4", ["e5-n4", "obj-e5-warm"], "e6-n4"), ("410M n=7", ["e5-n7"], "e6-n7"),
                          ("1B   n=4", ["obj-e7-cold"], "e8-n4")):
        if bf not in runs or any(k not in runs for k in fp):
            continue
        gi = st.mean(runs[k]["inner"] for k in fp) / runs[bf]["inner"]
        ge = runs[bf]["exchange"] / st.mean(runs[k]["exchange"] for k in fp)
        print(f"  {label}: gain {gi:.2f}, exchange ratio {ge:.2f}, eval loss fp32 "
              + ", ".join(f"{runs[k]['loss']:.4f}" for k in fp) + f" bf16 {runs[bf]['loss']:.4f}")


def lifecycle(runs):
    """provisioning: as recorded. start gap: nodes usable -> training clock starts. tail: job complete -> Succeeded."""
    rows = {}
    for k, r in runs.items():
        s = r["status"]
        if not all(x in s for x in ("startTime", "provisioningStartTime", "trainingStartTime", "finishTime")):
            continue
        usable = ts(s["provisioningStartTime"]) + dt.timedelta(seconds=r["prov"])
        gap = (ts(s["trainingStartTime"]) - usable).total_seconds()
        tail = (ts(s["finishTime"]) - ts(s["trainingStartTime"])).total_seconds() - r["train"]
        total = (ts(s["finishTime"]) - ts(s["startTime"])).total_seconds()
        rows[k] = (r["n"], r["prov"], gap, tail, total, r["train"])
    print("\nLifecycle intervals in seconds: median (min-max); last column = share of the run that is not training\n")

    def line(label, sel):
        if not sel:
            return
        col = lambda i: [rows[k][i] for k in sel]
        f = lambda v: f"{st.median(v):.0f} ({min(v):.0f}-{max(v):.0f})"
        share = 1 - sum(col(5)) / sum(col(4))
        print(f"  {label:10s} runs {len(sel):2d}  prov {f(col(1)):15s} gap {f(col(2)):14s} tail {f(col(3)):11s} not training {share * 100:.0f}%"
              f"  overhead median {st.median([rows[k][4] - rows[k][5] for k in sel]):.0f} s")

    for n in sorted({v[0] for v in rows.values()}):
        line(f"n={n}", [k for k, v in rows.items() if v[0] == n])
    line("all", list(rows))
    line("campaign 1", [k for k in rows if not re.match(r"(e[5-8]-|obj-e[57])", k)])
    line("campaign 2", [k for k in rows if re.match(r"(e[5-8]-|obj-e[57])", k)])
    missing = sorted(set(runs) - set(rows))
    if missing:
        print("  no timestamps:", ", ".join(missing))


if __name__ == "__main__":
    R = load()
    frozen(R)
    lifecycle(R)
