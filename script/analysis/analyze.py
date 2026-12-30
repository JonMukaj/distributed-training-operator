#!/usr/bin/env python3
"""Thesis analysis: tables and figures from the archived runs in results/.

    script/venv/bin/python script/analysis/analyze.py            # all of it
    script/venv/bin/python script/analysis/analyze.py --netprobe-gbit 3.1 --out analysis_out
    script/venv/bin/python script/analysis/analyze.py --runlog    # only results/RUNLOG.md

Input  : results/<RUN>/{history.yaml, cr.yaml, transfer_profile.json, all_results.json}
         written by `make hs-archive-results`. Warm-up directories ("-warmup", "-warmup2", ...) are skipped;
         "-cold" runs are listed as kind "cold" and kept out of baselines, variance and model fits.
         Optional results/<RUN>/notes.txt: free-text anomalies for that run (the only hand-written input).
Output : <out>/tables/*.csv, <out>/tables.md (every table, markdown), <out>/figures/*.{png,pdf}
         or, with --runlog, results/RUNLOG.md (one row per run, generated, do not edit by hand).

Runs are grouped into a *series* by config hash (same model, dataset, batch, accumulation,
epochs, machine type), which is the operator's own grouping. The series name comes from the
`experiment` label of its fixed-topology runs (e1, e2, lora). Anything that needs data that
does not exist yet (for example solver accuracy before any objective run) is skipped with a
note, so the script runs at every stage of the campaign.

Definitions (match docs/PROJECT.md section 5 and docs/METRICS.md):
  wall throughput  P = totalWork / trainingSeconds         (what the solver fits)
  inner throughput   = totalWork / train_runtime           (Trainer's inner loop)
  efficiency       eta(n) = (P(n)/n) / (P(nmin)/nmin),  alpha = (1 - eta) / (eta (n - 1))
                   (alpha is only reported when the series has a 1-node run)
  cost             nodes * $/node-hour * (provisioning + training) / 3600
  bottleneck       compute-bound if compute fraction >= 0.6, else the larger of
                   AllReduce / data-load fraction (same rule as the operator)
"""
import argparse
import csv
import json
import math
import re
import sys
from pathlib import Path

import numpy as np
import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import solver_whatif as sw  # noqa: E402  (same estimator as the operator)

PRICES = {"n3-L40x1": 1.00, "n3-A100x1": 1.35, "n3-A100x1-spot": 1.08, "c4-highcpu-8": 0.35}
COMPUTE_BOUND = 0.6
# An AllReduce bandwidth above this cannot have crossed the Hyperstack network (25 Gbit/s); it means the
# timer measured kernel enqueue, not completion (found 2026-11-06: 370 GB/s on a ~0.4 GB/s link).
MAX_PLAUSIBLE_MBS = 3125.0

# ---- design tokens (dataviz reference palette, light surface; validated for 3 slots) ----
SURFACE, INK, INK2, MUTED = "#fcfcfb", "#0b0b0b", "#52514e", "#898781"
GRID, AXIS = "#e1e0d9", "#c3c2b7"
SLOT = ["#2a78d6", "#eb6834", "#1baf7a"]   # blue, orange, aqua - first three slots pass all-pairs CVD
MARKERS = ["o", "s", "^"]                  # secondary encoding: shape as well as colour


# --------------------------------------------------------------------------------------
# loading
# --------------------------------------------------------------------------------------
def go_duration(s):
    if not s:
        return None
    parts = re.findall(r"(\d+(?:\.\d+)?)(h|m|s)", str(s))
    if not parts:
        return None
    return sum(float(v) * {"h": 3600, "m": 60, "s": 1}[u] for v, u in parts)


def jload(path):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return {}


def yload(path):
    try:
        return yaml.safe_load(path.read_text()) or {}
    except (OSError, yaml.YAMLError):
        return {}


def read_note(run_dir):
    """Anomalies from results/<RUN>/notes.txt, one line of text (empty if the file is absent)."""
    try:
        lines = (run_dir / "notes.txt").read_text().splitlines()
    except OSError:
        return ""
    return "; ".join(s.strip() for s in lines if s.strip()).replace("|", "/")


def load_runs(results, include_warmups=False):
    runs = []
    for d in sorted(Path(results).iterdir()):
        if not d.is_dir() or not (d / "history.yaml").exists():
            continue
        if sw.is_warmup(d.name) and not include_warmups:
            continue
        spec = sw.history_spec(d / "history.yaml")
        cr = yload(d / "cr.yaml")
        tp, ar = jload(d / "transfer_profile.json"), jload(d / "all_results.json")
        status = (cr.get("status") or {})
        res = status.get("results") or {}
        resolved = status.get("resolvedTopology") or {}
        objective = (cr.get("spec") or {}).get("objective")
        labels = (cr.get("metadata") or {}).get("labels") or {}
        q = sw.quantity
        n = int(spec.get("nodes", 0))
        W = q(spec["totalWork"]) if "totalWork" in spec else None
        T = q(spec["trainingSeconds"]) if "trainingSeconds" in spec else None
        inner = ar.get("train_runtime")
        price = PRICES.get(spec.get("machineType", ""), None)
        prov = q(spec["provisioningSeconds"]) if "provisioningSeconds" in spec else None
        f = lambda k, src=spec: float(src[k]) if k in src and src[k] not in (None, "") else None
        r = {
            "run": d.name, "hash": sw.run_hash(d, spec), "nodes": n,
            "experiment": labels.get("experiment", ""),
            # "cold": the run built the dataset cache inside its training window (archived as <name>-cold).
            # Inner loop and profile are valid, the wall clock is not: listed, but kept out of baselines,
            # the variance table and every model fit.
            # "degraded": notes.txt marks a slow allocation (see sw.is_degraded); listed, excluded the same way.
            "kind": "cold" if sw.is_cold(d.name) else "degraded" if sw.is_degraded(d) else "objective" if objective
                    else ("repeat" if labels.get("experiment", "").endswith("-rep") else "fixed"),
            "machine": spec.get("machineType", ""),
            "work": W, "train_s": T, "prov_s": prov, "inner_s": inner,
            "P_wall": W / T if W and T else None,
            "P_inner": W / inner if W and inner else None,
            "f_compute": f("computeFraction"), "f_allreduce": f("allReduceFraction"),
            "f_dataload": f("dataloadFraction"),
            "ar_bw_mbs": f("allReduceBandwidthMBs"), "nfs_bw_mbs": f("nfsReadBandwidthMBs"),
            "grad_bytes": spec.get("gradSizeBytes"),
            "hook_coverage": tp.get("hook_coverage"), "nfs_read_bytes": tp.get("nfs_read_bytes"),
            "nfs_server_read_bytes": tp.get("nfs_server_read_bytes"),
            "eval_loss": ar.get("eval_loss"), "perplexity": ar.get("perplexity"),
            "target_s": go_duration(((objective or {}).get("targetTime"))),
            "max_nodes": (objective or {}).get("maxNodes"),
            "pred_n": resolved.get("nodes"), "pred_s": go_duration(resolved.get("estimatedTime")),
            "pred_cost": float(resolved["estimatedCost"]) if resolved.get("estimatedCost") else None,
            "bottleneck_status": res.get("bottleneck"),
            "created": str((cr.get("metadata") or {}).get("creationTimestamp") or ""),
            "note": read_note(d),
            "entry": sw.history_name(d / "history.yaml"),
            "tp": tp,
        }
        r["cost"] = n * price * (prov + T) / 3600.0 if price and prov is not None and T is not None else None
        r["ar_flag"] = ar_invalid_reason(n, tp, r["ar_bw_mbs"])
        r["ar_raw"] = (r["f_allreduce"], r["ar_bw_mbs"])
        r["fix_flag"] = ""
        if (n > 1 and not r["ar_flag"] and not tp.get("compute_excludes_allreduce")
                and r["f_compute"] is not None and r["f_allreduce"] is not None):
            # Profiles from images before v2.6.0 report the whole step window as compute, AllReduce included.
            r["f_compute"] = max(0.0, r["f_compute"] - r["f_allreduce"])
            r["fix_flag"] = "compute fraction corrected (profile predates v2.6.0); the operator's stored class is unreliable"
        if r["ar_flag"]:   # never feed a wrong timer into fractions, classes, alpha scatter or bandwidth plots
            r["f_allreduce"] = r["f_compute"] = r["ar_bw_mbs"] = None
        fr = (r["f_compute"], r["f_allreduce"], r["f_dataload"])
        r["bottleneck"] = classify(*fr) if None not in fr else None
        runs.append(r)
    return runs


def probe_ratio_corrected(tp):
    """The bf16 runs of training image v2.8.0 as pushed (built 2026-11-27 10:40, before the fix in finetune.py)
    compare the measured AllReduce time with a probe expectation computed for fp32 bytes, so a bf16 exchange that
    really halves the time is flagged "suspect" (ratio ~0.47 at n=5). Return the ratio against the bf16 expectation
    when that rescue applies and passes the same 0.5-2.0 band, else None (the "suspect" verdict stands)."""
    if tp.get("grad_comm_dtype") != "bf16":
        return None
    ratio, expected, probe_s, grad = (tp.get(k) for k in
                                      ("allreduce_vs_probe_ratio", "allreduce_expected_s_per_step",
                                       "allreduce_probe_s", "grad_size_bytes"))
    if not (ratio and expected and probe_s and grad):
        return None
    probe_bytes = min(256 * 2**20, int(grad))                   # probe_allreduce(): min(probe_mib, grad_bytes), fp32
    fp32_expected = probe_s * grad / probe_bytes
    if abs(expected - fp32_expected) > 0.01 * fp32_expected:    # already scaled to bf16: nothing to rescue
        return None
    corrected = ratio * 2.0                                      # bf16 sends half the bytes of the fp32 probe
    return corrected if 0.5 <= corrected <= 2.0 else None


def ar_invalid_reason(n, tp, bw_mbs):
    """Why this run's AllReduce fraction / bandwidth / class must not be used, or "" if it may be."""
    if n < 2:
        return ""
    if "allreduce_timing" not in tp:
        return "AllReduce timer predates the CUDA-event fix"
    if tp.get("allreduce_timing_check") == "suspect" and probe_ratio_corrected(tp) is None:
        return "AllReduce timer disagrees with the in-run probe"
    if bw_mbs is not None and bw_mbs > MAX_PLAUSIBLE_MBS:
        return f"AllReduce bandwidth {bw_mbs:.0f} MB/s exceeds the link"
    return ""


def margin(compute, allreduce, dataload):
    """Distance from the boundary that decided the class (operator: bottleneckMargin in phases.go)."""
    if compute >= COMPUTE_BOUND:
        return compute - COMPUTE_BOUND
    return min(COMPUTE_BOUND - compute, abs(allreduce - dataload))


BORDERLINE = 0.05   # operator: borderlineMargin


def classify(compute, allreduce, dataload):
    if compute >= COMPUTE_BOUND:
        return "compute-bound"
    return "communication-bound" if allreduce >= dataload else "data-bound"


def name_series(runs):
    """Series name per config hash, from the experiment labels of its runs."""
    by_hash = {}
    for r in runs:
        by_hash.setdefault(r["hash"], []).append(r)
    names = {}
    for h, rs in by_hash.items():
        lab = next((r["experiment"] for r in rs if r["kind"] == "fixed" and r["experiment"]), "")
        m = re.match(r"(e\d+|lora)", lab or rs[0]["run"].replace("distributedtraining-llm-gpu", "lora"))
        names[h] = m.group(1) if m else h[:6]
    for r in runs:
        r["series"] = names[r["hash"]]
    # A history entry belongs to exactly one run. Two directories holding the same entry mean one archive was
    # taken under the wrong RUN name (make hs-archive-results CR=<x> RUN=<y> with the wrong CR).
    first = {}
    for r in runs:
        r["dup_flag"] = ""
        if r.get("entry"):
            if r["entry"] in first:
                r["dup_flag"] = f"same history entry as {first[r['entry']]}: duplicate archive under the wrong RUN name"
                print(f"[warn] {r['run']} duplicates {first[r['entry']]} (history entry {r['entry']}); fix or delete one")
            else:
                first[r["entry"]] = r["run"]
    # Fixed work is the premise of the scaling comparison: flag series whose runs processed different totals.
    for sname in {r["series"] for r in runs}:
        rs = [r for r in runs if r["series"] == sname]
        works = sorted({round(r["work"]) for r in rs if r["work"]})
        for r in rs:
            r["work_flag"] = f"series mixes totalWork values {works}" if len(works) > 1 else ""
        if len(works) > 1:
            print(f"[warn] series {sname}: runs processed different amounts of work {works}: "
                  + ", ".join(f"{r['run']}={round(r['work'])}" for r in rs if r["work"]))
    return runs


def short(r):
    tag = {"objective": " (solver)", "repeat": " (repeat)", "cold": " (cold cache)", "degraded": " (degraded)"}.get(r["kind"], "")
    return f"{r['series']} n={r['nodes']}{tag}"


# --------------------------------------------------------------------------------------
# derived quantities
# --------------------------------------------------------------------------------------
def add_scaling(runs):
    """eta and alpha per run, wall-clock and inner-loop, against the series' 1-node baseline."""
    for r in runs:
        r.update(eta_wall=None, alpha_wall=None, eta_inner=None, alpha_inner=None,
                 speedup_wall=None, speedup_inner=None)
    for s in {r["series"] for r in runs}:
        rs = [r for r in runs if r["series"] == s]
        base = [r for r in rs if r["nodes"] == 1 and r["kind"] not in ("cold", "degraded")]
        if not base:
            continue
        for tag, key in (("wall", "P_wall"), ("inner", "P_inner")):
            vals = [r[key] for r in base if r[key]]
            if not vals:
                continue
            p1 = sum(vals) / len(vals)
            for r in rs:
                if not r[key]:
                    continue
                r["speedup_" + tag] = r[key] / p1
                eta = r[key] / r["nodes"] / p1
                r["eta_" + tag] = eta
                if r["nodes"] > 1 and eta > 0:
                    r["alpha_" + tag] = max(0.0, (1 - eta) / (eta * (r["nodes"] - 1)))
    return runs


def rank(a):
    order = np.argsort(a)
    ranks = np.empty(len(a))
    ranks[order] = np.arange(len(a), dtype=float)
    for v in np.unique(a):               # average ties
        idx = np.where(a == v)[0]
        ranks[idx] = ranks[idx].mean()
    return ranks


def correlation(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) < 3 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return None
    pear = float(np.corrcoef(x, y)[0, 1])
    rx, ry = rank(x), rank(y)
    spear = float(np.corrcoef(rx, ry)[0, 1]) if np.ptp(rx) and np.ptp(ry) else float("nan")
    return {"n": len(x), "pearson": pear, "spearman": spear}


# --------------------------------------------------------------------------------------
# tables
# --------------------------------------------------------------------------------------
def fmt(v, nd=2):
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "-"
    if isinstance(v, float):
        return f"{v:.{nd}f}"
    return str(v)


def minutes(s):
    if s is None:
        return "-"
    s = int(round(s))     # round once: rounding only the seconds printed 299.6 s as 4m00s
    return f"{s // 60}m{s % 60:02d}s"


class Tables:
    def __init__(self, out):
        self.dir = out / "tables"
        self.dir.mkdir(parents=True, exist_ok=True)
        self.md = []

    def add(self, name, title, header, rows, note="", foot=""):
        if not rows:
            self.md.append(f"## {title}\n\n_No data yet: {note or 'nothing to tabulate'}._\n")
            print(f"[skip] {name}: no data")
            return
        with open(self.dir / f"{name}.csv", "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(header)
            w.writerows(rows)
        line = "| " + " | ".join(header) + " |\n|" + "---|" * len(header) + "\n"
        line += "".join("| " + " | ".join(str(c) for c in row) + " |\n" for row in rows)
        self.md.append(f"## {title}\n\n{line}\n" + (f"{foot}\n" if foot else ""))
        print(f"[ok]   {name}: {len(rows)} rows")

    def write(self, path):
        path.write_text("# Analysis tables\n\nGenerated by `script/analysis/analyze.py`.\n\n" + "\n".join(self.md))


def order(runs):
    return sorted(runs, key=lambda r: (r["series"], r["nodes"], r["kind"] != "fixed", r["run"]))


def model_rows(runs, results):
    """Rows of the two model tables: leave-one-n-out per series, and predictions of the other multi-node runs."""
    entries = sw.load(results, None)
    names = {r["hash"]: r["series"] for r in runs}
    pct = lambda p, a: f"{sw._ape(p, a):.1f}%" if p is not None and a else "-"
    mean = lambda xs: sum(xs) / len(xs) if xs else None
    loo, covered = [], set()
    for h in sorted({e["hash"] for e in entries}):
        es = [e for e in entries if e["hash"] == h]
        ns = sorted({e["nodes"] for e in es})
        if len(ns) < 3:
            continue
        covered |= {e["run"] for e in es}
        apes_a, apes_c = [], []
        for n in ns:
            rest = [e for e in es if e["nodes"] != n]
            act = mean([e["T"] for e in es if e["nodes"] == n])
            act_in = mean([e["inner"] for e in es if e["nodes"] == n and e.get("inner")])
            m = sw.Model(rest)
            apes_a.append(sw._ape(m.t(n), act))
            try:
                cm = sw.CommModel(rest)
                pc, pi = cm.t(n), cm.inner(n)
                apes_c.append(sw._ape(pc, act))
            except (ValueError, ZeroDivisionError):
                pc = pi = None
            loo.append([names.get(h, h[:6]), n, minutes(act), minutes(m.t(n)), fmt(m.alpha, 3), pct(m.t(n), act),
                        minutes(pc), pct(pc, act), minutes(act_in), minutes(pi), pct(pi, act_in)])
        loo.append([names.get(h, h[:6]), "mean", "", "", "", f"{np.mean(apes_a):.1f}%", "",
                    f"{np.mean(apes_c):.1f}%" if apes_c else "-", "", "", ""])
    transfer = []
    for e in sorted(entries, key=lambda e: (e["base"], e["nodes"], e["run"])):
        if e["run"] in covered or e["nodes"] < 2:
            continue
        try:
            p = sw.predict_from_others(entries, e["run"])
        except (ValueError, ZeroDivisionError):
            continue
        two = lambda v: "-" if v is None else f"{v:.2f}s"
        transfer.append([e["run"], e["nodes"], e["dtype"], ", ".join(sorted({names.get(x["hash"], "?") for x in entries
                                                                             if x["run"] in p["series_runs"]})),
                         two(p["pred_ar"]), two(p["ar"]), two(p["pred_step"]), two(p["step"]),
                         minutes(p["pred_inner"]), minutes(p["inner"]), pct(p["pred_inner"], p["inner"]),
                         minutes(p["pred_wall"]), minutes(p["wall"]), pct(p["pred_wall"], p["wall"]),
                         pct(p["amdahl_wall"], p["wall"])])
    return loo, transfer


def pooled_rows(runs, results):
    """Communication models with the network fitted across all series (sw.pooled, rule "nodes"): one row per
    series and node count, then mean and maximum APE, with and without the largest node count. Returns the
    rows and a sentence with the means under the weaker hiding rule ("group")."""
    entries = sw.load(results, None)
    names = {r["hash"]: r["series"] for r in runs}
    keys = [k for k, _, _ in sw.POOLED_MODELS]
    res = sw.pooled(entries, "nodes")
    rows = []
    for r in sorted(res, key=lambda r: (names.get(r["hash"], r["hash"]), r["n"])):
        row = [names.get(r["hash"], r["hash"][:6]), r["dtype"], r["n"], r["net_runs"], minutes(r["inner"])]
        for k in keys:
            p = r["pred"][k]
            row += ["-", "-"] if p is None else [minutes(p[0]), f"{sw._ape(p[0], r['inner']):.1f}%"]
        row.append(minutes(r["wall"]))
        for k in keys:
            p = r["pred"][k]
            row.append("-" if p is None else f"{sw._ape(p[1], r['wall']):.1f}%")
        rows.append(row)
    n_max = max((r["n"] for r in res), default=0)

    def summary(label, sel, fn):
        row = [label, "", "", "", ""]
        for k in keys:
            v = [sw._ape(r["pred"][k][0], r["inner"]) for r in sel if r["pred"][k] is not None]
            row += ["", f"{fn(v):.1f}%" if v else "-"]
        row.append("")
        for k in keys:
            v = [sw._ape(r["pred"][k][1], r["wall"]) for r in sel if r["pred"][k] is not None]
            row.append(f"{fn(v):.1f}%" if v else "-")
        return row
    if res:
        rows.append(summary(f"mean ({len(res)})", res, np.mean))
        rows.append(summary("max", res, max))
        below = [r for r in res if r["n"] < n_max]
        if below and len(below) < len(res):
            rows.append(summary(f"mean, n<{n_max} ({len(below)})", below, np.mean))
    grp = sw.pooled(entries, "group")
    parts = []
    for k, title, _ in sw.POOLED_MODELS:
        v = [sw._ape(r["pred"][k][0], r["inner"]) for r in grp if r["pred"][k] is not None]
        if v:
            parts.append(f"{title} {np.mean(v):.1f}% (max {max(v):.1f}%)")
    return rows, "; ".join(parts)


STEP_HEAD = ["run", "series", "exchange", "n", "steps", "step", "compute", "AllReduce", "data load",
             "AllReduce share", "s/GB", "probe s/GB", "ratio"]


def exchange_point(r):
    """(gigabytes sent per step, AllReduce seconds per step, probe-implied seconds per step or None) of a
    multi-node run; None for runs without an exchange."""
    tp = r.get("tp") or {}
    if not tp.get("num_steps") or r["nodes"] < 2 or r.get("ar_flag"):
        return None
    f = sw.WIRE_FACTOR.get(tp.get("grad_comm_dtype", "fp32"), 1.0)
    gb = tp["grad_size_bytes"] * f / 1e9
    ar = tp["total_allreduce_s"] / tp["num_steps"]
    probe = None
    if tp.get("allreduce_probe_s") and tp.get("allreduce_probe_bandwidth_MBs") and tp.get("world_size", 0) > 1:
        # bytes of one probe pass, recovered from its reported wire bandwidth: bw = bytes * 2(n-1)/n / seconds
        n = tp["world_size"]
        probe_gb = tp["allreduce_probe_bandwidth_MBs"] * tp["allreduce_probe_s"] / (2 * (n - 1) / n) / 1e3
        probe = tp["allreduce_probe_s"] / probe_gb * gb if probe_gb > 0 else None
    return gb, ar, probe


def step_rows(rs):
    rows = []
    for r in rs:
        tp = r.get("tp") or {}
        if not tp.get("num_steps"):
            continue
        x = exchange_point(r)
        ar = tp["total_allreduce_s"] / tp["num_steps"] if r["nodes"] > 1 else 0.0
        two = lambda v: "-" if v is None else f"{v:.2f}"
        rows.append([r["run"], r["series"], tp.get("grad_comm_dtype", "fp32") if r["nodes"] > 1 else "-", r["nodes"],
                     tp["num_steps"], two(tp["avg_step_s"]), two(tp["avg_compute_s"]),
                     two(ar) if r["nodes"] > 1 else "-", two(tp["avg_dataload_s"]),
                     fmt(r["f_allreduce"], 3) if r["nodes"] > 1 else "-",
                     two(x[1] / x[0]) if x else "-", two(x[2] / x[0]) if x and x[2] else "-",
                     two(x[1] / x[2]) if x and x[2] else "-"])
    return rows


def compare_rows(runs, results):
    """All models of sw.COMPARE_MODELS, leave-one-node-count-out, both clocks (sw.compare): one row per series, clock and held-out n,
    then the mean APE over all held-out counts and over the multi-node ones."""
    entries = sw.load(results, None)
    names = {r["hash"]: r["series"] for r in runs}
    keys = [k for k, _, _ in sw.COMPARE_MODELS]
    rows = []
    for h in sorted({e["hash"] for e in entries}, key=lambda h: names.get(h, h)):
        es = [e for e in entries if e["hash"] == h]
        if len({e["nodes"] for e in es}) < 3:
            continue
        res = sw.compare(es)
        for clock in ("wall", "inner"):
            sel = [r for r in res if r["clock"] == clock]
            for r in sel:
                row = [names.get(h, h[:6]), clock, r["n"], minutes(r["measured"])]
                for k in keys:
                    p = r["pred"][k]
                    row += ["-", "-"] if p is None else [minutes(p), f"{sw._ape(p, r['measured']):.1f}%"]
                rows.append(row)
            for label, keep in (("mean", lambda r: True), ("mean, n>=2", lambda r: r["n"] >= 2)):
                row = [names.get(h, h[:6]), clock, label, ""]
                for k in keys:
                    v = [sw._ape(r["pred"][k], r["measured"]) for r in sel if keep(r) and r["pred"][k] is not None]
                    row += ["", f"{np.mean(v):.1f}% ({len(v)})" if v else "-"]
                rows.append(row)
    return rows


def build_tables(runs, results, T):
    rs = order(runs)

    T.add("runs", "All runs",
          ["run", "series", "kind", "n", "provisioning", "training", "inner loop", "samples/s (wall)",
           "compute", "allreduce", "dataload", "class", "eval loss", "ppl", "cost $"],
          [[r["run"], r["series"], r["kind"], r["nodes"], minutes(r["prov_s"]), minutes(r["train_s"]),
            minutes(r["inner_s"]), fmt(r["P_wall"], 1), fmt(r["f_compute"], 3), fmt(r["f_allreduce"], 3),
            fmt(r["f_dataload"], 3), r["bottleneck"] or "-", fmt(r["eval_loss"], 3), fmt(r["perplexity"], 2),
            fmt(r["cost"], 2)] for r in rs])

    T.add("steps", "Composition of the optimizer step per run", STEP_HEAD, step_rows(rs),
          note="needs runs with a transfer profile",
          foot="Seconds per optimizer step, means over the measured steps. s/GB is the AllReduce time divided by the "
               "gradient bytes in the precision they are sent in (1.62 GB in fp32, half in bf16), with no ring "
               "factor. Probe s/GB is the same quantity implied by the blocking probe of that run (256 MiB sent as "
               "bucket-sized chunks, no training running), scaled to the bytes sent. Ratio is the first over the "
               "second.")

    T.add("scaling", "Scaling per run (against the series' 1-node run)",
          ["run", "series", "n", "speedup wall", "eta wall", "alpha wall", "speedup inner", "eta inner", "alpha inner"],
          [[r["run"], r["series"], r["nodes"], fmt(r["speedup_wall"]), fmt(r["eta_wall"]), fmt(r["alpha_wall"], 3),
            fmt(r["speedup_inner"]), fmt(r["eta_inner"]), fmt(r["alpha_inner"], 3)] for r in rs if r["eta_wall"]],
          note="needs a 1-node run in the series",
          foot="Wall alpha is what the operator fits (training clock from the Running condition). "
               "Inner alpha uses the Trainer's `train_runtime`; the gap is the serial remainder "
               "(model load, eval, save).")

    T.add("bottleneck", "Bottleneck class per run",
          ["run", "n", "compute", "allreduce", "dataload", "class (recomputed)", "margin", "class (operator status)", "agree"],
          [[r["run"], r["nodes"], fmt(r["f_compute"], 3), fmt(r["f_allreduce"], 3), fmt(r["f_dataload"], 3),
            r["bottleneck"] or "-",
            "-" if None in (r["f_compute"], r["f_allreduce"], r["f_dataload"]) else
            fmt(margin(r["f_compute"], r["f_allreduce"], r["f_dataload"]), 3)
            + (" (borderline)" if margin(r["f_compute"], r["f_allreduce"], r["f_dataload"]) < BORDERLINE else ""),
            r["bottleneck_status"] or "-",
            "-" if not (r["bottleneck"] and r["bottleneck_status"]) else ("yes" if r["bottleneck"] == r["bottleneck_status"] else "NO")]
           for r in rs if r["bottleneck"]])

    T.add("instrumentation", "Instrumentation checks",
          ["run", "n", "hook_coverage (expect 1.0)", "grad bytes", "AllReduce MB/s", "NFS read MB/s",
           "process read bytes", "NFS server read bytes"],
          [[r["run"], r["nodes"], fmt(r["hook_coverage"], 3), fmt(r["grad_bytes"], 0), fmt(r["ar_bw_mbs"], 1),
            fmt(r["nfs_bw_mbs"], 2), fmt(r["nfs_read_bytes"], 0), fmt(r["nfs_server_read_bytes"], 0)] for r in rs],
          foot="Process read bytes come from /proc/<pid>/io: page-cache dependent, and reads of DataLoader workers "
               "that exited are lost (a cache-building run shows ~0.8 MB, a warm-cache run ~19 MB). NFS server read "
               "bytes come from the NFS client's /proc/self/mountstats (training image v2.8.0 on) and count what "
               "actually crossed the network.")

    bad = [r for r in rs if r["ar_flag"]]
    if bad:
        print(f"[warn] {len(bad)} run(s) excluded from every AllReduce-based table and figure: "
              + ", ".join(r["run"] for r in bad))
    T.add("excluded_allreduce", "Runs whose AllReduce measurement was rejected",
          ["run", "n", "reason", "reported AllReduce fraction", "reported MB/s"],
          [[r["run"], r["nodes"], r["ar_flag"], fmt(r["ar_raw"][0], 4), fmt(r["ar_raw"][1], 1)] for r in bad],
          note="none: every multi-node run has a verified AllReduce timer",
          foot="Throughput, wall-clock alpha, cost and the 1-node runs are unaffected. These runs are left out of "
               "the time breakdown, the alpha scatter, the bandwidth figure and the bottleneck table because the "
               "AllReduce fraction (and with it the compute fraction and class) is wrong; rerun them with the "
               "fixed image.")

    # alpha vs AllReduce fraction
    pts = [r for r in rs if r["nodes"] > 1 and r["f_allreduce"] is not None]
    rows = []
    for tag in ("wall", "inner"):
        for scope, sel in (("all series", pts), *[(f"series {s}", [r for r in pts if r["series"] == s])
                                                  for s in sorted({r["series"] for r in pts})]):
            sel = [r for r in sel if r["alpha_" + tag] is not None]
            c = correlation([r["f_allreduce"] for r in sel], [r["alpha_" + tag] for r in sel])
            if c:
                rows.append([f"alpha {tag}", scope, c["n"], fmt(c["pearson"], 3), fmt(c["spearman"], 3)])
    T.add("alpha_correlation", "Alpha vs measured AllReduce fraction",
          ["alpha", "scope", "points", "Pearson r", "Spearman rho"], rows,
          note="needs at least three multi-node runs with a 1-node baseline",
          foot="With so few points quote the scatter and Spearman rho, not a significance claim.")

    # solver accuracy: live predictions
    obj = [r for r in rs if r["kind"] == "objective" and r["pred_s"] and r["train_s"]]
    acc = []
    for r in obj:
        err = (r["pred_s"] - r["train_s"]) / r["train_s"] * 100
        met = "-" if not r["target_s"] else ("yes" if r["train_s"] <= r["target_s"] else "NO")
        acc.append([r["run"], minutes(r["target_s"]), r["pred_n"], r["nodes"], minutes(r["pred_s"]),
                    minutes(r["train_s"]), f"{err:+.1f}%", f"{abs(err):.1f}%", met,
                    fmt(r["pred_cost"], 2), fmt(r["cost"], 2)])
    T.add("solver_live", "Solver: live predictions vs actual",
          ["run", "target", "predicted n", "actual n", "predicted training", "actual training", "signed error",
           "abs error", "target met", "predicted cost $", "actual cost $ (incl. provisioning)"], acc,
          note="needs objective runs whose archived cr.yaml carries status.resolvedTopology")
    if acc:
        apes = [abs((r["pred_s"] - r["train_s"]) / r["train_s"]) * 100 for r in obj]
        T.md[-1] += f"MAPE over {len(apes)} live predictions: {sum(apes) / len(apes):.1f}%.\n"

    # leave-one-node-count-out (same estimator as the operator)
    loo, entries = [], sw.load(results, None)
    for h in sorted({e["hash"] for e in entries}):
        es = [e for e in entries if e["hash"] == h]
        name = next((r["series"] for r in runs if r["hash"] == h), h[:6])
        ns = sorted({e["nodes"] for e in es})
        for n in ns:
            rest = [e for e in es if e["nodes"] != n]
            if len({e["nodes"] for e in rest}) < 2:
                continue
            m = sw.Model(rest)
            act = sum(e["T"] for e in es if e["nodes"] == n) / sum(1 for e in es if e["nodes"] == n)
            loo.append([name, n, str(m.ns), fmt(m.alpha, 3), minutes(m.t(n)), minutes(act),
                        f"{(m.t(n) - act) / act * 100:+.1f}%", abs(m.t(n) - act) / act * 100])
    if loo:
        for name in sorted({row[0] for row in loo}):
            sel = [row[7] for row in loo if row[0] == name]
            T.md.append(f"_Series {name}: leave-one-out MAPE {sum(sel) / len(sel):.1f}% over {len(sel)} held-out node counts._\n")
    T.add("solver_loo", "Solver: leave-one-node-count-out on archived history",
          ["series", "held-out n", "fit on", "alpha", "predicted", "measured", "signed error", "abs error %"],
          [row[:7] + [fmt(row[7], 1)] for row in loo],
          note="needs three or more distinct node counts in a series")

    # cost vs naive maximum
    cost_rows = []
    for s in sorted({r["series"] for r in rs}):
        fixed = [r for r in rs if r["series"] == s and r["kind"] == "fixed" and r["cost"]]
        if not fixed:
            continue
        for r in [x for x in rs if x["series"] == s and x["kind"] == "objective" and x["cost"]]:
            # naive = provisioning the maximum allowed nodes: the fixed run at objective.maxNodes if it exists,
            # otherwise the series' largest fixed run (and the row says so).
            at_max = [f for f in fixed if f["nodes"] == r["max_nodes"]]
            naive = at_max[0] if at_max else max(fixed, key=lambda f: f["nodes"])
            if r["nodes"] >= naive["nodes"]:
                # same configuration as the naive run: any cost difference is run-to-run noise, not a saving
                saving, pct = "-", "-"
                naive_label = f"{naive['run']}{'' if at_max else ' (largest measured, not maxNodes)'}; same n, no saving possible"
            else:
                saving = fmt(naive["cost"] - r["cost"], 2)
                pct = f"{(naive['cost'] - r['cost']) / naive['cost'] * 100:.0f}%"
                naive_label = naive["run"] + ("" if at_max else " (largest measured, not maxNodes)")
            cost_rows.append([r["run"], r["nodes"], fmt(r["cost"], 2), naive_label, naive["nodes"],
                              fmt(naive["cost"], 2), saving, pct, minutes(r["train_s"]), minutes(naive["train_s"])])
    T.add("cost_vs_naive", "Cost against the naive maximum-node run",
          ["objective run", "n", "cost $", "naive run", "naive n", "naive cost $", "saving $", "saving %",
           "training", "naive training"], cost_rows,
          note="needs objective runs plus the series' largest fixed run (e2-n10)",
          foot="Zero saving is correct when the target needs every node.")

    # variance: same series and node count
    var = []
    for s in sorted({r["series"] for r in rs}):
        for n in sorted({r["nodes"] for r in rs if r["series"] == s}):
            g = [r for r in rs if r["series"] == s and r["nodes"] == n and r["train_s"] and r["kind"] not in ("cold", "degraded")]
            if len(g) < 2:
                continue
            t = [r["train_s"] for r in g]
            ar = [r["f_allreduce"] for r in g if r["f_allreduce"] is not None]
            var.append([s, n, len(g), ", ".join(r["run"] for r in g), minutes(sum(t) / len(t)),
                        f"{(max(t) - min(t)) / (sum(t) / len(t)) * 100:.1f}%",
                        "-" if len(ar) < 2 else f"{max(ar) - min(ar):.3f}"])
    T.add("variance", "Run-to-run variance (same series and node count)",
          ["series", "n", "runs", "which", "mean training", "spread (max-min)/mean", "allreduce fraction spread"], var,
          note="needs two runs of the same configuration (e2-n2 and e2-n2-rep)")

    loo_rows, transfer_rows = model_rows(runs, results)
    T.add("model_loo", "Scaling models: leave-one-node-count-out (Amdahl vs communication-aware)",
          ["series", "held-out n", "measured wall", "Amdahl", "alpha", "APE", "comm-aware", "APE",
           "measured inner", "comm-aware inner", "APE"], loo_rows,
          note="needs a series with three or more node counts",
          foot="Each node count is hidden in turn; both models are fitted on the others and predict it. Amdahl is the "
               "operator's solver model (one alpha). The communication-aware model (`script/solver_whatif.py`, "
               "CommModel) builds the step from measured compute and data-load time plus a ring AllReduce "
               "2(n-1)L + 2(n-1)/n S/B, with L and B fitted on the other multi-node runs. A held-out n=1 has no "
               "1-node run in its fit, so its serial time comes from multi-node runs.")
    cmp_head = ["series", "clock", "held-out n", "measured"]
    for _, title, _ in sw.COMPARE_MODELS:
        cmp_head += [title, "APE"]
    T.add("model_compare", "Scaling models: six models, leave-one-node-count-out, wall clock and inner loop",
          cmp_head, compare_rows(runs, results),
          note="needs a series with three or more node counts",
          foot="Every model is fitted on the same remaining runs and scored on the same clock. Fitted parameters: "
               + "; ".join(f"{t} {k}" for _, t, k in sw.COMPARE_MODELS) + ". Amdahl (operator) is anchored at the "
               "smallest node count in the fit, which is the 1-node run when it is not the one held out. The "
               "multi-node Amdahl fit leaves the 1-node run out and cannot predict n=1. a + b/n is the serial and "
               "parallel term of Ernest's model. The two communication models add measured compute, data-load and "
               "serial time to a fitted AllReduce cost: bandwidth only, 2(n-1)/n S/B, with the per-hop term "
               "2(n-1)L, or S(a + b(n-2)): proportional to the bytes with a per-byte cost growing linearly in n "
               "(empirical; the operator's scalingModel bytes). Means carry the number of points in brackets. Warm-up and cold-cache runs are excluded.")
    pool_rows, group_means = pooled_rows(runs, results)
    pool_head = ["series", "exchange", "n", "network runs", "measured inner"]
    for _, title, _ in sw.POOLED_MODELS:
        pool_head += [title, "APE"]
    pool_head += ["measured wall"] + [f"{title} wall APE" for _, title, _ in sw.POOLED_MODELS]
    T.add("model_pooled", "Communication models with the network fitted across all series (leave-one-node-count-out)",
          pool_head, pool_rows,
          note="needs multi-node runs at two or more node counts",
          foot="Fitted as the operator fits: compute, data-load and serial time from the predicted run's own series, "
               "the AllReduce cost from every other multi-node run of the machine type, across series and exchange "
               "precisions. For each row every run at that node count, in any series, is hidden from both fits, so "
               "the row predicts a node count never seen. A series with a single run takes compute, data-load and "
               "serial time from the fp32 series it derives from. The last mean leaves out the largest node count, "
               "which has one run. Hiding only the predicted series' own runs at that node count instead (other "
               "series may have run at it) gives inner-loop means of: " + group_means + ".")
    T.add("model_transfer", "Communication-aware predictions of runs outside a fitted series",
          ["run", "n", "gradients", "fitted on", "AllReduce/step pred", "meas", "step pred", "meas",
           "inner pred", "meas", "APE", "wall pred", "meas", "APE", "Amdahl wall APE"], transfer_rows,
          note="needs multi-node runs whose own series has fewer than three node counts",
          foot="No measurement of the predicted run is used: compute, data load and serial time come from the fp32 "
               "runs of its series, the network from every other multi-node fp32 run. A bf16 run is predicted with "
               "the gradient volume halved. Amdahl sees only the fp32 series and cannot represent the dtype.")

    # GPU metrics, when archived
    gpu = load_gpu(results)
    T.add("gpu_metrics", "GPU metrics per run (from the DCGM exporter)",
          ["run", "metric", "pods", "mean", "max"], gpu_summary_rows(gpu),
          note="needs results/<RUN>/gpu_metrics.json (make gpu-metrics RUN=<run>)",
          foot="Busy time overstates compute use; tensor-core activity is the closer measure. Compare with the MFU estimate.")

    # lifecycle
    life = []
    pv = [r for r in rs if r["prov_s"]]
    for label, sel in [("all runs", pv)] + [(f"n={n}", [r for r in pv if r["nodes"] == n]) for n in sorted({r["nodes"] for r in pv})]:
        v = sorted(r["prov_s"] for r in sel)
        if v:
            life.append([label, len(v), minutes(float(np.median(v))), minutes(v[0]), minutes(v[-1])])
    T.add("provisioning", "Provisioning time (pool request to GPU allocatable)",
          ["group", "runs", "median", "min", "max"], life,
          note="no runs with provisioning times",
          foot="Teardown and collection times are not in the archive; read them from the phase-transition "
               "metrics or the CR status timestamps.")


# --------------------------------------------------------------------------------------
# figures
# --------------------------------------------------------------------------------------
def style():
    import matplotlib as mpl
    mpl.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "text.color": INK, "axes.labelcolor": INK2, "axes.edgecolor": AXIS, "xtick.color": MUTED,
        "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
        "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "normal", "axes.titlelocation": "left",
        "legend.frameon": False, "lines.linewidth": 2, "figure.dpi": 100,
    })


def save(fig, out, name):
    d = out / "figures"
    d.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(d / f"{name}.{ext}", dpi=200, bbox_inches="tight")
    import matplotlib.pyplot as plt
    plt.close(fig)
    print(f"[ok]   figure {name}")


FIXED_SLOT = {"e1": 0, "e2": 1, "lora": 2}   # colour follows the series, whatever else is in the chart


def series_style(series):
    free = [i for i in range(3) if i not in FIXED_SLOT.values()]
    extra = [(INK2, "D"), (MUTED, "v"), (INK, "P")]     # series beyond the three colour slots stay distinguishable
    style = {}
    for s in sorted(series):
        if s in FIXED_SLOT or free:
            i = FIXED_SLOT.get(s, free.pop(0) if s not in FIXED_SLOT else None)
            style[s] = (SLOT[i], MARKERS[i])
        else:
            style[s] = extra.pop(0) if extra else (SLOT[2], MARKERS[2])
    return style


def fig_breakdown(runs, out):
    import matplotlib.pyplot as plt
    rs = [r for r in order(runs) if None not in (r["f_compute"], r["f_allreduce"], r["f_dataload"])]
    if not rs:
        return print("[skip] fig_time_breakdown: no transfer fractions")
    fig, ax = plt.subplots(figsize=(max(6, 0.9 * len(rs) + 2), 4.2))
    x = np.arange(len(rs))
    bottom = np.zeros(len(rs))
    parts = [("compute", "f_compute", SLOT[0]), ("AllReduce", "f_allreduce", SLOT[1]), ("data loading", "f_dataload", SLOT[2])]
    for label, key, col in parts:
        v = np.array([r[key] for r in rs])
        ax.bar(x, v, 0.62, bottom=bottom, color=col, edgecolor=SURFACE, linewidth=1.5, label=label)
        for xi, vi, bi in zip(x, v, bottom):
            if vi >= 0.07:
                ax.text(xi, bi + vi / 2, f"{vi * 100:.0f}%", ha="center", va="center", fontsize=8,
                        color="#ffffff" if col != SLOT[2] else INK)
        bottom += v
    ax.set_xticks(x, [short(r).replace(" (", "\n(") for r in rs], fontsize=8)
    ax.set_ylim(0, 1)
    ax.set_ylabel("share of step time")
    ax.yaxis.set_major_formatter(lambda v, _: f"{v * 100:.0f}%")
    ax.legend(ncol=3, loc="lower left", bbox_to_anchor=(0, 1.0), fontsize=9)
    ax.grid(axis="x", visible=False)
    ax.text(0.0, 1.12, "Where each run's step time goes", fontsize=11, ha="left", transform=ax.transAxes)
    save(fig, out, "fig_time_breakdown")


def fig_scaling(runs, out):
    import matplotlib.pyplot as plt
    have = [r for r in runs if r["speedup_wall"] is not None and r["kind"] not in ("cold", "degraded")]
    multi = {r["series"] for r in have if r["nodes"] > 1}      # a series with one node count has no scaling to show
    have = [r for r in have if r["series"] in multi]
    if not have:
        return print("[skip] fig_scaling: no series has a 1-node run and a multi-node run")
    st = series_style({r["series"] for r in have})
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.8), sharey=True)
    nmax = max(r["nodes"] for r in have)
    for ax, key, title in ((axes[0], "speedup_wall", "Wall clock (what the solver fits)"),
                           (axes[1], "speedup_inner", "Inner loop (Trainer train_runtime)")):
        ax.plot([1, nmax], [1, nmax], color=MUTED, linestyle=(0, (4, 3)), linewidth=1.2, zorder=1)
        ax.text(nmax, nmax, " ideal", color=MUTED, fontsize=8, va="center")
        for s, (col, mk) in st.items():
            pts = {}
            for r in have:
                if r["series"] == s and r[key] is not None:
                    pts.setdefault(r["nodes"], []).append(r[key])
            if not pts:
                continue
            xs = sorted(pts)
            ys = [sum(pts[n]) / len(pts[n]) for n in xs]
            ax.plot(xs, ys, color=col, marker=mk, markersize=8, markeredgecolor=SURFACE, markeredgewidth=2, label=s, zorder=3)
            ax.text(xs[-1], ys[-1], f"  {s}", color=INK2, fontsize=9, va="center")
        ax.set_xticks(sorted({r["nodes"] for r in have}))
        ax.set_xlabel("nodes")
        ax.set_title(title)
        ax.set_xlim(0.7, nmax + 0.9)
    axes[0].set_ylabel("speedup over 1 node")
    axes[0].legend(loc="upper left", fontsize=9, title="series", title_fontsize=8)
    save(fig, out, "fig_scaling")


def fig_alpha(runs, out):
    import matplotlib.pyplot as plt
    pts = [r for r in runs if r["nodes"] > 1 and r["f_allreduce"] is not None and r["alpha_wall"] is not None]
    if len(pts) < 2:
        return print("[skip] fig_alpha_vs_allreduce: need at least two multi-node runs with a 1-node baseline")
    st = series_style({r["series"] for r in pts})
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.8), sharex=True)
    for ax, tag, title in ((axes[0], "wall", "alpha from wall clock"), (axes[1], "inner", "alpha from inner loop")):
        sel = [r for r in pts if r["alpha_" + tag] is not None]
        for s, (col, mk) in st.items():
            g = [r for r in sel if r["series"] == s]
            ax.scatter([r["f_allreduce"] for r in g], [r["alpha_" + tag] for r in g], s=70, color=col, marker=mk,
                       edgecolor=SURFACE, linewidth=2, label=s, zorder=3)
            for r in g:
                ax.annotate(f"n={r['nodes']}", (r["f_allreduce"], r["alpha_" + tag]), xytext=(7, -3),
                            textcoords="offset points", fontsize=8, color=INK2)
        c = correlation([r["f_allreduce"] for r in sel], [r["alpha_" + tag] for r in sel])
        if c:
            ax.text(0.03, 0.97, f"Spearman rho = {c['spearman']:.2f}   Pearson r = {c['pearson']:.2f}   points = {c['n']}",
                    transform=ax.transAxes, fontsize=8, color=INK2, va="top")
        ax.set_xlabel("measured AllReduce fraction of step time")
        ax.set_title(title, pad=10)
        ymax = max([r["alpha_" + tag] for r in sel] + [0.1])
        xmax = max(r["f_allreduce"] for r in sel)
        ax.set_ylim(0, ymax * 1.45)
        ax.set_xlim(0, xmax * 1.2)
    axes[0].set_ylabel("alpha (scaling overhead)")
    axes[0].legend(loc="lower right", fontsize=9)
    save(fig, out, "fig_alpha_vs_allreduce")


def fig_models(runs, results, out):
    """Per series with three or more node counts: measured inner-loop efficiency against the two models, and the
    measured AllReduce time per step against the two network fits (why the latency term is needed)."""
    import matplotlib.pyplot as plt
    entries = [e for e in sw.load(results, None) if sw._instrumented(e)]
    names = {r["hash"]: r["series"] for r in runs}
    series = [h for h in sorted({e["hash"] for e in entries}) if len({e["nodes"] for e in entries if e["hash"] == h}) >= 3]
    if not series:
        return print("[skip] fig_scaling_models: no series with three or more node counts")
    fig, axes = plt.subplots(len(series), 2, figsize=(9.2, 3.9 * len(series)), squeeze=False)
    for row, h in zip(axes, series):
        es = [e for e in entries if e["hash"] == h]
        name = names.get(h, h[:6])
        nmax = max(e["nodes"] for e in es)
        grid = np.linspace(1, nmax, 200)
        cm = sw.CommModel(es)
        inner_es = [{**e, "P": e["W"] / e["inner"], "T": e["inner"]} for e in es]   # Amdahl on the inner loop
        am = sw.Model(inner_es)
        t1 = np.mean([e["inner"] for e in es if e["nodes"] == 1]) if any(e["nodes"] == 1 for e in es) else cm.inner(1)
        meas = sorted({e["nodes"] for e in es})
        eta_meas = [t1 / (n * np.mean([e["inner"] for e in es if e["nodes"] == n])) for n in meas]

        ax = row[0]
        ax.plot(grid, [sw.eta(n, am.alpha) for n in grid], color=SLOT[1], linestyle=(0, (5, 3)),
                label=f"Amdahl, one alpha ({am.alpha:.2f})", zorder=2)
        ax.plot(grid, [cm.inner(1) / (n * cm.inner(n)) for n in grid], color=SLOT[0],
                label="communication-aware", zorder=2)
        ax.plot(meas, eta_meas, linestyle="none", marker="o", markersize=8, color=INK, markeredgecolor=SURFACE,
                markeredgewidth=2, label="measured", zorder=3)
        ax.set_ylim(0, 1.08)
        ax.set_xticks(meas)
        ax.set_xlabel("nodes")
        ax.set_ylabel("scaling efficiency (inner loop)")
        ax.set_title(f"{name}: efficiency, both models fitted on all points", pad=10)
        ax.legend(fontsize=8, loc="upper right")

        ax = row[1]
        multi = [e for e in es if e["nodes"] > 1]
        x2 = lambda n: 2 * (n - 1) / n * cm.grad_bytes / 1e9
        ib_only = sum(x2(e["nodes"]) * sw._ar_per_step(e) for e in multi) / sum(x2(e["nodes"]) ** 2 for e in multi)
        g2 = grid[grid >= 2]
        ax.plot(g2, [x2(n) * ib_only for n in g2], color=SLOT[1], linestyle=(0, (5, 3)),
                label=f"bandwidth only (B={1e3 / ib_only:.0f} MB/s)", zorder=2)
        ax.plot(g2, [cm.ar(n) for n in g2], color=SLOT[0],
                label=f"latency + bandwidth (L={cm.L * 1e3:.0f} ms/hop, B={cm.bandwidth_mbs:.0f} MB/s)", zorder=2)
        ax.plot([e["nodes"] for e in multi], [sw._ar_per_step(e) for e in multi], linestyle="none", marker="o",
                markersize=8, color=INK, markeredgecolor=SURFACE, markeredgewidth=2, label="measured", zorder=3)
        ax.set_ylim(0, max(sw._ar_per_step(e) for e in multi) * 1.35)
        ax.set_xticks(sorted({e["nodes"] for e in multi}))
        ax.set_xlabel("nodes")
        ax.set_ylabel("AllReduce per optimizer step (s)")
        ax.set_title(f"{name}: AllReduce time per step", pad=10)
        ax.legend(fontsize=8, loc="upper left")
    fig.tight_layout()
    save(fig, out, "fig_scaling_models")


def fig_exchange(runs, results, out):
    """AllReduce seconds per GB sent, against the node count, for every multi-node run, with the three
    communication models fitted on all of them (the operator's pooled fit) and the blocking probe of each run.
    Per GB, the bandwidth-only and bytes models are one curve each for both precisions; the per-hop model is
    not, because its per-hop term does not shrink with the bytes."""
    import matplotlib.pyplot as plt
    pts = [(r, exchange_point(r)) for r in order(runs)]
    pts = [(r, x) for r, x in pts if x and r["kind"] != "degraded"]
    if len({r["nodes"] for r, _ in pts}) < 2:
        return print("[skip] fig_exchange_models: needs multi-node runs at two node counts")
    entries = [e for e in sw.load(results, None) if sw._instrumented(e)]
    net = [e for e in entries if e["nodes"] > 1]
    base = [e for e in entries if e["dtype"] == "fp32"] or entries
    models = {k: sw.CommModel(base, net_entries=net, **kw) for k, _, kw in sw.POOLED_MODELS}
    gb32 = models["bytes"].grad_bytes / 1e9
    nmax = max(r["nodes"] for r, _ in pts)
    grid = np.linspace(2, nmax, 120)
    fig, ax = plt.subplots(figsize=(8.6, 4.6))
    per_gb = lambda key, n, dt: models[key].ar(n, dt) / (gb32 * sw.WIRE_FACTOR[dt])
    ax.plot(grid, [per_gb("bytes", n, "fp32") for n in grid], color=INK, linewidth=1.8, zorder=2)
    ax.plot(grid, [per_gb("bw_only", n, "fp32") for n in grid], color=INK2, linewidth=1.4, linestyle=(0, (5, 3)), zorder=2)
    ax.plot(grid, [per_gb("hop_bw", n, "fp32") for n in grid], color=MUTED, linewidth=1.4, linestyle=(0, (1, 2)), zorder=2)
    ax.plot(grid, [per_gb("hop_bw", n, "bf16") for n in grid], color=MUTED, linewidth=1.4, linestyle=(0, (1, 2)), zorder=2)
    lab = lambda key, dt, text, dy=0.0: ax.text(nmax + 0.15, per_gb(key, nmax, dt) + dy, text, color=INK2, fontsize=8, va="center")
    lab("bytes", "fp32", "bytes model", dy=0.12)
    lab("bw_only", "fp32", "bandwidth only")
    lab("hop_bw", "fp32", "per-hop, fp32")
    lab("hop_bw", "bf16", "per-hop, bf16", dy=-0.12)
    synthetic = lambda r: bool((r.get("tp") or {}).get("synthetic"))
    seen = set()
    for r, (gb, ar, probe) in pts:
        col, mk = (SLOT[0], "o") if synthetic(r) else (SLOT[1], "s")
        bf = (r["tp"].get("grad_comm_dtype") == "bf16")
        key = ("synthetic" if synthetic(r) else "WikiText") + (", bf16" if bf else ", fp32")
        ax.plot([r["nodes"]], [ar / gb], linestyle="none", marker=mk, markersize=8, color=SURFACE if bf else col,
                markeredgecolor=col, markeredgewidth=2, zorder=4, label=None if key in seen else key)
        seen.add(key)
        if probe:
            ax.plot([r["nodes"]], [probe / gb], linestyle="none", marker="x", markersize=6, color=MUTED, zorder=3,
                    label=None if "probe" in seen else "blocking probe of the same run")
            seen.add("probe")
    ax.set_xticks(sorted({r["nodes"] for r, _ in pts}))
    ax.set_xlim(1.5, nmax + 2.6)
    ax.set_ylim(0, None)
    ax.set_xlabel("nodes")
    ax.set_ylabel("AllReduce time per GB sent (s/GB)")
    ax.set_title("Cost of the gradient exchange per byte, training runs and three fitted models", pad=10)
    ax.legend(fontsize=8, loc="upper left", ncol=2)
    fig.tight_layout()
    save(fig, out, "fig_exchange_models")


def fig_bandwidth(runs, out, netprobe_gbit):
    import matplotlib.pyplot as plt
    rs = [r for r in order(runs) if r["nodes"] > 1 and r["ar_bw_mbs"] and r["f_allreduce"] and r["f_allreduce"] > 0.02]
    if not rs:
        return print("[skip] fig_allreduce_bandwidth: no multi-node run with a non-trivial AllReduce share")
    fig, ax = plt.subplots(figsize=(max(5, 0.9 * len(rs) + 2), 3.8))
    x = np.arange(len(rs))
    ax.bar(x, [r["ar_bw_mbs"] for r in rs], 0.55, color=SLOT[0], edgecolor=SURFACE, linewidth=1.5)
    for xi, r in zip(x, rs):
        ax.text(xi, r["ar_bw_mbs"], f"{r['ar_bw_mbs']:.0f}", ha="center", va="bottom", fontsize=8, color=INK2)
    if netprobe_gbit:
        mbs = netprobe_gbit * 1000 / 8
        ax.axhline(mbs, color=SLOT[1], linestyle=(0, (4, 3)), linewidth=1.5)
        ax.text(len(rs) - 0.5, mbs, f"iperf3 link rate {netprobe_gbit:g} Gbit/s = {mbs:.0f} MB/s", color=INK2,
                fontsize=8, va="bottom", ha="right")
    ax.set_xticks(x, [short(r).replace(" (", "\n(") for r in rs], fontsize=8)
    top = max([r["ar_bw_mbs"] for r in rs] + ([netprobe_gbit * 125] if netprobe_gbit else []))
    ax.set_ylim(0, top * 1.18)
    ax.set_ylabel("effective AllReduce bandwidth (MB/s)")
    ax.set_title("AllReduce throughput actually achieved")
    ax.grid(axis="x", visible=False)
    save(fig, out, "fig_allreduce_bandwidth")


def fig_solver(runs, results, out):
    import matplotlib.pyplot as plt
    obj = [r for r in order(runs) if r["kind"] == "objective" and r["pred_s"] and r["train_s"]]
    entries = sw.load(results, None)
    loo = []
    for h in sorted({e["hash"] for e in entries}):
        es = [e for e in entries if e["hash"] == h]
        for n in sorted({e["nodes"] for e in es}):
            rest = [e for e in es if e["nodes"] != n]
            if len({e["nodes"] for e in rest}) >= 2:
                m = sw.Model(rest)
                nm = next((r["series"] for r in runs if r["hash"] == h), h[:4])
                loo.append((f"{nm} n={n}", m.t(n), np.mean([e["T"] for e in es if e["nodes"] == n])))
    if not obj and not loo:
        return print("[skip] fig_solver_accuracy: no objective runs and not enough node counts for leave-one-out")
    panels = (1 if obj else 0) + (1 if loo else 0)
    fig, axes = plt.subplots(1, panels, figsize=(4.6 * panels + 1, 3.8), squeeze=False)
    axes = list(axes[0])
    if obj:
        ax = axes.pop(0)
        x = np.arange(len(obj))
        ax.bar(x - 0.19, [r["pred_s"] / 60 for r in obj], 0.36, color=SLOT[0], edgecolor=SURFACE, linewidth=1.5, label="predicted")
        ax.bar(x + 0.19, [r["train_s"] / 60 for r in obj], 0.36, color=SLOT[1], edgecolor=SURFACE, linewidth=1.5, label="actual")
        for xi, r in zip(x, obj):
            if r["target_s"]:
                ax.plot([xi - 0.4, xi + 0.4], [r["target_s"] / 60] * 2, color=INK, linewidth=1.5, linestyle=(0, (3, 2)),
                        label="targetTime" if xi == 0 else None)
        ax.set_xticks(x, [f"{r['run']}\nsolver n={r['nodes']}" for r in obj], fontsize=7)
        ax.set_ylabel("training time (min)")
        ax.set_title("Live predictions")
        ax.set_ylim(0, max(max(r["pred_s"], r["train_s"], r["target_s"] or 0) for r in obj) / 60 * 1.3)
        ax.legend(fontsize=9, loc="upper right", ncol=3)
        ax.grid(axis="x", visible=False)
    if loo:
        ax = axes.pop(0)
        x = np.arange(len(loo))
        ax.bar(x - 0.19, [p / 60 for _, p, _ in loo], 0.36, color=SLOT[0], edgecolor=SURFACE, linewidth=1.5, label="predicted (n held out)")
        ax.bar(x + 0.19, [a / 60 for _, _, a in loo], 0.36, color=SLOT[1], edgecolor=SURFACE, linewidth=1.5, label="measured")
        ax.set_xticks(x, [lab for lab, _, _ in loo], fontsize=7, rotation=90)
        ax.set_ylabel("training time (min)")
        ax.set_title("Leave-one-node-count-out")
        ax.set_ylim(0, max(max(p, a) for _, p, a in loo) / 60 * 1.3)
        ax.legend(fontsize=9, loc="upper right", ncol=2)
        ax.grid(axis="x", visible=False)
    save(fig, out, "fig_solver_accuracy")


def fig_cost(runs, out):
    import matplotlib.pyplot as plt
    series = [s for s in sorted({r["series"] for r in runs})
              if any(r["kind"] == "objective" for r in runs if r["series"] == s)]
    if not series:
        return print("[skip] fig_cost: no objective runs")
    for s in series:
        rs = [r for r in order(runs) if r["series"] == s and r["cost"]]
        naive = max((r for r in rs if r["kind"] == "fixed"), key=lambda r: r["nodes"], default=None)
        fig, ax = plt.subplots(figsize=(max(5, 0.9 * len(rs) + 2), 3.8))
        x = np.arange(len(rs))
        cols = [SLOT[1] if r is naive else SLOT[0] if r["kind"] == "objective" else MUTED for r in rs]
        ax.bar(x, [r["cost"] for r in rs], 0.55, color=cols, edgecolor=SURFACE, linewidth=1.5)
        for xi, r in zip(x, rs):
            ax.text(xi, r["cost"], f"${r['cost']:.2f}", ha="center", va="bottom", fontsize=8, color=INK2)
        ax.set_xticks(x, [short(r).replace(" (", "\n(") for r in rs], fontsize=8)
        ax.set_ylabel("actual cost, incl. provisioning (USD)")
        ax.set_title(f"Cost per run, series {s}")
        from matplotlib.patches import Patch
        ax.legend(handles=[Patch(color=SLOT[1], label="naive maximum"), Patch(color=SLOT[0], label="solver-chosen"),
                           Patch(color=MUTED, label="other fixed runs")], fontsize=9, loc="upper left")
        ax.set_ylim(0, max(r["cost"] for r in rs) * 1.2)
        ax.grid(axis="x", visible=False)
        save(fig, out, f"fig_cost_{s}")


def fig_provisioning(runs, out):
    import matplotlib.pyplot as plt
    pv = [r for r in runs if r["prov_s"]]
    if not pv:
        return print("[skip] fig_provisioning: none")
    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    rng = np.random.default_rng(0)
    ns = sorted({r["nodes"] for r in pv})
    for i, n in enumerate(ns):
        v = np.array([r["prov_s"] / 60 for r in pv if r["nodes"] == n])
        ax.scatter(i + rng.uniform(-0.12, 0.12, len(v)), v, s=55, color=SLOT[0], edgecolor=SURFACE, linewidth=2, zorder=3)
        ax.plot([i - 0.25, i + 0.25], [np.median(v)] * 2, color=INK, linewidth=2, zorder=4)
        ax.text(i, max(v) + 0.45, f"median\n{np.median(v):.1f}", fontsize=7, color=INK2, va="bottom", ha="center")
    ax.set_xticks(range(len(ns)), [str(n) for n in ns])
    ax.set_xlabel("nodes in the job")
    ax.set_ylabel("provisioning time (min)")
    ax.set_title("Provisioning time (pool request to GPU allocatable)")
    ax.set_ylim(0, max(r["prov_s"] for r in pv) / 60 * 1.2)
    ax.set_xlim(-0.5, len(ns) - 0.1)
    ax.grid(axis="x", visible=False)
    save(fig, out, "fig_provisioning")


# --------------------------------------------------------------------------------------
# GPU metrics (results/<RUN>/gpu_metrics.json, written by script/gpu_metrics_archive.py)
# --------------------------------------------------------------------------------------
GPU_PANELS = [("DCGM_FI_DEV_GPU_UTIL", "GPU busy time (%)", 1.0),
              ("DCGM_FI_PROF_PIPE_TENSOR_ACTIVE", "Tensor core activity (%)", 100.0),
              ("DCGM_FI_DEV_POWER_USAGE", "Power (W)", 1.0),
              ("DCGM_FI_DEV_FB_USED", "Framebuffer used (GiB)", 1 / 1024)]


def load_gpu(results):
    """run name -> parsed gpu_metrics.json, for runs that have one."""
    out = {}
    for f in sorted(Path(results).glob("*/gpu_metrics.json")):
        try:
            out[f.parent.name] = json.loads(f.read_text())
        except (OSError, ValueError):
            print(f"[warn] unreadable {f}")
    return out


def gpu_summary_rows(gpu):
    rows = []
    for run, g in gpu.items():
        for metric, label, scale in GPU_PANELS:
            pods = [s for s in g["series"] if s["metric"] == metric]
            if not pods:
                continue
            vals = [float(v) * scale for s in pods for _, v in s["values"]]
            rows.append([run, label.split(" (")[0], len(pods), fmt(sum(vals) / len(vals), 1),
                         fmt(max(vals), 1)])
    return rows


def fig_gpu_timeline(gpu, out):
    import matplotlib.pyplot as plt
    if not gpu:
        return print("[skip] fig_gpu_timeline: no gpu_metrics.json archived")
    fig, axes = plt.subplots(len(GPU_PANELS), 1, figsize=(8, 2.1 * len(GPU_PANELS)), sharex=False)
    for ax, (metric, label, scale) in zip(axes, GPU_PANELS):
        for i, (run, g) in enumerate(sorted(gpu.items())):
            for j, s in enumerate(x for x in g["series"] if x["metric"] == metric):
                if not s["values"]:
                    continue
                t0 = s["values"][0][0]
                xs = [(t - t0) / 60 for t, _ in s["values"]]
                ys = [float(v) * scale for _, v in s["values"]]
                ax.plot(xs, ys, color=SLOT[i % 3], linewidth=1.6, alpha=1.0 if j == 0 else 0.6,
                        label=run if j == 0 else None)
        ax.set_ylabel(label, fontsize=8)
        ax.set_xlabel("minutes into training", fontsize=8)
        ax.set_ylim(bottom=0)
    axes[0].legend(fontsize=7, loc="lower right")
    fig.suptitle("GPU metrics per run (from Prometheus, DCGM exporter)", fontsize=10, x=0.02, ha="left")
    fig.tight_layout()
    save(fig, out, "fig_gpu_timeline")


# --------------------------------------------------------------------------------------
RUNLOG_HEADER = ["date", "run", "series", "kind", "n", "provisioning", "training", "inner loop",
                 "samples/s (wall)", "alpha (wall)", "bottleneck", "eval loss", "cost $", "anomalies"]


def write_runlog(runs, path):
    """results/RUNLOG.md: one row per archived run, oldest first. Generated from the archives;
    the only hand-written input is results/<RUN>/notes.txt (the anomalies column)."""
    rows = []
    for r in sorted(runs, key=lambda r: (r["created"], r["run"])):
        rows.append([
            r["created"][:10] or "-", r["run"], r["series"], r["kind"], r["nodes"],
            minutes(r["prov_s"]), minutes(r["train_s"]), minutes(r["inner_s"]),
            fmt(r["P_wall"], 1), fmt(r["alpha_wall"], 3),
            r["bottleneck"] or ("timer invalid" if r["ar_flag"] else "-"),
            fmt(r["eval_loss"], 3), fmt(r["cost"], 2),
            "; ".join(x for x in (r["note"], ("AUTO: " + r["ar_flag"]) if r["ar_flag"] else "",
                                  ("AUTO: " + r["work_flag"]) if r.get("work_flag") else "",
                                  ("AUTO: " + r["fix_flag"]) if r.get("fix_flag") else "",
                                  ("AUTO: " + r["dup_flag"]) if r.get("dup_flag") else "") if x),
        ])
    lines = [
        "# Run log",
        "",
        "Generated by `script/analysis/analyze.py --runlog` from `results/<RUN>/`. Do not edit by hand:",
        "put anomalies in `results/<RUN>/notes.txt` and regenerate.",
        "",
        "| " + " | ".join(RUNLOG_HEADER) + " |",
        "|" + "---|" * len(RUNLOG_HEADER),
    ]
    lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    path.write_text("\n".join(lines) + "\n")
    print(f"[ok]   {path}: {len(rows)} rows")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default=str(HERE.parent.parent / "results"))
    ap.add_argument("--out", default=str(HERE.parent.parent / "analysis_out"))
    ap.add_argument("--netprobe-gbit", type=float, help="measured iperf3 rate; drawn on the bandwidth figure")
    ap.add_argument("--include-warmups", action="store_true", help="include *-warmup runs (off by default)")
    ap.add_argument("--no-figures", action="store_true")
    ap.add_argument("--runlog", action="store_true",
                    help="write <results>/RUNLOG.md only (no tables or figures)")
    a = ap.parse_args()

    out = Path(a.out)
    runs = load_runs(a.results, a.include_warmups)
    if not runs:
        sys.exit(f"no run directories with history.yaml under {a.results}")
    runs = add_scaling(name_series(runs))
    print(f"{len(runs)} runs, series: {sorted({r['series'] for r in runs})}")
    if a.runlog:
        write_runlog(runs, Path(a.results) / "RUNLOG.md")
        return

    out.mkdir(parents=True, exist_ok=True)
    T = Tables(out)
    build_tables(runs, a.results, T)
    T.write(out / "tables.md")
    if not a.no_figures:
        style()
        fig_breakdown(runs, out)
        fig_scaling(runs, out)
        fig_alpha(runs, out)
        fig_models(runs, a.results, out)
        fig_exchange(runs, a.results, out)
        fig_bandwidth(runs, out, a.netprobe_gbit)
        fig_solver(runs, a.results, out)
        fig_cost(runs, out)
        fig_provisioning(runs, out)
        fig_gpu_timeline(load_gpu(a.results), out)
    print(f"written to {out}")


if __name__ == "__main__":
    main()
