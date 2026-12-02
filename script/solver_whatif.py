#!/usr/bin/env python3
"""Offline what-if for the operator's topology solver (no cluster needed).

Reads the archived history entries (results/<RUN>/history.yaml, written by
`make hs-archive-results`), fits the same model the operator fits
(P(n) = p * n * eta(n), eta = 1 / (1 + alpha (n-1))) and answers three questions:

  1. What does the solver predict, and which node count would it pick for a target?
       python3 solver_whatif.py --hash <prefix> --target 12m
  2. What would it have predicted from only some node counts (2-point vs 3-point)?
       python3 solver_whatif.py --hash <prefix> --subset 1,10 --target 17m
  3. How accurate is the model on held-out node counts (leave-one-n-out MAPE)?
       python3 solver_whatif.py --hash <prefix> --loo

Used to (a) choose the `targetTime` of the objective CRs from measured history and
(b) compute the solver-accuracy numbers of thesis chapter 5 without extra GPU time.
The estimator mirrors operator/internal/controller/solver.go (closed form for two
distinct node counts, golden-section search with a data-driven bracket for three or
more; solver never picks fewer than 2 nodes, like binarySearchMinN(2, ...)).

Warm-up runs (directories ending in "-warmup") are skipped: their history entry is
deleted on the cluster too, so they never reach the solver.
"""
import argparse
import math
import re
import sys
from pathlib import Path

import yaml

MAX_ALPHA = 1000.0


def quantity(v):
    s = str(v).strip()
    suf = {"n": 1e-9, "u": 1e-6, "m": 1e-3, "k": 1e3, "M": 1e6, "G": 1e9}
    if s and s[-1] in suf and re.fullmatch(r"[-+0-9.eE]+[numkMG]", s):
        return float(s[:-1]) * suf[s[-1]]
    return float(s)


DEFAULT_GRAD_COMM_DTYPE = "fp32"


def grad_comm_dtype(cr_spec):
    """--grad_comm_dtype from the CR's command override, like gradCommDtype() in history.go."""
    cmd = ((cr_spec or {}).get("pytorchSpec") or {}).get("command") or []
    for i, arg in enumerate(cmd):
        arg = str(arg)
        if arg.startswith("--grad_comm_dtype="):
            return arg.split("=", 1)[1].strip().lower()
        if arg == "--grad_comm_dtype" and i + 1 < len(cmd):
            return str(cmd[i + 1]).strip().lower()
    return DEFAULT_GRAD_COMM_DTYPE


def config_hash(cr_spec):
    """Port of computeConfigHash() in operator/internal/controller/history.go (PyTorch backend)."""
    import hashlib
    s = cr_spec or {}
    backend = s.get("backend") or "pytorch"
    if backend != "pytorch":
        raise ValueError(f"config_hash: only the pytorch backend is ported, got {backend!r}")
    model, data, tr = s.get("model") or {}, s.get("dataset") or {}, s.get("training") or {}
    parts = [backend, (s.get("hardware") or {}).get("machineType", ""), model.get("name", ""),
             data.get("name", ""), data.get("split", ""), str(int(tr.get("batchSize") or 0)),
             str(int(tr.get("gradAccumulationSteps") or 0)), str(int(tr.get("epochs") or 0)),
             str(tr.get("validationSplit") or "")]
    dt = grad_comm_dtype(s)
    if dt != DEFAULT_GRAD_COMM_DTYPE:
        parts.append("gradCommDtype=" + dt)
    return hashlib.sha256("|".join(parts).encode()).hexdigest()[:63]


def run_hash(run_dir, spec):
    """The config hash a run belongs to. Archives of non-fp32 gradient runs written before the
    operator hashed the gradient dtype carry the fp32 series' hash; re-key those from cr.yaml so
    they form their own series offline too. Every other run keeps the hash it recorded."""
    recorded = spec.get("configHash", "")
    cr_path = Path(run_dir) / "cr.yaml"
    if not cr_path.exists():
        return recorded
    cr_spec = (yaml.safe_load(cr_path.read_text()) or {}).get("spec") or {}
    if grad_comm_dtype(cr_spec) == DEFAULT_GRAD_COMM_DTYPE:
        return recorded
    fixed = config_hash(cr_spec)
    if fixed != recorded:
        print(f"[note] {Path(run_dir).name}: grad_comm_dtype={grad_comm_dtype(cr_spec)}, re-keyed from config "
              f"hash {recorded[:12]} (shared with the fp32 series) to {fixed[:12]}", file=sys.stderr)
    return fixed


def duration_seconds(s):
    mult = {"h": 3600, "m": 60, "s": 1}
    parts = re.findall(r"(\d+(?:\.\d+)?)([hms])", s)
    if not parts or "".join(a + b for a, b in parts) != s.strip():
        raise SystemExit(f"cannot parse duration {s!r} (use e.g. 90m, 1h30m, 600s)")
    return sum(float(v) * mult[u] for v, u in parts)


def fmt(sec):
    sec = int(round(sec))
    return f"{sec // 60}m{sec % 60:02d}s"


def eta(n, a):
    return 1.0 / (1.0 + a * (n - 1))


def golden(f, a, b, tol=1e-6):
    phi = 0.6180339887498949
    c, d = b - phi * (b - a), a + phi * (b - a)
    while abs(b - a) > tol:
        if f(c) < f(d):
            b = d
        else:
            a = c
        c, d = b - phi * (b - a), a + phi * (b - a)
    return (a + b) / 2


class Model:
    """Operator's estimateModel on a list of history entries."""

    def __init__(self, entries):
        by_n = {}
        for e in entries:
            by_n.setdefault(e["nodes"], []).append(e)
        self.ns = sorted(by_n)
        avg = lambda xs: sum(xs) / len(xs)
        self.avg_p = {n: avg([e["P"] for e in v]) for n, v in by_n.items()}
        n_min = self.ns[0]
        self.p_base = self.avg_p[n_min] / n_min
        self.w = avg([e["W"] for e in by_n[n_min]])
        self.t_prov = avg([e["prov"] for e in entries])
        self.alpha = self._alpha()

    def _alpha(self):
        ns, p = self.ns, self.avg_p
        if len(ns) < 2:
            return 0.0
        if len(ns) == 2:
            n1, n2 = ns
            e2 = (p[n2] / n2) / (p[n1] / n1)
            return max(0.0, (1 - e2) / (e2 * (n2 - 1))) if e2 > 0 else 0.0
        hi, (lo_n, hi_n) = 1.0, (ns[0], ns[-1])
        e_max = (p[hi_n] / hi_n) / (p[lo_n] / lo_n)
        if e_max > 0:
            hi = max(hi, 2 * (1 - e_max) / (e_max * (hi_n - lo_n)))
        hi = min(hi, MAX_ALPHA)
        sse = lambda a: sum((self.p_base * n * eta(n, a) - p[n]) ** 2 for n in ns)
        return golden(sse, 0.0, hi)

    def p(self, n):
        return self.p_base * n * eta(n, self.alpha)

    def t(self, n):
        return self.w / self.p(n) if self.p(n) > 0 else math.inf

    def cost(self, n, ch):
        return ch * n * (self.t(n) + self.t_prov) / 3600.0

    def pick(self, target, max_nodes):
        """binarySearchMinN(2, max_nodes, target)."""
        if self.t(max_nodes) > target:
            return max_nodes
        lo, hi = 2, max_nodes
        while lo < hi:
            mid = (lo + hi) // 2
            if self.t(mid) <= target:
                hi = mid
            else:
                lo = mid + 1
        return lo


def history_spec(path):
    """The spec of the history entry that belongs to the archived run.

    `make archive-results` dumps every entry whose name starts with djh-<CR>-. A single entry is a plain
    object; a CR name that was run more than once gives a List. The newest entry is the archived run
    (the older ones are earlier attempts that should also have been deleted from the cluster)."""
    d = yaml.safe_load(path.read_text()) or {}
    items = d["items"] if isinstance(d.get("items"), list) else [d]
    items = [i for i in items if isinstance(i, dict) and "spec" in i]
    if not items:
        raise ValueError(f"{path}: no history entry")
    items.sort(key=lambda i: (i.get("metadata") or {}).get("creationTimestamp", ""))
    if len(items) > 1:
        print(f"[note] {path.parent.name}/history.yaml holds {len(items)} entries; using the newest "
              f"({items[-1]['metadata'].get('creationTimestamp', '?')}). Delete the older ones from the cluster "
              f"history so the solver does not see them.", file=sys.stderr)
    return items[-1]["spec"]


def history_name(path):
    """metadata.name of the newest history entry in an archive file (identifies the cluster run)."""
    d = yaml.safe_load(path.read_text()) or {}
    items = d["items"] if isinstance(d.get("items"), list) else [d]
    items = [i for i in items if isinstance(i, dict) and "spec" in i]
    items.sort(key=lambda i: (i.get("metadata") or {}).get("creationTimestamp", ""))
    return (items[-1].get("metadata") or {}).get("name", "") if items else ""


def _json(path):
    import json
    return json.loads(path.read_text()) if path.exists() else {}


def load(results, only):
    entries = []
    for hf in sorted(Path(results).glob("*/history.yaml")):
        run = hf.parent.name
        if run.endswith("-warmup") or (only and run not in only):
            continue
        s = history_spec(hf)
        cr_path = hf.parent / "cr.yaml"
        cr_spec = ((yaml.safe_load(cr_path.read_text()) or {}).get("spec") or {}) if cr_path.exists() else {}
        prof = _json(hf.parent / "transfer_profile.json")
        entries.append({
            "run": run, "hash": run_hash(hf.parent, s), "nodes": int(s["nodes"]),
            "P": quantity(s["throughput"]), "W": quantity(s["totalWork"]),
            "T": quantity(s["trainingSeconds"]), "prov": quantity(s["provisioningSeconds"]),
            "machine": s.get("machineType", ""),
            # inputs of the communication-aware model (CommModel); absent on uninstrumented runs
            "inner": _json(hf.parent / "all_results.json").get("train_runtime"),
            "prof": prof, "dtype": grad_comm_dtype(cr_spec),
            # the series this run belongs to once the gradient dtype is ignored (E3 -> E1, E4 -> E2)
            "base": config_hash({**cr_spec, "pytorchSpec": {}}) if cr_spec else s.get("configHash", ""),
        })
    return entries


# ---------------------------------------------------------------------------
# Communication-aware model (offline prototype; not in the operator)
#
#   wall(n)  = serial(n) + steps(n) * step(n)
#   steps(n) = W / (per-node samples per optimizer step * n)
#   step(n)  = c + d + ar(n)          c = compute, d = data loading, per step and node
#   ar(n)    = 2(n-1) * L + 2(n-1)/n * S / B     (alpha-beta cost of a ring AllReduce; 0 at n = 1)
#
# S is the gradient volume on the wire (halved for a bf16 exchange). L (latency per ring hop,
# summed over the buckets of one step) and 1/B are fitted by least squares on the measured
# AllReduce time per step of multi-node runs; with one multi-node count only B is fitted (L = 0).
# c and d are the measured per-step means; serial = wall - train_runtime (model load, eval, save).
# Every parameter comes from the transfer profiles the operator already collects.
# ---------------------------------------------------------------------------
WIRE_FACTOR = {"fp32": 1.0, "bf16": 0.5}


def _instrumented(e):
    p = e.get("prof") or {}
    return bool(p.get("num_steps")) and e.get("inner") is not None


def _ar_per_step(e):
    p = e["prof"]
    return p["total_allreduce_s"] / p["num_steps"]


def _x(n, grad_bytes):
    """Regressors of ar(n): (ring hops, ring wire bytes in GB)."""
    return 2 * (n - 1), 2 * (n - 1) / n * grad_bytes / 1e9


class CommModel:
    def __init__(self, entries, net_entries=None):
        """entries: runs of the series (compute, data load, serial, work); net_entries: multi-node runs used
        for the network fit (default: the multi-node runs among entries)."""
        es = [e for e in entries if _instrumented(e)]
        if not es:
            raise ValueError("no instrumented runs to fit on")
        avg = lambda xs: sum(xs) / len(xs)
        self.c = avg([e["prof"]["avg_compute_s"] for e in es])
        self.d = avg([e["prof"]["avg_dataload_s"] for e in es])
        p0 = es[0]["prof"]
        self.per_node = p0["batch_size"] * p0["gradient_accumulation_steps"]
        self.grad_bytes = p0["grad_size_bytes"]
        # Wire dtype of the fitted series (one hash, one dtype): the default for predictions of the same series,
        # so a bf16 series is not predicted with fp32 bytes. predict_from_others() passes the dtype explicitly.
        self.dtype = es[0].get("dtype", "fp32")
        self.w = avg([e["W"] for e in es])
        ser = lambda xs: [e["T"] - e["inner"] for e in xs]
        multi = [e for e in es if e["nodes"] > 1]
        single = [e for e in es if e["nodes"] == 1]
        self.serial_multi = avg(ser(multi)) if multi else None
        self.serial_single = avg(ser(single)) if single else None
        net = [e for e in (net_entries if net_entries is not None else multi) if _instrumented(e) and e["nodes"] > 1]
        self.fit_network(net)

    def fit_network(self, net):
        self.net_runs = sorted({e["run"] for e in net})
        rows = [(*_x(e["nodes"], e["prof"]["grad_size_bytes"] * WIRE_FACTOR.get(e["dtype"], 1.0)),
                 _ar_per_step(e)) for e in net]
        self.L, self.inv_b = 0.0, None
        if not rows:
            return
        if len({r[0] for r in rows}) >= 2:              # two parameters need two distinct node counts
            sxx = sum(a * a for a, _, _ in rows); syy = sum(b * b for _, b, _ in rows)
            sxy = sum(a * b for a, b, _ in rows)
            sxt = sum(a * t for a, _, t in rows); syt = sum(b * t for _, b, t in rows)
            det = sxx * syy - sxy * sxy
            if det > 0:
                L = (syy * sxt - sxy * syt) / det
                ib = (sxx * syt - sxy * sxt) / det
                if L >= 0 and ib > 0:
                    self.L, self.inv_b = L, ib
                    return
        # one node count (or a degenerate fit): bandwidth only, through the origin
        self.inv_b = sum(b * t for _, b, t in rows) / sum(b * b for _, b, _ in rows)

    @property
    def bandwidth_mbs(self):
        return 1e3 / self.inv_b if self.inv_b else float("nan")

    def ar(self, n, dtype=None):
        if n <= 1:
            return 0.0
        if self.inv_b is None:
            raise ValueError("no multi-node run to fit the network on")
        hops, gb = _x(n, self.grad_bytes * WIRE_FACTOR.get(dtype or self.dtype, 1.0))
        return hops * self.L + gb * self.inv_b

    def step(self, n, dtype=None):
        return self.c + self.d + self.ar(n, dtype)

    def inner(self, n, dtype=None):
        return self.w / (self.per_node * n) * self.step(n, dtype)

    def serial(self, n):
        if n == 1 and self.serial_single is not None:
            return self.serial_single
        if n > 1 and self.serial_multi is not None:
            return self.serial_multi
        return self.serial_single if self.serial_single is not None else self.serial_multi

    def t(self, n, dtype=None):
        return self.serial(n) + self.inner(n, dtype)

    def describe(self):
        s = lambda v: "-" if v is None else f"{v:.0f}s"
        return (f"c={self.c:.2f}s d={self.d:.3f}s L={self.L * 1e3:.0f}ms/hop B={self.bandwidth_mbs:.0f}MB/s "
                f"serial(1)={s(self.serial_single)} serial(>1)={s(self.serial_multi)}")


def _ape(pred, act):
    return abs(pred - act) / act * 100


def loo(es):
    """Hold out each node count, fit both models on the rest, predict the held-out wall-clock training time
    (what the solver compares with targetTime). The communication-aware model also predicts the inner loop."""
    avg = lambda xs: sum(xs) / len(xs)
    ns = sorted({e["nodes"] for e in es})
    print(f"{'n':>3} {'measured':>9} | {'Amdahl':>8} {'alpha':>7} {'APE':>6} | {'comm':>8} {'APE':>6} | "
          f"{'inner':>8} {'pred':>8} {'APE':>6} | comm fit")
    amd, com, inn = [], [], []
    for n in ns:
        held = [e for e in es if e["nodes"] == n]
        rest = [e for e in es if e["nodes"] != n]
        act = avg([e["T"] for e in held])
        line = f"{n:>3} {fmt(act):>9} | "
        if len({e["nodes"] for e in rest}) >= 2:
            m = Model(rest)
            amd.append(_ape(m.t(n), act))
            line += f"{fmt(m.t(n)):>8} {m.alpha:>7.3f} {amd[-1]:>5.1f}% | "
        else:
            line += f"{'-':>8} {'-':>7} {'-':>6} | "
        try:
            cm = CommModel(rest)
            pred = cm.t(n)
            com.append(_ape(pred, act))
            act_in = [e["inner"] for e in held if e.get("inner")]
            if act_in:
                ai = avg(act_in)
                inn.append(_ape(cm.inner(n), ai))
                tail = f"{fmt(ai):>8} {fmt(cm.inner(n)):>8} {inn[-1]:>5.1f}%"
            else:
                tail = f"{'-':>8} {'-':>8} {'-':>6}"
            line += f"{fmt(pred):>8} {com[-1]:>5.1f}% | {tail} | {cm.describe()}"
        except (ValueError, ZeroDivisionError) as err:
            line += f"{'-':>8} {'-':>6} | {'-':>8} {'-':>8} {'-':>6} | {err}"
        print(line)
    mape = lambda xs: f"{avg(xs):.1f}% over {len(xs)}" if xs else "-"
    print(f"MAPE wall clock: Amdahl {mape(amd)} | comm-aware {mape(com)};  inner loop (comm-aware) {mape(inn)}")
    print("note: a held-out n=1 has no 1-node run in its fit, so the comm-aware model uses the multi-node serial "
          "time there (NCCL start-up included) and overestimates it.")


def predict_from_others(entries, run):
    """Predict one archived run from the other archives, without using any of its own measurements:
    compute, data loading and serial time from the fp32 runs of its series (same model, data and batch),
    the network (L, B) from every other multi-node fp32 run on the same machine type. Returns a dict, or
    raises ValueError when there is nothing to fit on."""
    tgt = [e for e in entries if e["run"] == run]
    if not tgt:
        raise ValueError(f"no archived run {run!r}")
    t = tgt[0]
    series = [e for e in entries if e["base"] == t["base"] and e["dtype"] == "fp32" and e["run"] != run]
    net = [e for e in entries if e["dtype"] == "fp32" and e["nodes"] > 1 and e["run"] != run
           and e["machine"] == t["machine"]]
    if not series:
        raise ValueError(f"no fp32 run of {run}'s series to take compute and data-loading time from")
    cm = CommModel(series, net_entries=net)
    n, dt = t["nodes"], t["dtype"]
    r = {"run": run, "n": n, "dtype": dt, "model": cm, "series_runs": sorted(e["run"] for e in series),
         "pred_wall": cm.t(n, dt), "wall": t["T"], "pred_inner": cm.inner(n, dt), "inner": t.get("inner"),
         "pred_ar": cm.ar(n, dt), "ar": _ar_per_step(t) if _instrumented(t) else None,
         "pred_step": cm.step(n, dt), "step": (t["prof"] or {}).get("avg_step_s")}
    m = Model(series)
    r["amdahl_wall"], r["amdahl_alpha"] = m.t(n), m.alpha
    return r


def predict_run(entries, run):
    """CLI wrapper of predict_from_others (e.g. e3-n2 from E1, e2-n2 from e2-n1 plus the E1 network fit)."""
    try:
        r = predict_from_others(entries, run)
    except ValueError as err:
        sys.exit(f"--predict: {err}")
    cm, n = r["model"], r["n"]
    print(f"predict {run}: n={n}, gradient exchange {r['dtype']}")
    print(f"  series runs (compute, data load, serial): {r['series_runs']}")
    print(f"  network runs (L, B):                      {cm.net_runs}")
    print(f"  fit: {cm.describe()}")
    if r["ar"] is not None:
        print(f"  AllReduce per step: predicted {r['pred_ar']:.2f}s, measured {r['ar']:.2f}s "
              f"({_ape(r['pred_ar'], r['ar']) if n > 1 else 0:.1f}%)")
        print(f"  step time:          predicted {r['pred_step']:.2f}s, measured {r['step']:.2f}s "
              f"({_ape(r['pred_step'], r['step']):.1f}%)")
        print(f"  inner loop:         predicted {fmt(r['pred_inner'])}, measured {fmt(r['inner'])} "
              f"({_ape(r['pred_inner'], r['inner']):.1f}%)")
    print(f"  wall clock:         predicted {fmt(r['pred_wall'])}, measured {fmt(r['wall'])} "
          f"({_ape(r['pred_wall'], r['wall']):.1f}%)")
    print(f"  Amdahl (operator, sees only the fp32 series, alpha={r['amdahl_alpha']:.3f}): predicted "
          f"{fmt(r['amdahl_wall'])} ({_ape(r['amdahl_wall'], r['wall']):.1f}%)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default=str(Path(__file__).resolve().parent.parent / "results"))
    ap.add_argument("--hash", help="config-hash prefix to analyse (default: list the hashes and exit)")
    ap.add_argument("--only", nargs="*", help="restrict to these RUN directories")
    ap.add_argument("--subset", help="comma-separated node counts to fit on, e.g. 1,10")
    ap.add_argument("--target", help="targetTime to evaluate, e.g. 12m")
    ap.add_argument("--max-nodes", type=int, default=10, help="maxNodes of the objective CRs (E-series plan: 10)")
    ap.add_argument("--cost", type=float, default=1.00, help="USD per node-hour (n3-L40x1 = 1.00)")
    ap.add_argument("--loo", action="store_true",
                    help="leave-one-node-count-out prediction error, Amdahl (operator) vs communication-aware model")
    ap.add_argument("--predict", metavar="RUN",
                    help="predict one archived run from the others: its fp32 series (same model, data and batch) "
                         "for compute, data loading and serial time; every other multi-node fp32 run for the network")
    a = ap.parse_args()

    entries = load(a.results, a.only)
    if a.predict:
        predict_run(entries, a.predict)
        return
    hashes = {}
    for e in entries:
        hashes.setdefault(e["hash"], []).append(e)
    if not a.hash:
        for h, es in hashes.items():
            print(f"{h[:12]}  n={sorted({e['nodes'] for e in es})}  runs={[e['run'] for e in es]}")
        return
    match = [h for h in hashes if h.startswith(a.hash)]
    if len(match) != 1:
        sys.exit(f"--hash {a.hash!r} matches {len(match)} config hashes; known: {[h[:12] for h in hashes]}")
    es = hashes[match[0]]
    if a.subset:
        keep = {int(x) for x in a.subset.split(",")}
        es = [e for e in es if e["nodes"] in keep]
    if len({e["nodes"] for e in es}) < 2:
        sys.exit("need history at two or more distinct node counts")

    if a.loo:
        loo(es)
        return

    m = Model(es)
    print(f"fit on n={m.ns} ({len(es)} entries): alpha={m.alpha:.3f}  p/node={m.p_base:.2f} samples/s  "
          f"W={m.w:.0f}  avg provisioning={fmt(m.t_prov)}")
    # The operator's communication-aware model (solver_comm.go, chosen by scalingModel auto when the series
    # carries per-step fields): series = this hash, network = every multi-node run of the same machine type
    # among the loaded entries (any hash, bf16 runs with halved bytes), like estimateCommModel().
    cm, cm_err = None, ""
    try:
        machine = es[0].get("machine")
        net = [e for e in entries if e.get("machine") == machine and e["nodes"] > 1 and _instrumented(e)]
        cm = CommModel(es, net_entries=net)
        print(f"comm-aware: {cm.describe()}  network from {len(cm.net_runs)} runs: {cm.net_runs}")
    except (ValueError, ZeroDivisionError) as err:
        cm_err = str(err)
        print(f"comm-aware: not available ({cm_err}); the operator would fall back to Amdahl")
    ct = lambda n: fmt(cm.t(n)) if cm else "-"
    print(f"{'n':>3} {'eta':>6} {'Amdahl':>11} {'pred cost':>10} {'comm-aware':>11} {'measured':>10}")
    for n in range(1, a.max_nodes + 1):
        got = [e["T"] for e in es if e["nodes"] == n]
        print(f"{n:>3} {eta(n, m.alpha):>6.2f} {fmt(m.t(n)):>11} {'$%.2f' % m.cost(n, a.cost):>10} {ct(n):>11} "
              f"{fmt(sum(got) / len(got)) if got else '-':>10}")
    if a.target:
        tgt = duration_seconds(a.target)
        n = m.pick(tgt, a.max_nodes)
        note = "" if m.t(n) <= tgt else "  (target unreachable: solver falls back to maxNodes)"
        print(f"targetTime {a.target}: Amdahl picks n={n}, predicted {fmt(m.t(n))}, ${m.cost(n, a.cost):.2f}{note}")
        if cm:
            # smallest n in [2, maxNodes] whose predicted training time meets the target, else maxNodes
            n2 = next((k for k in range(2, a.max_nodes + 1) if cm.t(k) <= tgt), a.max_nodes)
            cost = a.cost * n2 * (cm.t(n2) + m.t_prov) / 3600.0
            note = "" if cm.t(n2) <= tgt else "  (target unreachable: solver falls back to maxNodes)"
            print(f"targetTime {a.target}: comm-aware picks n={n2}, predicted {fmt(cm.t(n2))}, ${cost:.2f}{note}"
                  f"  (the operator uses this model when scalingModel is auto and the series has per-step fields)")


if __name__ == "__main__":
    main()
