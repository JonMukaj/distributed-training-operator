#!/usr/bin/env python3
"""Write three one-off DistributedTraining CRs that run script/nccl_algo_probe.py on two GPU nodes:
  nccl-probe-default   NCCL chooses the algorithm
  nccl-probe-ring      NCCL_ALGO=Ring
  nccl-probe-tree      NCCL_ALGO=Tree
  nccl-probe-ll32      32 MiB (one bucket), NCCL's protocol choice
  nccl-probe-simple32  32 MiB, NCCL_PROTO=Simple
  nccl-probe-ll32-tuning, nccl-probe-simple32-tuning  as above, with NCCL_DEBUG_SUBSYS=TUNING
Each CR copies the e1-n2 CR (same image, flavor, PVC), so the nodes match the training runs. The probe
writes no all_results.json, so no history entry is created. Apply one at a time (each provisions a 2-node
group), read the kernel names from the master pod log, then delete the CR.

    script/venv/bin/python script/nccl_probe_crs.py            # writes ~/nccl-probe/*.yaml
"""
import argparse
import base64
import copy
import sys
from pathlib import Path

import re

import yaml

HERE = Path(__file__).resolve().parent
SAMPLE = HERE.parent / "operator/config/samples/training_v1_distributedtraining_hyperstack_gpu.yaml"
# name -> (extra env, message size in MiB). Sizes: 1546 = the whole gradient, 32 = one DDP bucket of
# Pythia-410M (measured 2026-12-08: 36 of 38 buckets are 32.0-32.05 MiB; the 25 MiB default cap is overshot
# because a bucket closes only after it passes the cap; transfer_profile.json records the real sizes as
# allreduce_bucket_bytes).
VARIANTS = {
    "default": ({}, 1546),
    "ring":    ({"NCCL_ALGO": "Ring"}, 1546),
    "tree":    ({"NCCL_ALGO": "Tree"}, 1546),
    "ll32":    ({}, 32),                        # bucket size, NCCL's own protocol choice
    "simple32": ({"NCCL_PROTO": "Simple"}, 32), # bucket size, forced Simple protocol
    # Same two cases with the TUNING debug subsystem, to see which protocol NCCL reports choosing.
    "ll32-tuning":     ({"NCCL_DEBUG_SUBSYS": "TUNING"}, 32),
    "simple32-tuning": ({"NCCL_PROTO": "Simple", "NCCL_DEBUG_SUBSYS": "TUNING"}, 32),
}
NUMERIC = re.compile(r"^[+-]?(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?$")


class Dumper(yaml.SafeDumper):
    """Quote every string that looks like a number (e.g. learningRate "2e-5"). PyYAML would write it bare,
    and the API server then rejects it: the field must be a string."""


def _str(dumper, value):
    style = '"' if NUMERIC.match(value) else None
    return dumper.represent_scalar("tag:yaml.org,2002:str", value, style=style)


Dumper.add_representer(str, _str)


def base_cr():
    for d in yaml.safe_load_all(SAMPLE.read_text()):
        if d and d.get("metadata", {}).get("labels", {}).get("experiment") == "e1-n2":
            return d
    sys.exit("e1-n2 CR not found in the sample file")


def command(script_b64, mib):
    # The script travels inside the CR (base64), so no image rebuild is needed.
    return ["sh", "-c",
            f"echo {script_b64} | base64 -d > /tmp/nccl_algo_probe.py && "
            "torchrun --nproc_per_node=1 --nnodes=$(WORLD_SIZE) --node_rank=$(RANK) "
            f"--master_addr=$(MASTER_ADDR) --master_port=23456 /tmp/nccl_algo_probe.py --mib {mib} --iters 20"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(Path.home() / "nccl-probe"))
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    b64 = base64.b64encode((HERE / "nccl_algo_probe.py").read_bytes()).decode()
    for variant, (extra_env, mib) in VARIANTS.items():
        cr = copy.deepcopy(base_cr())
        name = f"nccl-probe-{variant}"
        cr["metadata"] = {"name": name, "labels": {"experiment": name, "series": "probe"}}
        cr["spec"].pop("objective", None)
        cr["spec"]["hardware"]["nodePoolName"] = f"dj-probe-{variant[0]}"   # <= 20 chars, unique per CR
        cr["spec"]["topology"] = {"nodes": 2, "processesPerNode": 1}
        ps = cr["spec"]["pytorchSpec"]
        ps["command"] = command(b64, mib)
        env = [{"name": "NCCL_DEBUG", "value": "INFO"}]
        env += [{"name": k, "value": v} for k, v in extra_env.items()]
        ps["env"] = env
        path = out / f"{name}.yaml"
        path.write_text(yaml.dump(cr, Dumper=Dumper, sort_keys=False))
        print(f"wrote {path}")


if __name__ == "__main__":
    main()
