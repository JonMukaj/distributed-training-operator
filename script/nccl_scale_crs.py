#!/usr/bin/env python3
"""Write one DistributedTraining CR per node count that runs script/nccl_scale_probe.py on N GPU nodes:
nccl-scale-n2, -n5, -n7, -n10. Each copies the e1-n2 CR (same image, flavor, PVC), sets NCCL_DEBUG=INFO and
NCCL_DEBUG_SUBSYS=TUNING, and carries the probe script base64-encoded, so no image rebuild is needed.

The probe prints lines starting with SCALEPROBE on the master. Pod logs are not archived and the pods go with
the nodes: follow the master log into results/nccl-scale-n<N>/master.log while the job runs. The probe writes
no all_results.json; if a history entry appears for a probe CR anyway (the collector reads fixed paths on the
shared PVC), delete it before any objective run.

    script/venv/bin/python script/nccl_scale_crs.py            # writes script/nccl-probe/nccl-scale-n*.yaml
"""
import argparse
import base64
import copy
from pathlib import Path

import yaml

import nccl_probe_crs as base

HERE = Path(__file__).resolve().parent


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(HERE / "nccl-probe"))
    ap.add_argument("--nodes", type=int, nargs="*", default=[2, 5, 7, 10])
    ap.add_argument("--iters", type=int, default=10)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    b64 = base64.b64encode((HERE / "nccl_scale_probe.py").read_bytes()).decode()
    for n in a.nodes:
        cr = copy.deepcopy(base.base_cr())
        name = f"nccl-scale-n{n}"
        cr["metadata"] = {"name": name, "labels": {"experiment": name, "series": "probe"}}
        cr["spec"].pop("objective", None)
        cr["spec"]["hardware"]["nodePoolName"] = f"dj-scale-n{n}"          # <= 20 characters
        cr["spec"]["topology"] = {"nodes": n, "processesPerNode": 1}
        ps = cr["spec"]["pytorchSpec"]
        ps["command"] = ["sh", "-c",
                         f"echo {b64} | base64 -d > /tmp/nccl_scale_probe.py && "
                         "torchrun --nproc_per_node=1 --nnodes=$(WORLD_SIZE) --node_rank=$(RANK) "
                         "--master_addr=$(MASTER_ADDR) --master_port=23456 /tmp/nccl_scale_probe.py "
                         f"--iters {a.iters}"]
        ps["env"] = [{"name": "NCCL_DEBUG", "value": "INFO"}, {"name": "NCCL_DEBUG_SUBSYS", "value": "TUNING"}]
        path = out / f"{name}.yaml"
        path.write_text(yaml.dump(cr, Dumper=base.Dumper, sort_keys=False))
        print(f"wrote {path}")


if __name__ == "__main__":
    main()
