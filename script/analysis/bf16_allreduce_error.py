"""bf16 AllReduce rounding error vs node count, on real Pythia-410M gradients.

Per simulated rank r: gradient of the LM loss on its own WikiText-103 test blocks (bf16 autocast, fp32 params,
as in training), mean over K micro-batches of B blocks. A fixed random 4% of all gradient elements is kept.
Reductions compared against the exact mean (fp64):
  fp32      : each rank divides by n in fp32, sequential fp32 sum (DDP default; NCCL ring order)
  thesis    : bf16(g/n) per rank, sum in bf16 rounding after every addition (finetune.py allreduce_hook)
  stock     : bf16(g) then /n in bf16, same bf16 sum (torch bf16_compress_hook)
  *_tree    : same, but pairwise (balanced tree) summation order instead of sequential
  floor     : bf16(exact mean), the rounding of the result alone (unavoidable once the result is bf16)
NCCL 2.20.5 rounds bf16 sums to bf16 after each addition (review report 10); torch bf16 + on CUDA computes in
fp32 and rounds to nearest even, the same rounding.

Run (local GPU, ~2 min): script/venv/bin/python script/analysis/bf16_allreduce_error.py
Result 2026-12-08 (RTX 4060, torch 2.4.1, 16.2M sampled elements, 16 blocks of 512 tokens per rank):
relative L2 error of the averaged gradient, bf16 floor 1.7e-3 at every n;
  thesis hook, sequential (ring) order: 2.34e-3 (n=2), 2.80e-3 (5), 3.11e-3 (7), 3.44e-3 (10)
  thesis hook, pairwise (tree) order:  2.34e-3 (n=2), 2.75e-3 (5), 2.62e-3 (7), 2.80e-3 (10)
  stock bf16_compress_hook: within 0.2e-3 of the thesis hook; identical at n = 2, 4, 8 (exact division)
  fp32 path: < 1e-7.  cosine(thesis, exact) at n=10: 0.999994.
Sampling noise for scale: one rank's gradient differs from the n-rank mean by 64 % (n=2) to 95 % (n=10).
"""
import sys, torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

REV = "9879c9b5f8bea9051dcb0e68dff21493d67e9d4f"
NMAX, K, B, FRAC = 10, 8, 2, 0.04
dev = "cuda"
torch.manual_seed(0)

tok = AutoTokenizer.from_pretrained("EleutherAI/pythia-410m", revision=REV)
ds = load_dataset("wikitext", "wikitext-103-raw-v1", split="test").filter(lambda ex: ex["text"].strip() != "")
stream = []
for t in ds["text"]:
    stream.extend(tok(t, add_special_tokens=False)["input_ids"] + [tok.eos_token_id])
blocks = torch.tensor(stream[: (len(stream) // 512) * 512]).view(-1, 512)
assert blocks.shape[0] >= NMAX * K * B, blocks.shape

model = AutoModelForCausalLM.from_pretrained("EleutherAI/pythia-410m", revision=REV).to(dev)
params = [p for p in model.parameters() if p.requires_grad]
g = torch.Generator().manual_seed(1)
idx = [torch.randperm(p.numel(), generator=g)[: max(1, int(p.numel() * FRAC))].to(dev) for p in params]

grads = []
for r in range(NMAX):
    model.zero_grad(set_to_none=False)
    for k in range(K):
        x = blocks[(r * K + k) * B:(r * K + k + 1) * B].to(dev)
        with torch.autocast(dev, dtype=torch.bfloat16):
            loss = model(input_ids=x, labels=x).loss / K
        loss.backward()
    grads.append(torch.cat([p.grad.flatten()[i] for p, i in zip(params, idx)]).float().cpu())
    print(f"rank {r} done, {grads[-1].numel()} elements", file=sys.stderr)
del model
torch.cuda.empty_cache()


def seq_sum(xs):
    acc = xs[0].clone()
    for x in xs[1:]:
        acc = acc + x          # in the inputs' dtype: bf16 rounds after every addition
    return acc


def tree_sum(xs):
    xs = list(xs)
    while len(xs) > 1:
        xs = [xs[i] + xs[i + 1] if i + 1 < len(xs) else xs[i] for i in range(0, len(xs), 2)]
    return xs[0]


def rel(a, exact):
    d = a.double() - exact
    return (d.norm() / exact.norm()).item()


print("n  floor     fp32      thesis    thesis_tree  stock     stock_tree  (relative L2 error vs exact mean)")
for n in range(2, NMAX + 1):
    G = [x.to(dev) for x in grads[:n]]
    exact = torch.stack([x.double() for x in G]).sum(0) / n
    thesis = [(x / n).to(torch.bfloat16) for x in G]
    stock = [x.to(torch.bfloat16).div(n) for x in G]
    row = {
        "floor": rel(exact.to(torch.bfloat16), exact),
        "fp32": rel(seq_sum([x / n for x in G]), exact),
        "thesis": rel(seq_sum(thesis), exact),
        "thesis_tree": rel(tree_sum(thesis), exact),
        "stock": rel(seq_sum(stock), exact),
        "stock_tree": rel(tree_sum(stock), exact),
    }
    print(f"{n:<2} " + "  ".join(f"{v:.2e}" for v in row.values()))
    if n == NMAX:
        cos = torch.nn.functional.cosine_similarity(seq_sum(thesis).double(), exact, dim=0).item()
        print(f"cosine(thesis, exact) at n={n}: {cos:.8f}")
# how different the ranks' gradients are (cancellation makes the bf16 sum harder)
G = torch.stack(grads[:NMAX])
mean = G.mean(0)
print(f"||mean|| / mean_r ||g_r|| at n={NMAX}: {(mean.norm() / G.norm(dim=1).mean()).item():.3f}")
# sampling noise for scale: how far one rank's gradient is from the n-rank mean
for n in (2, NMAX):
    Gn = torch.stack(grads[:n]).double()
    m = Gn.mean(0)
    print(f"n={n}: mean_r ||g_r - mean|| / ||mean|| = {((Gn - m).norm(dim=1) / m.norm()).mean().item():.3f}")
