import argparse
import json
from typing import List, Tuple

import torch
import torch.nn.functional as F

from .mqar_data import MQARConfig, make_loaders
from .lowrank_model import LowRankConfig, LowRankAttentionModel


def device_auto(name: str) -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def eval_kv_levels(
    genome: torch.Tensor,
    kv_levels: List[int],
    d_model: int,
    n_layers: int,
    n_heads: int,
    rank: int,
    batches_per_kv: int,
    seeds: List[int],
    device: torch.device,
    args_tanh_scale: float,
    args_evolve_embed: bool,
    args_emb_rank: int,
) -> Tuple[dict, dict]:
    max_kv = max(kv_levels)
    model_cfg = LowRankConfig(
        vocab_size=4 * max_kv + 1,
        seq_len=4 * max_kv,
        d_model=d_model,
        n_layers=n_layers,
        n_heads=n_heads,
        rank=rank,
        tanh_scale=args_tanh_scale,
        evolve_embed=args_evolve_embed,
        emb_rank=args_emb_rank,
    )
    model = LowRankAttentionModel(model_cfg, device=device)
    with torch.no_grad():
        model.set_genome(genome.to(device))

    accs = {}
    nlls = {}
    for kv in kv_levels:
        total_correct = 0
        total_count = 0
        total_ce = 0.0
        total_tokens = 0
        for sd in seeds:
            cfg = MQARConfig(
                num_train_examples=10_000,
                num_test_examples=3_000,
                num_kv_pairs=kv,
                batch_size=128,
                seed=sd,
            )
            _, test_loader = make_loaders(cfg)
            b = 0
            for x, y, start_a in test_loader:
                if b >= batches_per_kv:
                    break
                b += 1
                x = x.to(device)
                y = y.to(device)
                with torch.no_grad():
                    logits = model(x)
                    sa = start_a[0].item()
                    logits_a = logits[:, sa:, : 4 * kv + 1]
                    target_a = y[:, sa:]
                    ce = F.cross_entropy(
                        logits_a.reshape(-1, 4 * kv + 1),
                        target_a.reshape(-1),
                        ignore_index=-100,
                        reduction="sum",
                    )
                    pred = logits_a.argmax(dim=-1)
                    mask = target_a != -100
                    correct = ((pred == target_a) & mask).sum().item()
                    count = int(mask.sum().item())
                total_ce += float(ce.item())
                total_tokens += count
                total_correct += int(correct)
                total_count += count
        acc = total_correct / max(1, total_count)
        nll = total_ce / max(1, total_tokens)
        accs[kv] = acc
        nlls[kv] = nll
    return accs, nlls


def main():
    ap = argparse.ArgumentParser(description="Evaluate a saved low-rank CMA-ES genome on MQAR")
    ap.add_argument("--genome", type=str, required=True, help="Path to best_genome.pt")
    ap.add_argument("--kv_levels", type=str, default="16,64", help="Comma-separated kv levels, e.g., 16,64,256,512")
    ap.add_argument("--d_model", type=int, default=128)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--heads", type=int, default=2)
    ap.add_argument("--rank", type=int, default=8)
    ap.add_argument("--batches_per_kv", type=int, default=64)
    ap.add_argument("--seeds", type=str, default="1234,1235,1236")
    ap.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "mps", "cuda"])
    ap.add_argument("--out_json", type=str, default="")
    ap.add_argument("--tanh_scale", type=float, default=0.7)
    ap.add_argument("--evolve_embed", action="store_true")
    ap.add_argument("--emb_rank", type=int, default=0)
    args = ap.parse_args()

    dev = device_auto(args.device)
    kvs = [int(x) for x in args.kv_levels.split(",") if x]
    seeds = [int(x) for x in args.seeds.split(",") if x]
    genome = torch.load(args.genome, map_location="cpu")

    accs, nlls = eval_kv_levels(
        genome=genome,
        kv_levels=kvs,
        d_model=args.d_model,
        n_layers=args.layers,
        n_heads=args.heads,
        rank=args.rank,
        batches_per_kv=args.batches_per_kv,
        seeds=seeds,
        device=dev,
        args_tanh_scale=args.tanh_scale,
        args_evolve_embed=args.evolve_embed,
        args_emb_rank=args.emb_rank,
    )

    # Print concise one-liners per kv
    print("Eval summary (per kv):")
    for kv in kvs:
        acc = accs[kv]
        nll = nlls[kv]
        ppl = float(torch.exp(torch.tensor(nll)).item())
        print(f"kv={kv}: acc={acc*100:.2f}% nll={nll:.5f} ppl={ppl:.2f} seeds={len(seeds)} batches={args.batches_per_kv}")

    if args.out_json:
        with open(args.out_json, "w") as f:
            json.dump({"accs": accs, "nlls": nlls}, f, indent=2)


if __name__ == "__main__":
    main()
