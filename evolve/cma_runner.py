import argparse
import json
import os
from dataclasses import asdict
from typing import List, Tuple

import torch
import torch.nn.functional as F

from .mqar_data import MQARConfig, make_loaders
from .lowrank_model import LowRankConfig, LowRankAttentionModel


def device_auto() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    elif torch.cuda.is_available():
        return torch.device("cuda")
    else:
        return torch.device("cpu")


def eval_candidate(
    genome: torch.Tensor,
    model_cfg: LowRankConfig,
    kv_levels: List[int],
    seeds: List[int],
    batches_per_kv: int,
    batch_size_override: int = None,
    device: torch.device = None,
) -> Tuple[float, dict]:
    """Return mean cross-entropy loss (fitness) and a metrics dict.

    We evaluate multiple kv levels and multiple seeds. For each (kv, seed), we
    run up to `batches_per_kv` batches on the test set.
    Fitness for CMA-ES is the mean cross-entropy over all answer tokens; lower is better.
    We also compute accuracy for reporting and curriculum gating.
    """
    device = device or (torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu"))
    # model seq_len/vocab must match the max kv in this eval
    max_kv = max(kv_levels)
    model_cfg = LowRankConfig(
        vocab_size=4 * max_kv + 1,
        seq_len=4 * max_kv,
        d_model=model_cfg.d_model,
        n_layers=model_cfg.n_layers,
        n_heads=model_cfg.n_heads,
        rank=model_cfg.rank,
        rope=False,
        tanh_scale=model_cfg.tanh_scale,
        evolve_embed=model_cfg.evolve_embed,
        emb_rank=model_cfg.emb_rank,
    )
    model = LowRankAttentionModel(model_cfg, device=device)
    with torch.no_grad():
        model.set_genome(genome.to(device))

    kv_to_acc: List[Tuple[int, float]] = []
    kv_to_ce: List[Tuple[int, float]] = []
    all_ce_sum = 0.0
    all_ce_count = 0
    for kv in kv_levels:
        acc_sum = 0.0
        acc_count = 0
        ce_sum = 0.0
        ce_count = 0
        for sd in seeds:
            # Build loaders for this kv/seed
            cfg = MQARConfig(
                num_train_examples=10_000,
                num_test_examples=3_000,
                num_kv_pairs=kv,
                batch_size=batch_size_override or 128,
                seed=sd,
            )
            _, test_loader = make_loaders(cfg)
            b_done = 0
            for x, y, start_a in test_loader:
                if b_done >= batches_per_kv:
                    break
                b_done += 1
                x = x.to(device)
                y = y.to(device)
                with torch.no_grad():
                    logits = model(x)
                    sa = start_a[0].item()
                    logits_a = logits[:, sa:, : 4 * kv + 1]
                    target_a = y[:, sa:]
                    # Cross-entropy over answer tokens
                    ce = F.cross_entropy(
                        logits_a.reshape(-1, 4 * kv + 1),
                        target_a.reshape(-1),
                        ignore_index=-100,
                        reduction="sum",
                    )
                    # Accuracy for reporting
                    with torch.no_grad():
                        pred = logits_a.argmax(dim=-1)
                        mask = target_a != -100
                        correct = ((pred == target_a) & mask).sum().item()
                        count = mask.sum().item()
                    ce_sum += float(ce.item())
                    ce_count += int(mask.sum().item())
                    acc_sum += float(correct)
                    acc_count += int(count)
        acc = (acc_sum / max(1, acc_count)) if acc_count > 0 else 0.0
        ce_avg = (ce_sum / max(1, ce_count)) if ce_count > 0 else float("inf")
        kv_to_acc.append((kv, acc))
        kv_to_ce.append((kv, ce_avg))
        all_ce_sum += ce_sum
        all_ce_count += ce_count
    mean_ce = float(all_ce_sum / max(1, all_ce_count)) if all_ce_count > 0 else float("inf")
    mean_acc = float(sum(a for _, a in kv_to_acc) / max(1, len(kv_to_acc)))
    info = {"mean_acc": mean_acc, "accs": kv_to_acc, "nlls": kv_to_ce}
    return mean_ce, info


def main():
    parser = argparse.ArgumentParser(description="Pure CMA-ES low-rank evolution on MQAR (no gradients)")
    parser.add_argument("--kv_levels", type=str, default="16,64", help="Comma-separated kv levels to start with (curriculum expands)")
    parser.add_argument("--d_model", type=int, default=192)
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--heads", type=int, default=2)
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--popsize", type=int, default=16)
    parser.add_argument("--generations", type=int, default=80)
    parser.add_argument("--batches_per_kv", type=int, default=8)
    parser.add_argument("--outdir", type=str, default="runs/cma_lowrank")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--unlock256_at", type=float, default=0.98)
    parser.add_argument("--unlock512_at", type=float, default=0.95)
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "mps", "cuda"], help="Force device selection")
    parser.add_argument("--sigma0", type=float, default=0.2, help="Initial CMA-ES sigma (step size)")
    parser.add_argument("--tanh_scale", type=float, default=0.7, help="Scale for tanh on low-rank factors")
    parser.add_argument("--evolve_embed", action="store_true", help="Include low-rank token embeddings in genome")
    parser.add_argument("--emb_rank", type=int, default=0, help="Embedding rank (0->use rank)")
    args = parser.parse_args()

    os.makedirs(args.outdir, exist_ok=True)

    # model cfg skeleton (seq/vocab filled per eval)
    model_cfg = LowRankConfig(
        vocab_size=0,
        seq_len=0,
        d_model=args.d_model,
        n_layers=args.layers,
        n_heads=args.heads,
        rank=args.rank,
        tanh_scale=args.tanh_scale,
        evolve_embed=args.evolve_embed,
        emb_rank=args.emb_rank,
    )

    # CMA-ES setup
    try:
        import cma  # type: ignore
    except Exception as e:
        raise SystemExit(
            "Please install pycma (pip install cma) to run this script. Error: " + str(e)
        )

    torch.manual_seed(args.seed)
    kv_initial = [int(x) for x in args.kv_levels.split(",") if x]
    # Track curriculum unlocking
    unlocked = sorted(set(kv_initial))

    # genome dimension
    dummy_cfg = LowRankConfig(
        vocab_size=4 * max(unlocked) + 1,
        seq_len=4 * max(unlocked),
        d_model=args.d_model,
        n_layers=args.layers,
        n_heads=args.heads,
        rank=args.rank,
        tanh_scale=args.tanh_scale,
        evolve_embed=args.evolve_embed,
        emb_rank=args.emb_rank,
    )
    # choose device
    dev = device_auto() if args.device == "auto" else torch.device(args.device)
    dummy_model = LowRankAttentionModel(dummy_cfg, device=dev)
    dim = dummy_model.genome_size()

    # CMA initial mean and sigma
    x0 = 0.01 * torch.randn(dim).numpy()
    es = cma.CMAEvolutionStrategy(x0, args.sigma0, {
        'popsize': args.popsize,
        'CMA_diagonal': True,
        'seed': args.seed,
        'tolfun': 1e-12,
        'tolx': 1e-12,
        'verb_disp': 0,
        'verb_log': 0,
    })

    best = {"fitness": float("inf"), "genome": None, "accs": None, "nlls": None, "unlocked": list(unlocked), "best_mean_acc": 0.0}

    for gen in range(args.generations):
        solutions = es.ask()
        fitnesses = []
        infos = []
        for s in solutions:
            z = torch.tensor(s, dtype=torch.float32)
            mean_ce, info = eval_candidate(
                genome=z,
                model_cfg=model_cfg,
                kv_levels=unlocked,
                seeds=[args.seed, args.seed + 1, args.seed + 2],
                batches_per_kv=args.batches_per_kv,
                device=dev,
            )
            # Lower cross-entropy is better; CMA-ES minimizes fitness
            fitness = mean_ce
            fitnesses.append(fitness)
            infos.append(info)

        es.tell(solutions, fitnesses)

        # track best in this generation
        gen_best_idx = int(torch.tensor(fitnesses).argmin().item())
        gen_best_fit = fitnesses[gen_best_idx]
        gen_best_z = torch.tensor(solutions[gen_best_idx], dtype=torch.float32)
        gen_best_info = infos[gen_best_idx]

        # unlock curriculum levels by thresholds
        if 64 not in unlocked and 16 in unlocked and gen_best_info["mean_acc"] >= 0.99:
            unlocked.append(64)
            unlocked.sort()
        if 256 not in unlocked and 64 in unlocked and gen_best_info["mean_acc"] >= args.unlock256_at:
            unlocked.append(256)
            unlocked.sort()
        if 512 not in unlocked and 256 in unlocked and gen_best_info["mean_acc"] >= args.unlock512_at:
            unlocked.append(512)
            unlocked.sort()

        if gen_best_fit < best["fitness"]:
            best.update({
                "fitness": gen_best_fit,
                "genome": gen_best_z.cpu().numpy().tolist(),
                "accs": gen_best_info["accs"],
                "nlls": gen_best_info["nlls"],
                "unlocked": list(unlocked),
                "best_mean_acc": float(gen_best_info["mean_acc"]),
            })
            # save checkpoint
            with open(os.path.join(args.outdir, "best.json"), "w") as f:
                json.dump({
                    "best_fitness_nll": best["fitness"],
                    "accs": best["accs"],
                    "nlls": best["nlls"],
                    "unlocked": best["unlocked"],
                    "model_cfg": asdict(model_cfg),
                    "best_mean_acc": best["best_mean_acc"],
                    "best_mean_acc_percent": 100.0 * best["best_mean_acc"],
                }, f, indent=2)
            torch.save(torch.tensor(best["genome"], dtype=torch.float32), os.path.join(args.outdir, "best_genome.pt"))

        # save generation summary
        with open(os.path.join(args.outdir, f"gen_{gen:04d}.txt"), "w") as f:
            f.write(f"gen {gen} best_nll {gen_best_fit:.5f} mean_acc {gen_best_info['mean_acc']:.4f} ({gen_best_info['mean_acc']*100:.2f}%) unlocked {unlocked}\n")
            # format per-kv accuracies as percent for readability
            acc_pct = [(kv, round(acc * 100.0, 2)) for kv, acc in gen_best_info['accs']]
            f.write(f"per-kv accs% (best): {acc_pct}\n")
            f.write(f"per-kv nlls (best): {gen_best_info['nlls']}\n")

        # print concise per-iteration summary to console
        print(
            f"gen {gen}: best_nll {gen_best_fit:.5f}, mean_acc {gen_best_info['mean_acc']*100:.2f}%, unlocked {unlocked}"
        )

    print(
        f"Done. Best NLL: {best['fitness']:.5f}, best_mean_acc: {best['best_mean_acc']*100:.2f}%, unlocked: {best['unlocked']}"
    ) 


if __name__ == "__main__":
    main()
