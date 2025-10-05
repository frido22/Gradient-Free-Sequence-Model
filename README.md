No‑Grad CMA‑ES MQAR Runner (Mac‑friendly)

What this adds
- Synthetic MQAR data generator consistent with the hack baseline: seq_len=4*kv, vocab=4*kv+1.
- Small attention‑only model with low‑rank Q/K/V/O and low‑rank classifier head.
- Pure CMA‑ES evolution loop (no gradient descent) to optimize the model genome.
- MPS support for Apple Silicon (M‑series); falls back to CPU if needed.

Layout
- `evolve/mqar_data.py`: MQAR dataset + dataloaders.
- `evolve/lowrank_model.py`: attention‑only model with low‑rank projections.
- `evolve/cma_runner.py`: CMA‑ES ask/tell loop, curriculum over kv.

Prereqs
- Python 3.10+
- PyTorch (CPU or MPS build for Apple Silicon)
- pycma: `pip install cma`

Quick start (Mac M‑series)
1) Install deps: `pip install torch cma`
2) Run evolution:
   `python -m evolve.cma_runner --kv_levels 16,64 --d_model 192 --layers 2 --heads 2 --rank 8 --popsize 16 --generations 80`

Notes
- Device: uses MPS if available, else CPU.
- Fitness: mean accuracy over current unlocked kv levels (starts with 16,64; unlocks 256/512 by thresholds).
- No gradients are used anywhere; the genome directly sets network weights.
- Checkpoints/logs in `runs/cma_lowrank/` (best genome saved as `best_genome.pt`).

Changing difficulty
- Start smaller for laptops: `--kv_levels 16` and `--batches_per_kv 4`.
- Increase `--generations` for better solutions; parallelize across machines by sharding generations.

