import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np
from dataclasses import dataclass
from typing import Tuple


@dataclass
class MQARConfig:
    num_train_examples: int = 100_000
    num_test_examples: int = 3_000
    num_kv_pairs: int = 16
    batch_size: int = 256
    seed: int = 37
    # sequence/vocab spec follows the hack baseline
    # seq_len = 4 * kv, vocab_size = 4 * kv + 1

    @property
    def seq_len(self) -> int:
        return 4 * self.num_kv_pairs

    @property
    def vocab_size(self) -> int:
        return 4 * self.num_kv_pairs + 1  # 0 is PAD/placeholder


class MQARDataset(Dataset):
    """
    Synthetic MQAR dataset.

    Sequence layout (length 4*kv):
    - facts (2*kv tokens): [k1, v1, k2, v2, ..., k_kv, v_kv]
      where keys are 1..kv, values are (kv+1)..(2kv). Mapping is identity.
    - queries (kv tokens): q_j = 2kv + key_id (i.e., query token for key_id)
    - answers (kv tokens): placeholder 0 in inputs; labels set to true value token (kv+key_id)

    Accuracy is computed on the last kv answer positions only.
    """

    def __init__(self, cfg: MQARConfig, split: str = "train"):
        assert split in {"train", "test"}
        self.cfg = cfg
        self.split = split
        self.rng = np.random.default_rng(cfg.seed + (0 if split == "train" else 1))
        self.size = cfg.num_train_examples if split == "train" else cfg.num_test_examples

    def __len__(self):
        return self.size

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        kv = self.cfg.num_kv_pairs
        seq_len = self.cfg.seq_len

        # Choose query keys (allow repetition) uniformly from 1..kv
        query_keys = self.rng.integers(low=1, high=kv + 1, size=kv, endpoint=False)

        # Build sequence
        x = np.zeros(seq_len, dtype=np.int64)
        y = np.zeros(seq_len, dtype=np.int64)

        # Facts: identity mapping key i -> value (kv + i)
        # We can permute fact order for challenge
        fact_keys = np.arange(1, kv + 1)
        self.rng.shuffle(fact_keys)
        # fill facts region
        for j, k in enumerate(fact_keys):
            x[2 * j] = k
            x[2 * j + 1] = kv + k
        # Queries region
        start_q = 2 * kv
        for j, k in enumerate(query_keys):
            x[start_q + j] = 2 * kv + k  # query token for key k

        # Answers region: inputs are placeholders 0; targets are true values
        start_a = 3 * kv
        for j, k in enumerate(query_keys):
            x[start_a + j] = 0
            y[start_a + j] = kv + k

        # For all other positions, set target to ignore index (-100)
        ignore = -100
        y[:start_a] = ignore

        return torch.from_numpy(x), torch.from_numpy(y), torch.tensor(start_a, dtype=torch.int64)


def make_loaders(cfg: MQARConfig, num_workers: int = 0) -> Tuple[DataLoader, DataLoader]:
    train_ds = MQARDataset(cfg, split="train")
    test_ds = MQARDataset(cfg, split="test")
    collate = lambda batch: (
        torch.stack([b[0] for b in batch], dim=0),
        torch.stack([b[1] for b in batch], dim=0),
        torch.stack([b[2] for b in batch], dim=0),
    )
    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=False,
        collate_fn=collate,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=False,
        collate_fn=collate,
    )
    return train_loader, test_loader

