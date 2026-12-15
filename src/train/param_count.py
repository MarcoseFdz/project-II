"""Trainable parameter count for arms 0, A and B (LoRA on evoformer pair_stack)."""
import os
import sys

import torch
import torch.nn as nn

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "openfold"))
from openfold.config import model_config
from openfold.model.model import AlphaFold
from openfold.utils.import_weights import import_openfold_weights_

CKPT = os.path.join(ROOT, "openfold/resources/openfold_params/finetuning_no_templ_ptm_1.pt")
PRESET, RANK, ALPHA = "finetuning_no_templ_ptm", 8, 16


def in_pair_stack(name):
    p = name.split(".")
    return len(p) >= 4 and p[0] == "evoformer" and p[1] == "blocks" and p[3] == "pair_stack"


class LoRALinear(nn.Module):
    def __init__(self, base, rank, alpha):
        super().__init__()
        self.base = base
        self.scale = alpha / rank
        self.lora_A = nn.Parameter(torch.empty(rank, base.in_features))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, rank))
        nn.init.kaiming_uniform_(self.lora_A, a=5 ** 0.5)

    def forward(self, x):
        return self.base(x) + (x @ self.lora_A.t() @ self.lora_B.t()) * self.scale

    @property
    def weight(self):
        return self.base.weight

    @property
    def bias(self):
        return self.base.bias


def build(arm):
    model = AlphaFold(model_config(PRESET))
    import_openfold_weights_(model, torch.load(CKPT, map_location="cpu"))
    if arm == "B":
        lin = [n for n, m in model.named_modules() if isinstance(m, nn.Linear) and in_pair_stack(n)]
        targets = [(n, cn, m, c) for n, m in model.named_modules() if in_pair_stack(n)
                   for cn, c in m.named_children() if isinstance(c, nn.Linear)]
        print(f"LoRA targets ({len(targets)}):")
        for n, cn, m, c in targets:
            print(f"  {n}.{cn}  ({c.in_features}->{c.out_features})")
            setattr(m, cn, LoRALinear(c, RANK, ALPHA))
        lora = [n for n, m in model.named_modules() if isinstance(m, LoRALinear)]
        print(f"check: nn.Linear under pair_stack={len(lin)} wrapped={len(lora)} "
              f"match={len(lin) == len(lora) == len(targets)} "
              f"all_under_pair_stack={all(in_pair_stack(n) for n in lora)}")
    for n, p in model.named_parameters():
        p.requires_grad = arm == "A" or (arm == "B" and ".lora_" in n)
    return model


def main():
    rows = []
    for arm in ["0", "A", "B"]:
        model = build(arm)
        tr = sum(p.numel() for p in model.parameters() if p.requires_grad)
        tot = sum(p.numel() for p in model.parameters())
        rows.append((arm, tr, tot, 100.0 * tr / tot))
        del model
    print(f"{'arm':<5}{'trainable':>16}{'total':>16}{'percent':>10}")
    for arm, tr, tot, pct in rows:
        print(f"{arm:<5}{tr:>16,}{tot:>16,}{pct:>9.4f}%")


if __name__ == "__main__":
    main()
