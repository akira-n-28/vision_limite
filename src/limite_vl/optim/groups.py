"""Partizione dei parametri di Violetto verificata sulla fixture del job 29378.
Ogni parametro deve cadere in
esattamente un gruppo, altrimenti `assign_groups` fallisce con l'elenco dei casi dubbi.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class GroupSpec:
    name: str
    patterns: tuple[str, ...]  # regex sul nome completo del parametro
    ndim: tuple[int, ...] = (1, 2)


# Tabella 1. L'ordine conta: vince la prima regola che corrisponde.
TABLE_1: tuple[GroupSpec, ...] = (
    GroupSpec("embed_tied", (r"embed_tokens\.weight$", r"lm_head\.weight$"), (2,)),
    GroupSpec("value_embeds", (r"value_embeds\.weight$",), (2,)),
    # dense2 e dense2_mlp di Violetto sono 3D (48, 3, 32): job 29378, controllo 7_param_groups.
    GroupSpec("mudd", (r"\bmudd\b",), (0, 1, 2, 3)),
    GroupSpec("gates_xsa", (r"gate_(attn|ve|beta)|attn_gate|ve_gate|beta_gate|xsa|gamma",), (0, 1, 2)),
    GroupSpec("post_lambdas", (r"post.*lambda|lambda.*post|lambda_prime",), (0, 1)),
    GroupSpec("residual_lambdas", (r"lambda",), (0, 1)),
    GroupSpec("hidden_matrices",
              (r"layers\.\d+\..*(q_proj|k_proj|v_proj|o_proj|qkv|wqkv|W_?[qkvo]|gate_proj|up_proj|down_proj|w_?gate|w_?up|w_?down)",), (2,)),
    GroupSpec("scalars", (r".*",), (0, 1)),
)


def assign_groups(model: torch.nn.Module, specs=TABLE_1) -> dict[str, list[tuple[str, torch.nn.Parameter]]]:
    out: dict[str, list] = {s.name: [] for s in specs}
    unmatched = []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        for s in specs:
            if p.ndim in s.ndim and any(re.search(pat, name) for pat in s.patterns):
                out[s.name].append((name, p))
                break
        else:
            unmatched.append((name, tuple(p.shape)))
    if unmatched:
        raise ValueError("parametri senza gruppo (correggere le regole in TABLE_1):\n" +
                         "\n".join(f"  {n} {s}" for n, s in unmatched))
    return out


def describe(groups) -> str:
    lines = []
    for g, items in groups.items():
        n = sum(p.numel() for _, p in items)
        lines.append(f"{g:18s} {len(items):4d} tensori {n / 1e6:9.2f} M")
        for name, p in items[:6]:
            lines.append(f"    {name} {tuple(p.shape)}")
        if len(items) > 6:
            lines.append(f"    … altri {len(items) - 6}")
    return "\n".join(lines)
