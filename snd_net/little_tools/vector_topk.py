"""Inspect keyword embedding Top-K cosine neighbors from a trained checkpoint."""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import torch
import torch.nn.functional as F

from snd_net.env import default_data_dir
from snd_net.model import load_checkpoint_model


ROOT = Path(__file__).resolve().parents[2]


def load_keyword_names(rules_doc: Path) -> list[str]:
    txt = rules_doc.read_text(encoding="utf-8")
    kw_line = next(l for l in txt.splitlines() if "治疗" in l and "顺劈" in l)
    return re.findall(r"`([^`]+)`", kw_line)


def main() -> None:
    p = argparse.ArgumentParser(description="Inspect Top-K cosine neighbors in Keyword embedding space.")
    p.add_argument("--ckpt", type=str, required=True, help="Path to checkpoint .pt file")
    p.add_argument("--preset", type=str, default="rtx4060", choices=("cpu_test", "rtx4060"))
    p.add_argument(
        "--rules-doc",
        type=str,
        default=str(ROOT / "docs" / "game_rules" / "EFFECTS_AND_KEYWORDS.md"),
        help="Path to EFFECTS_AND_KEYWORDS.md",
    )
    p.add_argument(
        "--targets",
        type=str,
        default="四次使用,超越使用,超越生长,死亡,如三",
        help="Comma-separated keyword names to inspect",
    )
    p.add_argument("--topk", type=int, default=5)
    p.add_argument("--allow-partial-load", action="store_true")
    args = p.parse_args()

    ckpt_path = Path(args.ckpt)
    if not ckpt_path.is_file():
        cand = default_data_dir() / "checkpoints" / args.ckpt
        if cand.is_file():
            ckpt_path = cand

    names = load_keyword_names(Path(args.rules_doc))
    model, _ckpt, _cfg = load_checkpoint_model(
        ckpt_path,
        device=torch.device("cpu"),
        preset=args.preset,
        allow_partial=args.allow_partial_load,
    )
    with torch.no_grad():
        W = model.eff_enc.kw_table()[1 : 1 + len(names)]
    Wn = F.normalize(W, dim=-1)
    sim = Wn @ Wn.T

    for target in [t.strip() for t in args.targets.split(",") if t.strip()]:
        if target not in names:
            print(f"{target}: <not found in {args.rules_doc}>")
            continue
        idx = names.index(target)
        vals, idxs = torch.topk(sim[idx], k=min(len(names), args.topk + 1))
        top = [(names[j], round(float(v), 3)) for j, v in zip(idxs.tolist(), vals.tolist()) if j != idx][: args.topk]
        print(f"{target}: {top}")


if __name__ == "__main__":
    main()
