#!/usr/bin/env python3
"""
Download and prepare EN→NL software-domain training data from OPUS corpora.

Sources used:
  - KDE4   : KDE desktop environment localization strings (UI / software)
  - GNOME  : GNOME desktop localization strings (UI / software)

Both are available through the HuggingFace datasets hub (Helsinki-NLP mirrors).

Usage:
    python scripts/download_data.py [--max-samples 150000] [--output-dir data/processed]
"""

import argparse
import json
import random
from pathlib import Path

from datasets import load_dataset
from rich.console import Console
from rich.progress import track

console = Console()


# ── helpers ──────────────────────────────────────────────────────────────────

def _pairs_from_opus(dataset_name: str, lang1: str = "en", lang2: str = "nl"):
    """Load an OPUS dataset and return list of (src, tgt) tuples."""
    console.print(f"[cyan]Downloading {dataset_name} ({lang1}→{lang2})…[/cyan]")
    try:
        ds = load_dataset(dataset_name, lang1=lang1, lang2=lang2, trust_remote_code=True)
    except Exception as exc:
        console.print(f"[yellow]  ⚠ Could not load {dataset_name}: {exc}[/yellow]")
        return []

    pairs = []
    split = ds.get("train", ds[list(ds.keys())[0]])
    for item in track(split, description=f"  Parsing {dataset_name}"):
        translation = item.get("translation", {})
        src = translation.get(lang1, "").strip()
        tgt = translation.get(lang2, "").strip()
        if src and tgt and len(src.split()) >= 2 and len(tgt.split()) >= 2:
            pairs.append((src, tgt))

    console.print(f"  [green]✓ {len(pairs):,} pairs loaded[/green]")
    return pairs


def _filter_pairs(pairs: list[tuple[str, str]]) -> list[tuple[str, str]]:
    """Remove near-empty, duplicate, and very long sentences."""
    seen = set()
    filtered = []
    for src, tgt in pairs:
        key = src[:80]
        if key in seen:
            continue
        if len(src) > 400 or len(tgt) > 400:
            continue
        seen.add(key)
        filtered.append((src, tgt))
    return filtered


# ── main ─────────────────────────────────────────────────────────────────────

def main(args):
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    all_pairs: list[tuple[str, str]] = []

    # KDE4 — software UI strings (~10M pairs available, we take a capped slice)
    all_pairs.extend(_pairs_from_opus("Helsinki-NLP/opus_kde4", "en", "nl"))

    # GNOME — desktop UI strings
    all_pairs.extend(_pairs_from_opus("Helsinki-NLP/opus_gnome", "en", "nl"))

    console.print(f"\n[bold]Raw pairs collected:[/bold] {len(all_pairs):,}")

    all_pairs = _filter_pairs(all_pairs)
    console.print(f"[bold]After dedup + filter:[/bold]  {len(all_pairs):,}")

    random.seed(42)
    random.shuffle(all_pairs)

    # Cap total training size
    if len(all_pairs) > args.max_samples:
        all_pairs = all_pairs[: args.max_samples]
        console.print(f"[bold]Capped to:[/bold]              {len(all_pairs):,}")

    # 95 / 5 train / dev split
    split_at = int(len(all_pairs) * 0.95)
    train_pairs = all_pairs[:split_at]
    dev_pairs = all_pairs[split_at:]

    for split_name, pairs in [("train", train_pairs), ("dev", dev_pairs)]:
        outfile = output_dir / f"{split_name}.jsonl"
        with open(outfile, "w", encoding="utf-8") as f:
            for src, tgt in pairs:
                json.dump({"src": src, "tgt": tgt}, f, ensure_ascii=False)
                f.write("\n")
        console.print(f"[green]Saved {split_name}:[/green] {outfile}  ({len(pairs):,} pairs)")

    console.print("\n[bold green]✓ Data download complete.[/bold green]")
    console.print(
        "Next step:  [cyan]python scripts/train.py --config configs/train.yaml[/cyan]"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Download OPUS EN→NL software domain data")
    parser.add_argument("--max-samples", type=int, default=150_000,
                        help="Maximum training pairs to keep (default: 150 000)")
    parser.add_argument("--output-dir", default="data/processed",
                        help="Output directory for processed JSONL files")
    main(parser.parse_args())
