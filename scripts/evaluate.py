#!/usr/bin/env python3
"""
Evaluate baseline and fine-tuned MarianMT on three test sets:

  1. FLORES-200 devtest  — general domain benchmark
  2. OPUS KDE4 test split — software domain proxy (WMT-equivalent)
  3. Dataset_Challenge_1.xlsx — Transperfect-provided software test set

Metrics: BLEU, chrF2++, TER  (via sacrebleu)
Optional: BERTScore (sentence-level semantic similarity)

Usage:
    # Baseline only
    python scripts/evaluate.py --baseline-only

    # Fine-tuned model
    python scripts/evaluate.py --checkpoint models/checkpoints/last.ckpt

    # Both (side-by-side comparison)
    python scripts/evaluate.py --checkpoint models/checkpoints/last.ckpt --run-baseline
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
import torch
from datasets import load_dataset
from rich.console import Console
from rich.table import Table
from sacrebleu.metrics import BLEU, CHRF, TER
from tqdm import tqdm
from transformers import MarianMTModel, MarianTokenizer

console = Console()
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# ── Load models ───────────────────────────────────────────────────────────────

def load_baseline(model_name: str = "Helsinki-NLP/opus-mt-en-nl"):
    """Load the pretrained MarianMT model (no fine-tuning)."""
    console.print(f"[cyan]Loading baseline: {model_name}[/cyan]")
    tokenizer = MarianTokenizer.from_pretrained(model_name)
    model = MarianMTModel.from_pretrained(model_name).to(DEVICE).eval()
    return model, tokenizer


def load_finetuned(checkpoint_path: str):
    """Load the fine-tuned model from a PyTorch Lightning checkpoint."""
    from scripts.train import MarianMTModule  # noqa: PLC0415

    console.print(f"[cyan]Loading fine-tuned checkpoint: {checkpoint_path}[/cyan]")
    module = MarianMTModule.load_from_checkpoint(checkpoint_path, map_location=DEVICE)
    module.eval()
    return module.model.to(DEVICE), module.tokenizer


# ── Translation ───────────────────────────────────────────────────────────────

def translate_batch(
    model: MarianMTModel,
    tokenizer: MarianTokenizer,
    texts: list[str],
    batch_size: int = 32,
    num_beams: int = 4,
    max_length: int = 256,
) -> list[str]:
    """Translate texts in mini-batches, return decoded hypotheses."""
    hypotheses = []
    for start in tqdm(range(0, len(texts), batch_size), desc="  Translating"):
        batch_texts = texts[start : start + batch_size]
        encoded = tokenizer(
            batch_texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=512,
        ).to(DEVICE)

        with torch.no_grad():
            generated = model.generate(
                **encoded,
                num_beams=num_beams,
                max_length=max_length,
                early_stopping=True,
            )
        decoded = tokenizer.batch_decode(generated, skip_special_tokens=True)
        hypotheses.extend(decoded)

    return hypotheses


# ── Test-set loaders ──────────────────────────────────────────────────────────

def load_flores_devtest() -> tuple[list[str], list[str]]:
    """
    Load FLORES-200 devtest for EN→NL.
    Returns (english_sources, dutch_references).
    """
    console.print("[cyan]Loading FLORES-200 devtest…[/cyan]")
    en_ds = load_dataset("facebook/flores", "eng_Latn", split="devtest", trust_remote_code=True)
    nl_ds = load_dataset("facebook/flores", "nld_Latn", split="devtest", trust_remote_code=True)
    en_sents = [row["sentence"] for row in en_ds]
    nl_sents = [row["sentence"] for row in nl_ds]
    console.print(f"  [green]✓ {len(en_sents)} sentence pairs[/green]")
    return en_sents, nl_sents


def load_kde4_test() -> tuple[list[str], list[str]]:
    """
    Load OPUS KDE4 as a software-domain test proxy.
    We take the last 1 000 pairs from the training split as a held-out test
    (consistent across runs via deterministic slicing, not used during training).
    """
    console.print("[cyan]Loading OPUS KDE4 test proxy (software domain)…[/cyan]")
    ds = load_dataset(
        "Helsinki-NLP/opus_kde4",
        lang1="en",
        lang2="nl",
        trust_remote_code=True,
    )
    split = ds.get("train", ds[list(ds.keys())[0]])
    # Use the LAST 1 000 examples — these are excluded from the training slice
    # taken by download_data.py (which uses the FIRST ≤150 000).
    pairs = [
        (row["translation"]["en"], row["translation"]["nl"])
        for row in split
        if row["translation"].get("en") and row["translation"].get("nl")
    ]
    test_pairs = pairs[-1_000:]
    src = [p[0] for p in test_pairs]
    tgt = [p[1] for p in test_pairs]
    console.print(f"  [green]✓ {len(src)} sentence pairs[/green]")
    return src, tgt


def load_challenge_dataset(xlsx_path: str) -> tuple[list[str], list[str]]:
    """
    Load the Transperfect-provided Dataset_Challenge_1.xlsx.
    Columns: 'English Source', 'Reference Translation'
    """
    console.print(f"[cyan]Loading Transperfect challenge dataset: {xlsx_path}[/cyan]")
    df = pd.read_excel(xlsx_path)
    src = df["English Source"].dropna().astype(str).tolist()
    tgt = df["Reference Translation"].dropna().astype(str).tolist()
    # Align lengths in case of trailing NaN asymmetry
    n = min(len(src), len(tgt))
    console.print(f"  [green]✓ {n} sentence pairs[/green]")
    return src[:n], tgt[:n]


# ── Metrics ───────────────────────────────────────────────────────────────────

def compute_metrics(
    hypotheses: list[str],
    references: list[str],
    run_bertscore: bool = False,
) -> dict[str, float]:
    """
    Compute BLEU, chrF2++, TER and optionally BERTScore.
    sacrebleu expects references as a list-of-lists.
    """
    refs = [references]

    bleu = BLEU(tokenize="13a").corpus_score(hypotheses, refs)
    chrf = CHRF(word_order=2).corpus_score(hypotheses, refs)   # chrF2++
    ter = TER().corpus_score(hypotheses, refs)

    result = {
        "BLEU": round(bleu.score, 2),
        "chrF2++": round(chrf.score, 2),
        "TER": round(ter.score, 2),
    }

    if run_bertscore:
        try:
            from bert_score import score as bert_score  # noqa: PLC0415

            _, _, f1 = bert_score(
                hypotheses, references, lang="nl", verbose=False, device=DEVICE
            )
            result["BERTScore-F1"] = round(f1.mean().item() * 100, 2)
        except ImportError:
            console.print("[yellow]bert-score not installed, skipping BERTScore[/yellow]")

    return result


# ── Display helpers ───────────────────────────────────────────────────────────

def print_results_table(results: dict[str, dict[str, dict[str, float]]]):
    """
    results = {
        "baseline":    {"FLORES": {...}, "KDE4-Test": {...}, "Challenge": {...}},
        "fine-tuned":  {...},
    }
    """
    table = Table(title="Evaluation Results — EN→NL Translation", show_lines=True)
    table.add_column("Test Set", style="bold")
    table.add_column("Metric")
    for model_name in results:
        table.add_column(model_name, justify="right")

    test_sets = list(next(iter(results.values())).keys())
    metrics_order = ["BLEU", "chrF2++", "TER", "BERTScore-F1"]

    for ts in test_sets:
        first = True
        for metric in metrics_order:
            row_vals = [results[m][ts].get(metric) for m in results]
            if any(v is not None for v in row_vals):
                formatted = [
                    ("↓ better" if metric == "TER" else "↑ better")
                    if first and metric == metrics_order[0]
                    else ""
                ]
                table.add_row(
                    ts if first else "",
                    metric,
                    *[
                        f"[bold green]{v:.2f}[/bold green]"
                        if (
                            metric != "TER"
                            and v == max(x for x in row_vals if x is not None)
                        )
                        else (
                            f"[bold green]{v:.2f}[/bold green]"
                            if (
                                metric == "TER"
                                and v == min(x for x in row_vals if x is not None)
                            )
                            else f"{v:.2f}" if v is not None else "—"
                        )
                        for v in row_vals
                    ],
                )
                first = False

    console.print(table)


# ── Main ──────────────────────────────────────────────────────────────────────

def evaluate_model(
    model: MarianMTModel,
    tokenizer: MarianTokenizer,
    test_sets: dict[str, tuple[list[str], list[str]]],
    bertscore: bool = False,
) -> dict[str, dict[str, float]]:
    results = {}
    for name, (srcs, refs) in test_sets.items():
        console.print(f"\n[bold]Evaluating on {name}…[/bold]")
        hyps = translate_batch(model, tokenizer, srcs)
        metrics = compute_metrics(hyps, refs, run_bertscore=bertscore)
        results[name] = metrics
        console.print(f"  {metrics}")
    return results


def main(args):
    xlsx_path = args.xlsx or "data/Dataset_Challenge_1.xlsx"

    # ── Load test sets ────────────────────────────────────────────────────────
    test_sets = {}
    test_sets["FLORES devtest (general)"] = load_flores_devtest()
    test_sets["KDE4 test (software)"] = load_kde4_test()
    test_sets["Challenge set (Transperfect)"] = load_challenge_dataset(xlsx_path)

    all_results: dict[str, dict] = {}

    # ── Baseline ──────────────────────────────────────────────────────────────
    if args.baseline_only or args.run_baseline:
        base_model, base_tok = load_baseline(args.model_name)
        console.print("\n[bold magenta]── Baseline (pretrained, no fine-tuning) ──[/bold magenta]")
        all_results["Baseline"] = evaluate_model(
            base_model, base_tok, test_sets, bertscore=args.bertscore
        )
        del base_model  # free VRAM before loading fine-tuned

    # ── Fine-tuned ────────────────────────────────────────────────────────────
    if args.checkpoint:
        ft_model, ft_tok = load_finetuned(args.checkpoint)
        console.print("\n[bold magenta]── Fine-tuned ──[/bold magenta]")
        all_results["Fine-tuned"] = evaluate_model(
            ft_model, ft_tok, test_sets, bertscore=args.bertscore
        )

    # ── Display + save ────────────────────────────────────────────────────────
    console.print("\n")
    print_results_table(all_results)

    output_path = Path(args.output or "results/evaluation_results.json")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(all_results, f, indent=2)
    console.print(f"\n[green]Results saved to:[/green] {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate EN→NL translation quality")
    parser.add_argument("--checkpoint", help="Path to fine-tuned .ckpt file")
    parser.add_argument("--baseline-only", action="store_true",
                        help="Run baseline (pretrained) model only")
    parser.add_argument("--run-baseline", action="store_true",
                        help="Also run baseline alongside fine-tuned model")
    parser.add_argument("--model-name", default="Helsinki-NLP/opus-mt-en-nl",
                        help="Pretrained model name for baseline")
    parser.add_argument("--xlsx", help="Path to Dataset_Challenge_1.xlsx")
    parser.add_argument("--bertscore", action="store_true",
                        help="Also compute BERTScore (slower)")
    parser.add_argument("--output", help="Path to save results JSON")
    main(parser.parse_args())
