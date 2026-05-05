#!/usr/bin/env python3
"""
Shared utility functions for the Transperfect MT challenge pipeline.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import torch
from rich.console import Console
from rich.table import Table
from sacrebleu.metrics import BLEU, CHRF, TER

console = Console()


def load_pairs_from_jsonl(path: str | Path) -> list[tuple[str, str]]:
    """Load (src, tgt) pairs from a JSONL file produced by download_data.py."""
    pairs = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            item = json.loads(line.strip())
            pairs.append((item["src"], item["tgt"]))
    return pairs


def load_challenge_xlsx(path: str | Path) -> pd.DataFrame:
    """Return a DataFrame with columns 'English Source' and 'Reference Translation'."""
    df = pd.read_excel(path)
    required = {"English Source", "Reference Translation"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing expected columns in xlsx: {missing}")
    return df.dropna(subset=list(required)).reset_index(drop=True)


def compute_corpus_metrics(
    hypotheses: list[str],
    references: list[str],
    bertscore: bool = False,
    device: str = "cpu",
) -> dict[str, float]:
    """
    Compute corpus-level translation metrics.

    Args:
        hypotheses: Model output sentences.
        references:  Reference translations (same length as hypotheses).
        bertscore:   Also compute BERTScore F1 (requires bert-score package).
        device:      Torch device for BERTScore model.

    Returns:
        Dict with keys BLEU, chrF2++, TER, and optionally BERTScore-F1.
    """
    refs = [references]  # sacrebleu expects list-of-lists

    bleu = BLEU(tokenize="13a").corpus_score(hypotheses, refs)
    chrf = CHRF(word_order=2).corpus_score(hypotheses, refs)
    ter = TER().corpus_score(hypotheses, refs)

    result: dict[str, float] = {
        "BLEU": round(bleu.score, 2),
        "chrF2++": round(chrf.score, 2),
        "TER": round(ter.score, 2),
    }

    if bertscore:
        try:
            from bert_score import score as bert_score_fn  # noqa: PLC0415

            _, _, f1 = bert_score_fn(
                hypotheses, references, lang="nl", verbose=False, device=device
            )
            result["BERTScore-F1"] = round(f1.mean().item() * 100, 2)
        except ImportError:
            console.print(
                "[yellow]bert-score not installed — skipping BERTScore "
                "(pip install bert-score)[/yellow]"
            )

    return result


def print_metrics_table(
    results: dict[str, dict[str, float]],
    title: str = "Evaluation Results",
):
    """
    Pretty-print a nested dict of {model_name: {metric: value}} as a Rich table.

    Example input:
        {
            "Baseline":    {"BLEU": 38.1, "chrF2++": 58.2, "TER": 42.0},
            "Fine-tuned":  {"BLEU": 41.7, "chrF2++": 61.0, "TER": 38.5},
        }
    """
    table = Table(title=title, show_lines=True)
    table.add_column("Metric", style="bold")
    for model_name in results:
        table.add_column(model_name, justify="right")

    all_metrics: set[str] = set()
    for vals in results.values():
        all_metrics.update(vals.keys())

    ordered_metrics = ["BLEU", "chrF2++", "TER", "BERTScore-F1"] + sorted(
        all_metrics - {"BLEU", "chrF2++", "TER", "BERTScore-F1"}
    )

    for metric in ordered_metrics:
        row_vals = [results[m].get(metric) for m in results]
        if all(v is None for v in row_vals):
            continue

        lower_is_better = metric == "TER"

        def _fmt(v: float | None) -> str:
            if v is None:
                return "—"
            best = (
                min(x for x in row_vals if x is not None)
                if lower_is_better
                else max(x for x in row_vals if x is not None)
            )
            return f"[bold green]{v:.2f}[/bold green]" if v == best else f"{v:.2f}"

        table.add_row(metric, *[_fmt(v) for v in row_vals])

    console.print(table)


def get_device() -> str:
    """Return the best available torch device string."""
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def save_results(results: dict, output_path: str | Path):
    """Save results dict as pretty-printed JSON."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    console.print(f"[green]Saved results → {output_path}[/green]")
