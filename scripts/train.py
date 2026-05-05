#!/usr/bin/env python3
"""
Domain-specific fine-tuning of MarianMT (Helsinki-NLP/opus-mt-en-nl)
on software-domain EN→NL parallel data using PyTorch Lightning.

Usage:
    # Fine-tune with default config
    python scripts/train.py --config configs/train.yaml

    # Override specific values
    python scripts/train.py --config configs/train.yaml --max-epochs 5 --lr 3e-5
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Optional

import pytorch_lightning as pl
import torch
import yaml
from pytorch_lightning.callbacks import (
    EarlyStopping,
    LearningRateMonitor,
    ModelCheckpoint,
)
from pytorch_lightning.loggers import TensorBoardLogger
from torch.utils.data import DataLoader, Dataset
from transformers import (
    MarianMTModel,
    MarianTokenizer,
    get_linear_schedule_with_warmup,
)
from rich.console import Console

console = Console()


# ── Dataset ───────────────────────────────────────────────────────────────────

class TranslationDataset(Dataset):
    """
    Wraps a list of (src, tgt) translation pairs for MarianMT.

    Labels have padding positions replaced with -100 so the cross-entropy
    loss ignores them (standard HuggingFace convention).
    """

    def __init__(
        self,
        pairs: list[tuple[str, str]],
        tokenizer: MarianTokenizer,
        max_src_len: int = 128,
        max_tgt_len: int = 128,
    ):
        self.pairs = pairs
        self.tokenizer = tokenizer
        self.max_src_len = max_src_len
        self.max_tgt_len = max_tgt_len

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        src, tgt = self.pairs[idx]

        encoded = self.tokenizer(
            src,
            text_target=tgt,
            max_length=self.max_src_len,
            max_target_length=self.max_tgt_len,
            truncation=True,
            padding="max_length",
            return_tensors="pt",
        )

        labels = encoded["labels"].squeeze()
        labels[labels == self.tokenizer.pad_token_id] = -100

        return {
            "input_ids": encoded["input_ids"].squeeze(),
            "attention_mask": encoded["attention_mask"].squeeze(),
            "labels": labels,
        }


# ── Data Module ───────────────────────────────────────────────────────────────

class TranslationDataModule(pl.LightningDataModule):
    """
    Loads processed JSONL files produced by download_data.py and
    exposes train / val DataLoaders.
    """

    def __init__(
        self,
        train_file: str,
        dev_file: str,
        tokenizer: MarianTokenizer,
        batch_size: int = 32,
        num_workers: int = 4,
        max_src_len: int = 128,
        max_tgt_len: int = 128,
    ):
        super().__init__()
        self.train_file = Path(train_file)
        self.dev_file = Path(dev_file)
        self.tokenizer = tokenizer
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.max_src_len = max_src_len
        self.max_tgt_len = max_tgt_len

    @staticmethod
    def _load_jsonl(path: Path) -> list[tuple[str, str]]:
        pairs = []
        with open(path, encoding="utf-8") as f:
            for line in f:
                item = json.loads(line)
                pairs.append((item["src"], item["tgt"]))
        return pairs

    def setup(self, stage: Optional[str] = None):
        train_pairs = self._load_jsonl(self.train_file)
        dev_pairs = self._load_jsonl(self.dev_file)

        kwargs = dict(
            tokenizer=self.tokenizer,
            max_src_len=self.max_src_len,
            max_tgt_len=self.max_tgt_len,
        )
        self.train_dataset = TranslationDataset(train_pairs, **kwargs)
        self.val_dataset = TranslationDataset(dev_pairs, **kwargs)

        console.print(
            f"[green]Dataset sizes:[/green]  train={len(self.train_dataset):,}  "
            f"val={len(self.val_dataset):,}"
        )

    def train_dataloader(self) -> DataLoader:
        return DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            pin_memory=True,
        )

    def val_dataloader(self) -> DataLoader:
        return DataLoader(
            self.val_dataset,
            batch_size=self.batch_size * 2,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=True,
        )


# ── Lightning Module ──────────────────────────────────────────────────────────

class MarianMTModule(pl.LightningModule):
    """
    PyTorch Lightning wrapper around Helsinki-NLP/opus-mt-en-nl.

    Training strategy:
      - AdamW optimizer with weight decay
      - Linear warmup (10 % of total steps) → linear decay
      - Gradient clipping at 1.0
      - Mixed precision via Trainer flag (bf16 / fp16)
    """

    def __init__(
        self,
        model_name: str = "Helsinki-NLP/opus-mt-en-nl",
        learning_rate: float = 2e-5,
        weight_decay: float = 0.01,
        warmup_ratio: float = 0.10,
        total_steps: int = 10_000,   # updated by trainer setup
    ):
        super().__init__()
        self.save_hyperparameters()

        self.model = MarianMTModel.from_pretrained(model_name)
        self.tokenizer = MarianTokenizer.from_pretrained(model_name)

    # ── forward / steps ──────────────────────────────────────────────────────

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        labels: torch.Tensor,
    ):
        return self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels,
        )

    def training_step(self, batch: dict, batch_idx: int) -> torch.Tensor:
        outputs = self(**batch)
        self.log("train/loss", outputs.loss, on_step=True, on_epoch=True, prog_bar=True)
        return outputs.loss

    def validation_step(self, batch: dict, batch_idx: int):
        outputs = self(**batch)
        self.log("val/loss", outputs.loss, on_epoch=True, prog_bar=True)

    # ── optimizer / scheduler ────────────────────────────────────────────────

    def configure_optimizers(self):
        no_decay = {"bias", "LayerNorm.weight"}
        params = [
            {
                "params": [
                    p for n, p in self.named_parameters()
                    if not any(nd in n for nd in no_decay)
                ],
                "weight_decay": self.hparams.weight_decay,
            },
            {
                "params": [
                    p for n, p in self.named_parameters()
                    if any(nd in n for nd in no_decay)
                ],
                "weight_decay": 0.0,
            },
        ]

        optimizer = torch.optim.AdamW(params, lr=self.hparams.learning_rate)

        warmup_steps = int(self.hparams.total_steps * self.hparams.warmup_ratio)
        scheduler = get_linear_schedule_with_warmup(
            optimizer,
            num_warmup_steps=warmup_steps,
            num_training_steps=self.hparams.total_steps,
        )

        return (
            [optimizer],
            [{"scheduler": scheduler, "interval": "step", "frequency": 1}],
        )

    # ── generate (used by evaluate.py) ───────────────────────────────────────

    @torch.no_grad()
    def translate_batch(self, src_texts: list[str], max_length: int = 200) -> list[str]:
        """Translate a list of source sentences, return decoded hypotheses."""
        encoded = self.tokenizer(
            src_texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=512,
        ).to(self.device)

        generated = self.model.generate(
            **encoded,
            num_beams=4,
            max_length=max_length,
            early_stopping=True,
        )
        return self.tokenizer.batch_decode(generated, skip_special_tokens=True)


# ── entrypoint ────────────────────────────────────────────────────────────────

def load_config(config_path: str, overrides: dict) -> dict:
    with open(config_path) as f:
        cfg = yaml.safe_load(f)
    cfg.update({k: v for k, v in overrides.items() if v is not None})
    return cfg


def main(args):
    cfg = load_config(args.config, {"max_epochs": args.max_epochs, "lr": args.lr})

    pl.seed_everything(cfg.get("seed", 42), workers=True)

    console.print(f"[bold cyan]Base model:[/bold cyan] {cfg['model_name']}")
    console.print(f"[bold cyan]Config:[/bold cyan]     {cfg}")

    tokenizer = MarianTokenizer.from_pretrained(cfg["model_name"])

    # ── Data ─────────────────────────────────────────────────────────────────
    dm = TranslationDataModule(
        train_file=cfg["train_file"],
        dev_file=cfg["dev_file"],
        tokenizer=tokenizer,
        batch_size=cfg["batch_size"],
        num_workers=cfg.get("num_workers", 4),
        max_src_len=cfg["max_src_len"],
        max_tgt_len=cfg["max_tgt_len"],
    )
    dm.setup()

    steps_per_epoch = len(dm.train_dataset) // cfg["batch_size"]
    total_steps = steps_per_epoch * cfg["max_epochs"]

    # ── Model ─────────────────────────────────────────────────────────────────
    model = MarianMTModule(
        model_name=cfg["model_name"],
        learning_rate=cfg["lr"],
        weight_decay=cfg.get("weight_decay", 0.01),
        warmup_ratio=cfg.get("warmup_ratio", 0.10),
        total_steps=total_steps,
    )

    # ── Callbacks ─────────────────────────────────────────────────────────────
    checkpoint_cb = ModelCheckpoint(
        dirpath=cfg["checkpoint_dir"],
        filename="marianmt-finetuned-{epoch:02d}-{val/loss:.4f}",
        monitor="val/loss",
        mode="min",
        save_top_k=2,
        save_last=True,
    )
    early_stop_cb = EarlyStopping(
        monitor="val/loss",
        patience=cfg.get("patience", 3),
        mode="min",
    )
    lr_monitor = LearningRateMonitor(logging_interval="step")

    # ── Trainer ───────────────────────────────────────────────────────────────
    trainer = pl.Trainer(
        max_epochs=cfg["max_epochs"],
        accelerator="auto",         # uses GPU if available, else CPU
        devices="auto",
        precision=cfg.get("precision", "32-true"),
        gradient_clip_val=1.0,
        accumulate_grad_batches=cfg.get("grad_accum", 1),
        val_check_interval=cfg.get("val_check_interval", 1.0),
        logger=TensorBoardLogger(save_dir="results/tb_logs", name="marianmt-finetuned"),
        callbacks=[checkpoint_cb, early_stop_cb, lr_monitor],
        log_every_n_steps=50,
    )

    console.print("\n[bold green]Starting training…[/bold green]")
    trainer.fit(model, datamodule=dm)

    best_path = checkpoint_cb.best_model_path
    console.print(f"\n[bold green]Training complete.[/bold green]")
    console.print(f"Best checkpoint: [cyan]{best_path}[/cyan]")
    console.print(
        f"\nNext step:  [cyan]python scripts/evaluate.py "
        f"--checkpoint {best_path}[/cyan]"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fine-tune MarianMT on software EN→NL data")
    parser.add_argument("--config", default="configs/train.yaml")
    parser.add_argument("--max-epochs", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    main(parser.parse_args())
