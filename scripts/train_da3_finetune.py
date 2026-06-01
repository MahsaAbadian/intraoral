"""
CLI entry point for LoRA fine-tuning Depth Anything 3 on Teeth3DS renders.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Annotated

import typer

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from tooth3d.training.config import load_training_config
from tooth3d.training.da3_finetune import train

app = typer.Typer(add_completion=False, no_args_is_help=True)

DEFAULT_CONFIG = "configs/da3_finetune.yaml"


@app.command()
def run(
    config: Annotated[str, typer.Option("--config")] = DEFAULT_CONFIG,
    override_lr: Annotated[float | None, typer.Option("--lr", help="Override optim.lr")] = None,
    override_batch_size: Annotated[int | None, typer.Option("--batch-size", help="Override data.batch_size")] = None,
    override_epochs: Annotated[int | None, typer.Option("--epochs", help="Override optim.max_epochs")] = None,
) -> None:
    """Launch a training run from a YAML config."""
    cfg = load_training_config(config)
    if override_lr is not None:
        cfg.optim.lr = override_lr
    if override_batch_size is not None:
        cfg.data.batch_size = override_batch_size
    if override_epochs is not None:
        cfg.optim.max_epochs = override_epochs

    typer.echo(
        f"[init] config={config} lr={cfg.optim.lr} batch={cfg.data.batch_size} "
        f"epochs={cfg.optim.max_epochs} lora={cfg.lora.enabled}"
    )
    out = train(cfg)
    typer.echo(f"[done] final checkpoint dir: {out}")


if __name__ == "__main__":
    app()
