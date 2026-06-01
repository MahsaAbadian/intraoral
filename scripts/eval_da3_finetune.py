"""
Evaluate a fine-tuned DA3 checkpoint.

Two tracks:

    synth        : standard depth metrics (AbsRel, RMSE, delta-1.25) over the
                   held-out synthetic test split. Quantitative; this is the
                   number we report against the baseline (no fine-tuning).

    real         : run the fine-tuned model through the existing single-frame
                   pipeline on a real video, dumping the new mesh + depth_vis
                   into a side-by-side folder for visual comparison.
"""
from __future__ import annotations

import shutil
import sys
from pathlib import Path
from typing import Annotated

import typer
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from tooth3d.synthetic_data.synthetic_dataset import SyntheticTeethDataset, collate_multiview
from tooth3d.training.config import load_training_config
from tooth3d.training.da3_finetune import DA3Trainable, apply_lora, evaluate

app = typer.Typer(add_completion=False, no_args_is_help=True)


def _load_lora_into(da3: DA3Trainable, adapter_dir: Path) -> None:
    """Load a saved LoRA adapter directory into DA3's underlying module."""
    try:
        from peft import PeftModel
    except ImportError:
        typer.echo("[warn] peft not installed; loading state_dict.pt fallback", err=True)
        import torch

        sd = torch.load(adapter_dir / "state_dict.pt", map_location=da3.device)
        da3.module.load_state_dict(sd, strict=False)
        return

    da3.module = PeftModel.from_pretrained(da3.module, str(adapter_dir)).to(da3.device)


@app.command()
def synth(
    config: Annotated[str, typer.Option("--config")] = "configs/da3_finetune.yaml",
    adapter_dir: Annotated[str, typer.Option("--adapter-dir", help="Directory of a saved fine-tune (or 'baseline' to skip loading)")] = "outputs/da3_finetune/final",
) -> None:
    """Quantitative eval over the held-out synthetic test split."""
    cfg = load_training_config(config)
    da3 = DA3Trainable(cfg.model.checkpoint, device=cfg.model.device)

    adapter_path = Path(adapter_dir)
    if adapter_dir != "baseline":
        if not adapter_path.exists():
            raise typer.BadParameter(f"adapter-dir not found: {adapter_path}")
        if cfg.lora.enabled:
            da3.module = apply_lora(da3.module, cfg.lora).to(da3.device)
        _load_lora_into(da3, adapter_path)
        typer.echo(f"[init] loaded fine-tune from {adapter_path}")
    else:
        typer.echo("[init] evaluating baseline (no fine-tune applied)")

    test_ds = SyntheticTeethDataset(
        cfg.data.synth_root,
        split="test",
        num_views=cfg.data.num_views,
        random_views=False,
    )
    loader = DataLoader(
        test_ds,
        batch_size=cfg.data.batch_size,
        shuffle=False,
        num_workers=cfg.data.num_workers,
        collate_fn=collate_multiview,
    )
    metrics = evaluate(da3, loader, cfg.data.depth_scale_mm)
    for k, v in metrics.items():
        typer.echo(f"  {k}: {v:.4f}")


@app.command()
def real(
    config: Annotated[str, typer.Option("--config")] = "configs/depth_anything_v3.yaml",
    out_dir: Annotated[str, typer.Option("--out-dir")] = "outputs/da3_finetune_compare",
    frame_index: Annotated[int | None, typer.Option("--frame-index")] = None,
) -> None:
    """
    Run the existing DA3 single-frame pipeline once and copy the outputs into
    ``out_dir`` so they can be compared side-by-side with a re-run after
    swapping in the fine-tuned checkpoint.

    Typical workflow:
        1. python scripts/eval_da3_finetune.py real --out-dir outputs/baseline
        2. (point depth_anything_v3.yaml's adapter path at fine-tuned dir)
        3. python scripts/eval_da3_finetune.py real --out-dir outputs/finetuned
        4. visually compare outputs/baseline/ vs outputs/finetuned/
    """
    from tooth3d.pipeline.single_frame_runner import run_single_frame_pipeline

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    run_single_frame_pipeline(
        config,
        frame_index=frame_index,
        depth_scale=0.0,
        min_depth_m=None,
        max_depth_m=None,
        downsample_factor=1,
        mesh_method="grid",
        poisson_depth=8,
        grid_edge_threshold_m=None,
        invert_depth=True,
        log=typer.echo,
    )

    work_dir = Path("outputs/depth_anything_v3_run/single_frame")
    if work_dir.exists():
        for item in work_dir.iterdir():
            dest = out_path / item.name
            if item.is_file():
                shutil.copy2(item, dest)
            elif item.is_dir():
                shutil.copytree(item, dest, dirs_exist_ok=True)
        typer.echo(f"[done] copied single-frame outputs to {out_path}")
    else:
        typer.echo(f"[warn] expected outputs at {work_dir} not found", err=True)


if __name__ == "__main__":
    app()
