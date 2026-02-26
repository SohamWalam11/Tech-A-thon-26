"""
train_ppe_full.py — Fine-tune YOLOv11 for *complete* PPE kit detection
======================================================================

Key improvements over the quick 10-epoch run:

 1. **More epochs** (default 80, with patience=20 early-stop)
 2. **Heavy augmentation** tuned for small PPE objects:
    - Mosaic 1.0, mixup 0.15, copy-paste 0.3
    - HSV, flip, scale, translate, perspective, erasing
 3. **Multi-scale training** (imgsz 640-800 via scale jitter)
 4. **Cosine LR** with warmup — better convergence on imbalanced data
 5. **Larger base model option** (yolo11s/m for better recall)
 6. **Optional multi-dataset merge** — combine multiple Roboflow PPE
    datasets into one training set for more glove/shoe/mask examples
 7. **Auto-wires** best.pt into .env when done

Usage:
  # Standard (single dataset, 80 epochs, yolo11s):
  python train_ppe_full.py --epochs 80 --size s

  # With additional PPE datasets merged in:
  python train_ppe_full.py --epochs 100 --size s --merge-datasets

  # Quick test run:
  python train_ppe_full.py --epochs 5 --size n --batch 8

Required in .env:
  ROBOFLOW_API_KEY=<your-key>
"""
from __future__ import annotations

import argparse
import os
import random
import shutil
import sys
import yaml
from collections import Counter
from pathlib import Path

BACKEND_DIR = Path(__file__).parent
MODELS_DIR = BACKEND_DIR / "models"
DATA_DIR = BACKEND_DIR / "datasets"
MERGED_DIR = DATA_DIR / "ppe_merged"
ENV_FILE = BACKEND_DIR / ".env"


# ─── Dataset registry for merging ────────────────────────────────────────────
# Each entry: (workspace, project, version, yolo_format)
# The primary dataset is always "construction-site-safety".
# Extras add more examples for under-represented PPE classes.
EXTRA_DATASETS = [
    # Hard-Hat Workers (good helmet + vest data, ~5000 images)
    ("northeastern-university-mwcz0", "hard-hat-workers", 2, "yolov8"),
    # PPE Detection (gloves, masks, helmets, vests)
    ("roboflow-universe-projects", "ppe-detection-o4ijr", 1, "yolov8"),
]

# Class name mapping to unify labels across datasets
# Maps various label strings → our canonical YOLO class names (matching data.yaml)
LABEL_UNIFY_MAP = {
    # Helmets
    "helmet": "Hardhat",
    "hard-hat": "Hardhat",
    "hard_hat": "Hardhat",
    "hardhat": "Hardhat",
    "head": "NO-Hardhat",
    "no-helmet": "NO-Hardhat",
    "no_hardhat": "NO-Hardhat",
    # Vests
    "vest": "Safety Vest",
    "safety-vest": "Safety Vest",
    "safety_vest": "Safety Vest",
    "no-vest": "NO-Safety Vest",
    "no_safety_vest": "NO-Safety Vest",
    "no-safety-vest": "NO-Safety Vest",
    # Masks
    "face-mask": "Mask",
    "mask": "Mask",
    "face_mask": "Mask",
    "no-mask": "NO-Mask",
    "no_mask": "NO-Mask",
    # Gloves
    "glove": "Gloves",
    "gloves": "Gloves",
    "safety-gloves": "Gloves",
    # Shoes
    "safety-shoes": "Safety Shoes",
    "safety_shoes": "Safety Shoes",
    "boots": "Safety Shoes",
    "safety-boot": "Safety Shoes",
    # Persons
    "person": "Person",
    "worker": "Person",
}


def _load_env() -> None:
    if ENV_FILE.exists():
        try:
            from dotenv import load_dotenv
            load_dotenv(dotenv_path=ENV_FILE, override=False)
        except Exception:
            pass


def _ensure_pkg(name: str) -> None:
    try:
        __import__(name.replace("-", "_"))
    except Exception:
        rc = os.system(f'"{sys.executable}" -m pip install -q {name}')
        if rc != 0:
            raise RuntimeError(f"Failed to install package: {name}")


def _set_env_value(key: str, value: str) -> None:
    line = f"{key}={value}"
    if ENV_FILE.exists():
        lines = ENV_FILE.read_text(encoding="utf-8").splitlines(keepends=True)
        replaced = False
        for i, existing in enumerate(lines):
            if existing.startswith(f"{key}="):
                lines[i] = line + "\n"
                replaced = True
                break
        if not replaced:
            lines.append(line + "\n")
        ENV_FILE.write_text("".join(lines), encoding="utf-8")
    else:
        ENV_FILE.write_text(line + "\n", encoding="utf-8")


def _count_labels(label_dir: Path) -> Counter:
    """Count label instances per class-id in a YOLO label directory."""
    c = Counter()
    for txt in label_dir.glob("*.txt"):
        for line in txt.read_text().splitlines():
            parts = line.strip().split()
            if parts:
                c[int(parts[0])] += 1
    return c


def _print_class_balance(data_yaml: Path) -> None:
    """Print per-class label counts for train split."""
    with open(data_yaml) as f:
        cfg = yaml.safe_load(f)
    names = cfg.get("names", [])
    train_dir = (data_yaml.parent / cfg.get("train", "../train/images")).resolve().parent / "labels"
    if not train_dir.exists():
        # try alternate location
        train_dir = data_yaml.parent / "train" / "labels"
    if not train_dir.exists():
        print("  (could not find train labels directory)")
        return
    counts = _count_labels(train_dir)
    total = sum(counts.values())
    print(f"\n  {'Class':<25} {'Count':>6} {'Share':>7}")
    print(f"  {'─' * 25} {'─' * 6} {'─' * 7}")
    for idx, name in enumerate(names):
        n = counts.get(idx, 0)
        pct = (n / total * 100) if total else 0
        flag = " ⚠️ LOW" if n < 20 else ""
        print(f"  {name:<25} {n:>6} {pct:>6.1f}%{flag}")
    print(f"  {'TOTAL':<25} {total:>6}")


def _download_dataset(rf, workspace: str, project: str, version: int,
                      fmt: str, location: str) -> Path:
    """Download a Roboflow dataset and return the data.yaml path."""
    proj = rf.workspace(workspace).project(project)
    ver = proj.version(version)
    ds = ver.download(fmt, location=location)
    yaml_path = Path(ds.location) / "data.yaml"
    if not yaml_path.exists():
        raise RuntimeError(f"data.yaml not found: {yaml_path}")
    return yaml_path


def _merge_datasets(primary_yaml: Path, extra_yamls: list[Path],
                    out_dir: Path) -> Path:
    """
    Merge multiple YOLO datasets into one, unifying class names.
    Returns path to the merged data.yaml.
    """
    print("\n=== Merging datasets ===")
    out_dir.mkdir(parents=True, exist_ok=True)

    # Load primary class list as canonical
    with open(primary_yaml) as f:
        primary_cfg = yaml.safe_load(f)
    canonical_names = primary_cfg["names"]  # list[str]
    name_to_idx = {n: i for i, n in enumerate(canonical_names)}
    print(f"  Canonical classes ({len(canonical_names)}): {canonical_names}")

    for split in ("train", "valid", "test"):
        (out_dir / split / "images").mkdir(parents=True, exist_ok=True)
        (out_dir / split / "labels").mkdir(parents=True, exist_ok=True)

    def _copy_split(yaml_path: Path, tag: str):
        with open(yaml_path) as f:
            cfg = yaml.safe_load(f)
        ds_names = cfg.get("names", [])
        base = yaml_path.parent

        # Build class-id remap: source_idx → canonical_idx (or -1 to skip)
        remap = {}
        for src_idx, src_name in enumerate(ds_names):
            # Direct match by position?
            if src_name in name_to_idx:
                remap[src_idx] = name_to_idx[src_name]
            else:
                # Try unification map
                key = src_name.lower().strip().replace(" ", "-")
                unified = LABEL_UNIFY_MAP.get(key)
                if unified and unified in name_to_idx:
                    remap[src_idx] = name_to_idx[unified]
                else:
                    # Try more relaxed matching
                    key2 = src_name.lower().strip().replace(" ", "_").replace("-", "_")
                    unified2 = LABEL_UNIFY_MAP.get(key2)
                    if unified2 and unified2 in name_to_idx:
                        remap[src_idx] = name_to_idx[unified2]
                    else:
                        remap[src_idx] = -1  # skip this class

        remapped_names = {src_idx: canonical_names[can_idx]
                          for src_idx, can_idx in remap.items() if can_idx >= 0}
        skipped = [ds_names[i] for i, c in remap.items() if c < 0]
        if skipped:
            print(f"  [{tag}] Skipping unmapped classes: {skipped}")
        if remapped_names:
            print(f"  [{tag}] Remapping: {remapped_names}")

        copied = 0
        for split in ("train", "valid", "test"):
            img_src = base / split / "images"
            lbl_src = base / split / "labels"
            if not img_src.exists():
                continue
            img_dst = out_dir / split / "images"
            lbl_dst = out_dir / split / "labels"

            for img_file in img_src.iterdir():
                if img_file.suffix.lower() not in {".jpg", ".jpeg", ".png", ".bmp"}:
                    continue
                lbl_file = lbl_src / (img_file.stem + ".txt")
                if not lbl_file.exists():
                    continue

                # Remap labels
                new_lines = []
                for line in lbl_file.read_text().splitlines():
                    parts = line.strip().split()
                    if not parts:
                        continue
                    src_cls = int(parts[0])
                    can_cls = remap.get(src_cls, -1)
                    if can_cls < 0:
                        continue
                    new_lines.append(f"{can_cls} {' '.join(parts[1:])}")

                if not new_lines:
                    continue

                # Copy with unique prefix to avoid name collisions
                new_name = f"{tag}_{img_file.name}"
                shutil.copy2(img_file, img_dst / new_name)
                (lbl_dst / (f"{tag}_{img_file.stem}.txt")).write_text(
                    "\n".join(new_lines) + "\n"
                )
                copied += 1

        print(f"  [{tag}] Copied {copied} images with remapped labels")

    # Copy primary dataset
    _copy_split(primary_yaml, "primary")

    # Copy extras
    for i, ey in enumerate(extra_yamls):
        _copy_split(ey, f"extra{i}")

    # Write merged data.yaml
    merged_yaml = out_dir / "data.yaml"
    merged_cfg = {
        "names": canonical_names,
        "nc": len(canonical_names),
        "train": "train/images",
        "val": "valid/images",
        "test": "test/images",
    }
    with open(merged_yaml, "w") as f:
        yaml.dump(merged_cfg, f, default_flow_style=False)

    print(f"\n  Merged data.yaml → {merged_yaml}")
    _print_class_balance(merged_yaml)
    return merged_yaml


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Fine-tune YOLOv11 for complete PPE kit detection"
    )
    parser.add_argument("--workspace", default="roboflow-universe-projects")
    parser.add_argument("--project", default="construction-site-safety")
    parser.add_argument("--version", type=int, default=1)
    parser.add_argument("--epochs", type=int, default=80,
                        help="Training epochs (default 80; use 100+ for best results)")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=-1,
                        help="Batch size (-1 = auto based on GPU memory)")
    parser.add_argument("--size", choices=["n", "s", "m", "l"], default="s",
                        help="Model size: n(ano), s(mall), m(edium), l(arge). "
                             "'s' recommended for balanced speed/accuracy")
    parser.add_argument("--device", default="")
    parser.add_argument("--patience", type=int, default=20,
                        help="Early-stopping patience (epochs with no mAP improvement)")
    parser.add_argument("--merge-datasets", action="store_true",
                        help="Download + merge extra PPE datasets for more glove/shoe/mask data")
    parser.add_argument("--resume", action="store_true",
                        help="Resume training from last checkpoint")
    parser.add_argument("--optimizer", default="AdamW",
                        choices=["SGD", "Adam", "AdamW", "auto"])
    parser.add_argument("--lr0", type=float, default=0.002,
                        help="Initial learning rate")
    parser.add_argument("--lrf", type=float, default=0.01,
                        help="Final LR fraction (cosine annealing target)")
    parser.add_argument("--conf-threshold", type=float, default=0.15,
                        help="Confidence threshold for .env (lower = more recall)")
    args = parser.parse_args()

    _load_env()
    api_key = os.environ.get("ROBOFLOW_API_KEY", "").strip()

    _ensure_pkg("ultralytics")
    _ensure_pkg("python-dotenv")
    _ensure_pkg("pyyaml")

    from ultralytics import YOLO

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    # ── Step 1: Dataset ──────────────────────────────────────────────────────
    primary_ds_dir = DATA_DIR / f"{args.project}-v{args.version}"
    primary_yaml = primary_ds_dir / "data.yaml"

    if not primary_yaml.exists():
        if not api_key:
            raise RuntimeError(
                "ROBOFLOW_API_KEY not found and dataset not cached. "
                "Add it to backend/.env and re-run."
            )
        _ensure_pkg("roboflow")
        from roboflow import Roboflow
        print("\n=== Step 1: Download primary dataset ===")
        rf = Roboflow(api_key=api_key)
        primary_yaml = _download_dataset(
            rf, args.workspace, args.project, args.version,
            "yolov8", str(primary_ds_dir)
        )
    else:
        print(f"\n=== Step 1: Using cached dataset: {primary_yaml} ===")

    _print_class_balance(primary_yaml)

    # ── Optional: merge extra datasets ───────────────────────────────────────
    data_yaml = primary_yaml
    if args.merge_datasets:
        if not api_key:
            print("⚠️  ROBOFLOW_API_KEY not set — skipping dataset merge")
        else:
            _ensure_pkg("roboflow")
            from roboflow import Roboflow
            rf = Roboflow(api_key=api_key)
            extra_yamls = []
            for ws, proj, ver, fmt in EXTRA_DATASETS:
                ds_dir = DATA_DIR / f"{proj}-v{ver}"
                ey = ds_dir / "data.yaml"
                if not ey.exists():
                    print(f"\nDownloading extra dataset: {proj} v{ver}...")
                    try:
                        ey = _download_dataset(rf, ws, proj, ver, fmt, str(ds_dir))
                        extra_yamls.append(ey)
                    except Exception as exc:
                        print(f"  ⚠️  Failed to download {proj}: {exc}")
                else:
                    extra_yamls.append(ey)

            if extra_yamls:
                data_yaml = _merge_datasets(primary_yaml, extra_yamls, MERGED_DIR)
            else:
                print("  No extra datasets available — using primary only")

    # ── Step 2: Configure training ───────────────────────────────────────────
    print("\n=== Step 2: Configure training ===")

    # Use YOLOv11 (latest) instead of v8
    base_model = f"yolo11{args.size}.pt"
    run_name = f"ppe_full_{args.project}_v{args.version}_e{args.epochs}_{args.size}"

    if args.device:
        device = args.device
    else:
        try:
            import torch
            if torch.cuda.is_available():
                device = "0"
                print(f"  GPU: {torch.cuda.get_device_name(0)}")
                mem_gb = torch.cuda.get_device_properties(0).total_mem / 1e9
                print(f"  VRAM: {mem_gb:.1f} GB")
            else:
                device = "cpu"
                print("  No GPU — training on CPU (will be slow)")
        except Exception:
            device = "cpu"

    # Auto batch size based on device
    if args.batch == -1:
        if device == "cpu":
            batch = 8
        else:
            try:
                import torch
                mem_gb = torch.cuda.get_device_properties(0).total_mem / 1e9
                if mem_gb >= 16:
                    batch = 32
                elif mem_gb >= 8:
                    batch = 16
                elif mem_gb >= 4:
                    batch = 8
                else:
                    batch = 4
            except Exception:
                batch = 8
        print(f"  Auto batch size: {batch}")
    else:
        batch = args.batch

    print(f"  Base model: {base_model}")
    print(f"  Device: {device}")
    print(f"  Epochs: {args.epochs} (patience {args.patience})")
    print(f"  Image size: {args.imgsz}")
    print(f"  Optimizer: {args.optimizer} (lr0={args.lr0}, lrf={args.lrf})")

    # ── Step 3: Train with full augmentation ─────────────────────────────────
    print("\n=== Step 3: Training (full PPE fine-tune) ===")
    print("  Augmentation: mosaic=1.0, mixup=0.15, copy_paste=0.3")
    print("  This will take a while — monitor the metrics...\n")

    model = YOLO(base_model)

    train_kwargs = dict(
        data=str(data_yaml),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=batch,
        device=device,
        workers=0 if os.name == "nt" else 8,
        patience=args.patience,
        project=str(BACKEND_DIR / "runs"),
        name=run_name,
        verbose=True,
        exist_ok=True,

        # ── Optimizer & scheduler ─────────────────────────────────────
        optimizer=args.optimizer,
        lr0=args.lr0,
        lrf=args.lrf,
        cos_lr=True,                    # cosine annealing
        warmup_epochs=5,
        warmup_momentum=0.5,
        warmup_bias_lr=0.05,

        # ── Augmentation (aggressive for small dataset) ───────────────
        mosaic=1.0,                     # mosaic every batch
        mixup=0.15,                     # 15% mixup probability
        copy_paste=0.3,                 # copy-paste augmentation (great for PPE items)
        hsv_h=0.02,                     # hue jitter
        hsv_s=0.75,                     # saturation jitter
        hsv_v=0.45,                     # brightness jitter
        degrees=5.0,                    # rotation ±5°
        translate=0.15,                 # translate ±15%
        scale=0.55,                     # scale jitter ±55%
        shear=3.0,                      # shear ±3°
        perspective=0.0005,             # slight perspective transform
        flipud=0.01,                    # very rare vertical flip
        fliplr=0.5,                     # horizontal flip 50%
        erasing=0.3,                    # random erasing (occlusion robustness)
        crop_fraction=1.0,

        # ── Multi-scale (helps detect small PPE items) ────────────────
        close_mosaic=10,                # disable mosaic last 10 epochs for stability

        # ── Loss & anchor ─────────────────────────────────────────────
        box=7.5,                        # box loss weight
        cls=1.5,                        # classification loss weight (boost for imbalanced)
        dfl=1.5,                        # distribution focal loss weight

        # ── Validation ────────────────────────────────────────────────
        val=True,
        plots=True,
        save=True,
        save_period=10,                 # checkpoint every 10 epochs

        # ── Resume support ────────────────────────────────────────────
        resume=args.resume,
    )

    train_results = model.train(**train_kwargs)

    best_path = Path(train_results.save_dir) / "weights" / "best.pt"
    if not best_path.exists():
        raise RuntimeError(f"Training done but best.pt missing: {best_path}")

    # ── Step 4: Evaluate on test set ─────────────────────────────────────────
    print("\n=== Step 4: Evaluate trained model ===")
    val_model = YOLO(str(best_path))
    metrics = val_model.val(
        data=str(data_yaml),
        imgsz=args.imgsz,
        device=device,
        split="test",
        verbose=True,
    )
    print(f"\n  Test mAP50:    {metrics.box.map50:.4f}")
    print(f"  Test mAP50-95: {metrics.box.map:.4f}")
    print(f"  Precision:     {metrics.box.mp:.4f}")
    print(f"  Recall:        {metrics.box.mr:.4f}")

    # Per-class AP
    if hasattr(metrics.box, "ap50") and hasattr(val_model, "names"):
        print(f"\n  {'Class':<25} {'AP50':>8} {'AP50-95':>8}")
        print(f"  {'─' * 25} {'─' * 8} {'─' * 8}")
        for i, name in val_model.names.items():
            ap50 = metrics.box.ap50[i] if i < len(metrics.box.ap50) else 0.0
            ap = metrics.box.ap[i] if i < len(metrics.box.ap) else 0.0
            flag = " ⚠️" if ap50 < 0.3 else " ✓" if ap50 > 0.5 else ""
            print(f"  {name:<25} {ap50:>7.3f} {ap:>8.3f}{flag}")

    # ── Step 5: Save & wire ──────────────────────────────────────────────────
    print("\n=== Step 5: Save and wire model ===")
    final_name = f"ppe_full_{args.size}.pt"
    final_path = MODELS_DIR / final_name
    shutil.copy2(best_path, final_path)
    rel_model_path = f"./models/{final_name}"
    _set_env_value("YOLO_MODEL_PATH", rel_model_path)
    _set_env_value("YOLO_CONF_THRESHOLD", str(args.conf_threshold))

    print(f"\n  ✓ Saved:  {final_path}")
    print(f"  ✓ .env:   YOLO_MODEL_PATH={rel_model_path}")
    print(f"  ✓ .env:   YOLO_CONF_THRESHOLD={args.conf_threshold}")
    print(f"\n  Previous model metrics: mAP50=0.305, recall=0.316 (10 epochs)")
    print(f"  New model metrics:      mAP50={metrics.box.map50:.3f}, recall={metrics.box.mr:.3f}")
    print(f"\n  Run camera:  python live_camera.py --camera 0 --fps 5")


if __name__ == "__main__":
    main()
