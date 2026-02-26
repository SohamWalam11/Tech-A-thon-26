"""
train_ppe_model.py — Train PPE detector and wire into live camera
==================================================================

What this script does:
1) Downloads Roboflow PPE dataset in YOLOv8 format
2) Fine-tunes YOLOv8 (n/s/m/l)
3) Saves best weights to backend/models/
4) Updates backend/.env with YOLO_MODEL_PATH=...

Usage examples:
  python train_ppe_model.py --epochs 30 --size n
  python train_ppe_model.py --epochs 50 --size s --imgsz 640
  python train_ppe_model.py --workspace roboflow-universe-projects --project construction-site-safety --version 1

Required in .env:
  ROBOFLOW_API_KEY=...
"""
from __future__ import annotations

import argparse
import os
import shutil
import sys
from pathlib import Path


BACKEND_DIR = Path(__file__).parent
MODELS_DIR = BACKEND_DIR / "models"
DATA_DIR = BACKEND_DIR / "datasets"
ENV_FILE = BACKEND_DIR / ".env"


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


def main() -> None:
    parser = argparse.ArgumentParser(description="Train PPE model from Roboflow dataset")
    parser.add_argument("--workspace", default="roboflow-universe-projects")
    parser.add_argument("--project", default="construction-site-safety")
    parser.add_argument("--version", type=int, default=1)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--size", choices=["n", "s", "m", "l"], default="n")
    parser.add_argument("--device", default="")
    parser.add_argument("--patience", type=int, default=15)
    args = parser.parse_args()

    _load_env()
    api_key = os.environ.get("ROBOFLOW_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError(
            "ROBOFLOW_API_KEY not found. Add it to backend/.env and re-run."
        )

    _ensure_pkg("roboflow")
    _ensure_pkg("ultralytics")
    _ensure_pkg("python-dotenv")

    from roboflow import Roboflow
    from ultralytics import YOLO

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    print("\n=== Step 1/4: Download dataset from Roboflow ===")
    rf = Roboflow(api_key=api_key)
    project = rf.workspace(args.workspace).project(args.project)
    version = project.version(args.version)

    dataset = version.download("yolov8", location=str(DATA_DIR / f"{args.project}-v{args.version}"))
    data_yaml = Path(dataset.location) / "data.yaml"
    if not data_yaml.exists():
        raise RuntimeError(f"data.yaml not found after download: {data_yaml}")
    print(f"Dataset ready: {data_yaml}")

    print("\n=== Step 2/4: Build training config ===")
    base_model = f"yolov8{args.size}.pt"
    run_name = f"ppe_{args.project}_v{args.version}_e{args.epochs}_{args.size}"

    if args.device:
        device = args.device
    else:
        try:
            import torch
            device = "0" if torch.cuda.is_available() else "cpu"
        except Exception:
            device = "cpu"

    print(f"Base model: {base_model} | device: {device} | run: {run_name}")

    print("\n=== Step 3/4: Train model ===")
    model = YOLO(base_model)
    train_results = model.train(
        data=str(data_yaml),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=device,
        workers=0 if os.name == "nt" else 8,
        patience=args.patience,
        project=str(BACKEND_DIR / "runs"),
        name=run_name,
        verbose=True,
    )

    best_path = Path(train_results.save_dir) / "weights" / "best.pt"
    if not best_path.exists():
        raise RuntimeError(f"Training finished but best.pt missing: {best_path}")

    print("\n=== Step 4/4: Save and wire model ===")
    final_name = f"ppe_trained_{args.project}_v{args.version}_{args.size}.pt"
    final_path = MODELS_DIR / final_name
    shutil.copy2(best_path, final_path)
    rel_model_path = f"models/{final_name}"
    _set_env_value("YOLO_MODEL_PATH", rel_model_path)

    print(f"Saved trained model: {final_path}")
    print(f"Updated .env: YOLO_MODEL_PATH={rel_model_path}")
    print("\nRun live camera with trained model:")
    print("  python live_camera.py --camera 0 --fps auto")


if __name__ == "__main__":
    main()
