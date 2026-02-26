"""
download_ppe_model.py — Download PPE YOLO model via Roboflow SDK
================================================================

Uses the Roboflow SDK + REST API to download a production-grade PPE
detection model from Roboflow Universe.

Requires a FREE Roboflow API key:
  1. https://app.roboflow.com  → sign up (free, 30 seconds)
  2. Profile → Roboflow API   → copy your key
  3. Add to backend/.env:
         ROBOFLOW_API_KEY=your_key_here

Model: Construction Site Safety (Roboflow Universe public project)
  Workspace : roboflow-universe-projects
  Project   : construction-site-safety
  Classes   : Hardhat, NO-Hardhat, Mask, NO-Mask,
              Safety Vest, NO-Safety Vest,
              Person, Safety Cone, machinery, vehicle

FPS expectations on CPU (YOLOv8 @ 640 px, Intel i7-class)
  nano  (n) : 25-40 FPS   ← best for CPU-only / laptop demo
  small (s) : 15-25 FPS
  medium(m) :  8-15 FPS   ← best accuracy (default)
  Any CUDA GPU: 3-5x the above numbers

Usage
  python download_ppe_model.py              # medium (recommended accuracy)
  python download_ppe_model.py --size s     # small  (faster on CPU)
  python download_ppe_model.py --size n     # nano   (fastest)
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.request
from pathlib import Path

BACKEND_DIR        = Path(__file__).parent
MODELS_DIR         = BACKEND_DIR / "models"
ENV_FILE           = BACKEND_DIR / ".env"
ROBOFLOW_WORKSPACE = "roboflow-universe-projects"
ROBOFLOW_PROJECT   = "construction-site-safety"
VERSION_NUM        = 1   # confirmed publicly exported version


def _load_dotenv() -> None:
    if ENV_FILE.exists():
        try:
            from dotenv import load_dotenv
            load_dotenv(dotenv_path=ENV_FILE, override=False)
        except ImportError:
            for raw in ENV_FILE.read_text(encoding="utf-8").splitlines():
                raw = raw.strip()
                if raw and not raw.startswith("#") and "=" in raw:
                    k, _, v = raw.partition("=")
                    os.environ.setdefault(k.strip(), v.strip().strip("\"'"))


def _ensure(pkg: str) -> None:
    try:
        __import__(pkg.replace("-", "_"))
    except ImportError:
        print(f"  pip install {pkg} …")
        rc = os.system(f'"{sys.executable}" -m pip install -q {pkg}')
        if rc != 0:
            print(f"ERROR: failed to install {pkg}")
            sys.exit(1)


def _get_api_key() -> str:
    _load_dotenv()
    key = os.environ.get("ROBOFLOW_API_KEY", "").strip()
    if not key:
        print(
            "\n  ROBOFLOW_API_KEY not set.\n\n"
            "  How to get a FREE key (30 seconds):\n"
            "    1. https://app.roboflow.com  → free sign-up\n"
            "    2. Click your profile icon → Roboflow API\n"
            "    3. Copy the key and add to backend/.env:\n\n"
            "           ROBOFLOW_API_KEY=your_key_here\n\n"
            "    4. Re-run:  python download_ppe_model.py\n"
        )
        sys.exit(0)
    return key


def _reporthook(block: int, bs: int, total: int) -> None:
    done = min(block * bs, total)
    pct  = done * 100 // max(total, 1)
    bar  = "#" * (pct // 5) + "-" * (20 - pct // 5)
    print(f"\r  [{bar}] {pct:3d}%  {done/1e6:.1f}/{total/1e6:.1f} MB",
          end="", flush=True)


def download(model_size: str = "m") -> Path:
    """Download YOLOv8 PPE weights from Roboflow Universe via REST API."""
    dest_name = f"yolov8{model_size}-ppe-safety.pt"
    dest      = MODELS_DIR / dest_name

    if dest.exists():
        mb = dest.stat().st_size / 1e6
        print(f"\nAlready downloaded: {dest}  ({mb:.1f} MB)")
        return dest

    _ensure("roboflow")
    _ensure("requests")
    api_key = _get_api_key()
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    from roboflow import Roboflow  # noqa: PLC0415
    import requests  # noqa: PLC0415

    # Validate project access through Roboflow SDK first
    try:
        rf = Roboflow(api_key=api_key)
        _ = rf.workspace(ROBOFLOW_WORKSPACE).project(ROBOFLOW_PROJECT)
    except Exception as exc:
        print(f"  Roboflow SDK project lookup failed: {exc}")
        print("  Check ROBOFLOW_API_KEY and project/workspace identifiers.")
        sys.exit(1)

    # ── Get model export URL via Roboflow REST API ────────────────────────────
    api_url = (
        f"https://api.roboflow.com/{ROBOFLOW_WORKSPACE}/{ROBOFLOW_PROJECT}"
        f"/{VERSION_NUM}/yolov8pytorch?api_key={api_key}"
    )
    print(f"\nFetching export URL from Roboflow …")
    r = requests.get(api_url, timeout=30)
    if r.status_code == 401:
        print("  HTTP 401: Invalid API key — check ROBOFLOW_API_KEY in .env")
        sys.exit(1)
    if r.status_code == 404:
        print("  HTTP 404: Project/version not found — workspace or project ID incorrect")
        sys.exit(1)
    r.raise_for_status()

    data = r.json()
    # Roboflow returns the link under export.link or model.link depending on version
    dl_url = ""
    for path in [["export", "link"], ["model", "link"], ["weights"], ["url"]]:
        node = data
        try:
            for key in path:
                node = node[key]
            if isinstance(node, str) and node.startswith("http"):
                dl_url = node
                break
        except (KeyError, TypeError):
            continue

    if not dl_url:
        print(f"  Unexpected API response:\n{json.dumps(data, indent=2)[:800]}")
        print(
            "\n  Could not find a download URL.\n"
            "  The project may not have exported YOLOv8 weights yet.\n"
            f"  Check: https://universe.roboflow.com/{ROBOFLOW_WORKSPACE}/{ROBOFLOW_PROJECT}\n"
        )
        sys.exit(1)

    print(f"  Download URL obtained. Fetching model weights …")
    urllib.request.urlretrieve(dl_url, str(dest), reporthook=_reporthook)
    print()  # newline after progress

    mb = dest.stat().st_size / 1e6
    print(f"\nSaved: {dest}  ({mb:.1f} MB)")

    # ── Print class list ──────────────────────────────────────────────────────
    try:
        from ultralytics import YOLO  # noqa: PLC0415
        m = YOLO(str(dest))
        print("\nModel classes:")
        for idx, name in sorted((m.names or {}).items()):
            print(f"  [{idx:2d}] {name}")
        del m
    except Exception as exc:
        print(f"  (install ultralytics to inspect classes: {exc})")

    # ── Update YOLO_MODEL_PATH in .env ────────────────────────────────────────
    rel      = f"models/{dest_name}"
    new_line = f"YOLO_MODEL_PATH={rel}"
    if ENV_FILE.exists():
        lines = ENV_FILE.read_text(encoding="utf-8").splitlines(keepends=True)
        found = False
        for i, ln in enumerate(lines):
            if ln.startswith("YOLO_MODEL_PATH="):
                lines[i] = new_line + "\n"
                found = True
                break
        if not found:
            lines.append(new_line + "\n")
        ENV_FILE.write_text("".join(lines), encoding="utf-8")
    else:
        ENV_FILE.write_text(new_line + "\n", encoding="utf-8")
    print(f"  .env updated → {new_line}")

    return dest


def main() -> None:
    p = argparse.ArgumentParser(
        description="Download PPE model via Roboflow SDK",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "FPS guide (CPU, YOLOv8 @ 640 px):\n"
            "  --size n  nano  : 25-40 FPS  (laptop / edge demo)\n"
            "  --size s  small : 15-25 FPS\n"
            "  --size m  medium:  8-15 FPS  (best accuracy, default)\n"
            "GPU (CUDA): 3-5x faster than CPU figures above.\n\n"
            "After downloading, run:\n"
            "  python live_camera.py                    # auto FPS\n"
            "  python live_camera.py --fps 20           # cap at 20\n"
            "  python live_camera.py --fps 0            # unlimited\n"
        ),
    )
    p.add_argument("--size", choices=["n", "s", "m"], default="m",
                   help="Model size (default: m = best accuracy)")
    args = p.parse_args()

    print("=== PPE Model Downloader — Roboflow Universe ===")
    print(f"  Project : {ROBOFLOW_WORKSPACE} / {ROBOFLOW_PROJECT}  v{VERSION_NUM}")
    print(f"  Size    : YOLOv8{args.size}")

    download(args.size)
    print("\nAll done!  Run:  python live_camera.py\n")


if __name__ == "__main__":
    main()
