"""Exercise the user-facing demo command and its saved output contract."""
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
from PIL import Image


def test_demo_cli_exports_report(tmp_path):
    root = Path(__file__).resolve().parents[1]
    subprocess.run([sys.executable, str(root / "examples/demo.py"), "--steps", "2", "--size", "32",
                    "--output", str(tmp_path)], cwd=root, env=dict(os.environ, OMP_NUM_THREADS="2"), check=True)
    summary = json.loads((tmp_path / "summary.json").read_text())
    assert summary["mode"] == "synthetic" and summary["training_steps"] == 2
    assert np.isfinite(summary["training_losses"]).all()
    assert summary["width"] == summary["height"] == 32
    ids = np.array(Image.open(tmp_path / "prediction_ids.png"))
    color = np.array(Image.open(tmp_path / "prediction_color.png"))
    palette = np.array([[255, 0, 0], [255, 255, 0], [0, 255, 0], [255, 255, 255], [0, 0, 0]], dtype=np.uint8)
    assert ids.shape == (32, 32) and np.array_equal(color, palette[ids])
    for name in ("input.png", "overlay.png", "confidence.png", "ground_truth.png", "preview.png"):
        with Image.open(tmp_path / name) as image:
            image.verify()
    html = (tmp_path / "index.html").read_text()
    assert 'data:image/png;base64,' in html
    assert 'id="opacity"' in html and 'id="toggle"' in html
    assert 'not real-sonar accuracy or paper results' in html
