# CSFINet demonstration

From the repository root, after installing `requirements.txt`, run:

```bash
python examples/demo.py
```

The default needs no dataset, network connection or pretrained weights. It creates four synthetic sonar-like training scenes, trains a reduced CSFINet for 40 Adam updates, and predicts a separately generated synthetic scene. On the recorded CPU run this took approximately 12 seconds; time depends on hardware.

Open `outputs/demo/index.html` in any modern browser. Drag the opacity slider or use the prediction visibility button. The report embeds its images and can be shared as one HTML file. GitHub's file viewer does not execute HTML; download `docs/demo.html` for the ready-made report or run the script to generate a fresh one.

## Options

| Option | Default | Purpose |
| --- | --- | --- |
| `--steps` | 40 | Synthetic training updates |
| `--size` | 64 | Synthetic image height/width, at least 32 |
| `--seed` | 7 | Model and scene seed |
| `--output` | outputs/demo | Result directory |
| `--device` | cpu | PyTorch device |
| `--threads` | 2 | CPU thread count |
| `--checkpoint` | none | Saved `run.py train` checkpoint |
| `--image` | none | Image to segment with the checkpoint |
| `--tile` | 256 | Inference tile size; zero uses the whole image |
| `--overlap` | 32 | Overlap between inference tiles |

Checkpoint mode requires the standard five-class model. With no `--image`, it predicts a synthetic scene. With an image, it writes a prediction at the image's original size and does not calculate reference-label metrics. Model architecture comes from checkpoint metadata.

## Output files

| File | Contents |
| --- | --- |
| `index.html` | Offline interactive report |
| `preview.png` | Input, optional synthetic reference, prediction, overlay and confidence panels |
| `input.png` | RGB input |
| `prediction_ids.png` | Class IDs 0-4 |
| `prediction_color.png` | Five-class color visualization |
| `overlay.png` | Fixed-opacity input/prediction overlay |
| `confidence.png` | Maximum softmax probability visualized as a heatmap |
| `ground_truth.png` | Reference labels, only for synthetic input |
| `summary.json` | Configuration, training losses, runtime and optional synthetic metrics |

Reusing an output directory overwrites matching output files. Use a separate directory for each run. A checkpoint prediction does not retrain or modify the checkpoint.

## Interpretation

The synthetic model uses base=8, channels=8, fusion_window=4 and dropout=0. Adam at 0.003 is used to produce a quick visual demonstration; this is separate from the SGD protocol documented for paper experiments. Synthetic scenes use class-dependent intensities, smooth geometry and speckle-like texture. Their metric values do not measure real sonar performance. Maximum softmax probability is not calibrated uncertainty.
