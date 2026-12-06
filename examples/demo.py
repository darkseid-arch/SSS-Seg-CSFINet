"""Run a CPU-friendly CSFINet demonstration and export an offline visual report.

The default uses synthetic sonar-like images and a small model trained from
scratch. It demonstrates the software pipeline, not real sonar accuracy.
"""
import argparse
import base64
from io import BytesIO
import json
from pathlib import Path
import sys
import time

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from csfinet import CSFINet
from csfinet.data import CLASSES, COLORS
from csfinet.losses import MixtureLoss
from csfinet.metrics import Confusion
from run import seed_all, sliding_logits


def synthetic_scene(size, seed):
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[:size, :size].astype(np.float32) / size
    labels = np.full((size, size), 4, dtype=np.uint8)
    labels[yy > 0.68 + 0.08 * np.sin(xx * 9 + rng.uniform(-0.4, 0.4))] = 2
    mountain = ((xx - 0.73 + rng.uniform(-0.04, 0.04)) / 0.23) ** 2 + ((yy - 0.34) / 0.25) ** 2 < 1
    labels[mountain] = 1
    labels[np.abs(xx - 0.46 - 0.025 * np.sin(yy * 12)) < 0.035] = 0
    for cx, cy, radius in ((0.2, 0.27, 0.075), (0.27, 0.55, 0.055)):
        labels[(xx - cx) ** 2 + (yy - cy) ** 2 < radius ** 2] = 3
    intensity = np.array([20, 180, 115, 235, 65], dtype=np.float32)[labels]
    ripples = 5 * np.sin(yy * 80 + xx * 6) + 3 * np.sin(xx * 90)
    speckle = rng.normal(1, 0.08, (size, size))
    gray = np.clip((intensity + ripples) * speckle + rng.normal(0, 2, (size, size)), 0, 255).astype(np.uint8)
    image = np.repeat(gray[..., None], 3, axis=2)
    return image, labels


def font(size):
    for name in ("DejaVuSans.ttf", "arial.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def save_visuals(output, image, prediction, confidence, target=None, synthetic_training=True):
    palette = np.array(COLORS, dtype=np.uint8)
    color = palette[prediction]
    overlay = (0.55 * image + 0.45 * color).astype(np.uint8)
    heat = np.stack((confidence * 255, (1 - confidence) * 180, np.full_like(confidence, 50)), axis=-1).astype(np.uint8)
    Image.fromarray(image).save(output / "input.png")
    Image.fromarray(prediction.astype(np.uint8)).save(output / "prediction_ids.png")
    Image.fromarray(color).save(output / "prediction_color.png")
    Image.fromarray(overlay).save(output / "overlay.png")
    Image.fromarray(heat).save(output / "confidence.png")
    panels = [("Input", image)]
    if target is not None:
        truth = palette[target]
        Image.fromarray(truth).save(output / "ground_truth.png")
        panels.append(("Synthetic labels", truth))
    panels.extend((("Prediction", color), ("Overlay", overlay), ("Confidence", heat)))
    tile, margin, top = 240, 20, 98
    canvas = Image.new("RGB", (margin + len(panels) * (tile + margin), 420), "#101827")
    draw = ImageDraw.Draw(canvas)
    draw.text((margin, 16), "CSFINet | Interactive segmentation demo", fill="white", font=font(23))
    subtitle = "Synthetic images + small model trained from scratch; not a real-sonar benchmark." if synthetic_training else "Checkpoint inference; record dataset and checkpoint provenance with results."
    draw.text((margin, 53), subtitle, fill="#b3c5da", font=font(14))
    for i, (title, pixels) in enumerate(panels):
        x = margin + i * (tile + margin)
        draw.text((x, top - 24), title, fill="#e3edf8", font=font(15))
        canvas.paste(Image.fromarray(pixels).resize((tile, tile), Image.Resampling.NEAREST), (x, top))
    for i, (name, rgb) in enumerate(zip(CLASSES, COLORS)):
        x = margin + i * 210
        draw.rectangle((x, 365, x + 14, 379), fill=tuple(rgb), outline="#93a7bf")
        draw.text((x + 23, 363), name.replace('_', ' ').title(), fill="#c6d6e7", font=font(13))
    draw.text((margin, 396), "Confidence shows maximum softmax probability; it is not calibrated uncertainty.", fill="#9aafc6", font=font(13))
    canvas.save(output / "preview.png")


def data_uri(path):
    return "data:image/png;base64," + base64.b64encode(path.read_bytes()).decode("ascii")


def write_html(output, summary):
    source, prediction = data_uri(output / "input.png"), data_uri(output / "prediction_color.png")
    preview = data_uri(output / "preview.png")
    # Values inserted into HTML below are controlled demo settings, not user text.
    mode = "Synthetic pipeline demonstration" if summary["mode"] == "synthetic" else "Checkpoint inference"
    legend = ''.join(f'<span><i style="background:rgb{tuple(rgb)}"></i>{name.replace("_", " ").title()}</span>' for name, rgb in zip(CLASSES, COLORS))
    report = f'''<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>CSFINet Demo</title><style>
body{{background:#101827;color:#e3edf8;font:16px system-ui,sans-serif;margin:0}}main{{max-width:1300px;margin:auto;padding:28px}}
h1{{margin-bottom:8px}}p{{color:#b3c5da;line-height:1.5}}.tag{{display:inline-block;background:#24384f;padding:7px 12px;border-radius:6px}}
.compare{{position:relative;max-width:600px;aspect-ratio:{summary['width']}/{summary['height']};background:#1b293b;border-radius:8px;overflow:hidden}}
.compare img{{position:absolute;width:100%;height:100%;object-fit:contain;image-rendering:pixelated}}#mask{{opacity:.45}}
label{{display:block;margin:18px 0}}input{{width:240px;vertical-align:middle}}.legend{{display:flex;gap:18px;flex-wrap:wrap;margin:18px 0}}
.legend i{{display:inline-block;width:14px;height:14px;margin-right:7px;border:1px solid #8fa6bf}}.preview{{width:100%;border-radius:8px}}
button{{padding:8px 14px;border:0;border-radius:5px;background:#61d5bd;color:#102124;cursor:pointer}}code{{color:#83d9ef}}
</style><main><h1>CSFINet Demo</h1><div class="tag">{mode}</div>
<p>Explore the segmentation overlay using the opacity slider. This offline report contains all images and needs no internet connection.</p>
<p>{'The model below was trained briefly on synthetic examples. This demonstrates software behavior, not real-sonar accuracy or paper results.' if summary['mode'] == 'synthetic' else 'The prediction uses the supplied checkpoint. Confidence is not a calibrated uncertainty estimate.'}</p>
<div class="compare"><img src="{source}" alt="Input image"><img id="mask" src="{prediction}" alt="Predicted class colors"></div>
<label>Mask opacity <input id="opacity" type="range" min="0" max="100" value="45"> <output id="value">45%</output></label>
<button id="toggle">Hide prediction</button><div class="legend">{legend}</div>
<h2>Input, labels and outputs</h2><img class="preview" src="{preview}" alt="Demo output panels">
<p>Image: {summary['width']} x {summary['height']} pixels. Runtime: {summary['seconds']:.2f} seconds. Model parameters: {summary['parameters']:,}.</p>
<p>Training settings, losses and any synthetic metrics are recorded in <code>summary.json</code>. Synthetic metrics are not benchmark evidence.</p>
</main><script>
const slider=document.getElementById('opacity'), mask=document.getElementById('mask'), value=document.getElementById('value'), button=document.getElementById('toggle');
let visible=true;
function update(){{mask.style.opacity=visible?slider.value/100:0;value.textContent=slider.value+'%';button.textContent=visible?'Hide prediction':'Show prediction';}}
slider.addEventListener('input',()=>{{visible=true;update();}});button.addEventListener('click',()=>{{visible=!visible;update();}});
</script></html>'''
    (output / "index.html").write_text(report, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="outputs/demo")
    parser.add_argument("--steps", type=int, default=40)
    parser.add_argument("--size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--checkpoint", help="Optional trained CSFINet checkpoint")
    parser.add_argument("--image", help="Image for checkpoint inference; requires --checkpoint")
    parser.add_argument("--tile", type=int, default=256)
    parser.add_argument("--overlap", type=int, default=32)
    args = parser.parse_args()
    if args.size < 32 or args.steps < 1 or args.threads < 1:
        parser.error("Require size>=32, steps>=1 and threads>=1")
    if args.image and not args.checkpoint:
        parser.error("--image requires --checkpoint")
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(args.threads)
    seed_all(args.seed)
    started = time.perf_counter()
    target, history = None, []
    if args.checkpoint:
        state = torch.load(args.checkpoint, map_location=args.device, weights_only=True)
        model = CSFINet(**state["model_config"]).to(args.device)
        if model.config["num_classes"] != 5:
            parser.error("This visual demo uses the standard five-class sonar palette")
        model.load_state_dict(state["model"])
        if args.image:
            with Image.open(args.image) as original:
                image = np.array(original.convert("RGB"))
        else:
            image, target = synthetic_scene(args.size, args.seed + 100)
    else:
        model = CSFINet(base=8, channels=8, fusion_window=4, dropout=0).to(args.device)
        training = [synthetic_scene(args.size, args.seed + i) for i in range(4)]
        images = torch.from_numpy(np.stack([item[0].transpose(2, 0, 1) for item in training])).float().to(args.device) / 255
        labels = torch.from_numpy(np.stack([item[1] for item in training])).long().to(args.device)
        optimizer = torch.optim.Adam(model.parameters(), lr=0.003)
        criterion = MixtureLoss()
        model.train()
        for step in range(args.steps):
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(images), labels)
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite demo training loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.)
            optimizer.step()
            model.update_threshold(loss)
            history.append(float(loss.detach()))
            if (step + 1) % 10 == 0 or step + 1 == args.steps:
                print(f"Demo step {step + 1}/{args.steps}: loss={loss.item():.4f}", flush=True)
        image, target = synthetic_scene(args.size, args.seed + 100)
    model.eval()
    tensor = torch.from_numpy(image.transpose(2, 0, 1).copy()).float()[None].to(args.device) / 255
    with torch.no_grad():
        logits = sliding_logits(model, tensor, args.tile, args.overlap) if args.tile else model(tensor)["logits"]
        probability = logits.softmax(1)
        confidence, prediction = probability.max(1)
    prediction = prediction[0].cpu().numpy()
    save_visuals(output, image, prediction, confidence[0].cpu().numpy(), target, not args.checkpoint)
    summary = dict(mode="checkpoint" if args.checkpoint else "synthetic", seed=args.seed,
                   width=image.shape[1], height=image.shape[0], seconds=time.perf_counter() - started,
                   parameters=sum(p.numel() for p in model.parameters()), model_config=model.config,
                   training_steps=0 if args.checkpoint else args.steps, training_losses=history,
                   note="Synthetic demonstrations are not real-sonar benchmarks.")
    if target is not None:
        metrics = Confusion(5)
        metrics.update(torch.from_numpy(prediction), torch.from_numpy(target))
        summary["synthetic_metrics"] = metrics.compute()
    (output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
    write_html(output, summary)
    print(f"Open {output / 'index.html'} for the interactive demo.")
    print(f"Preview: {output / 'preview.png'}")


if __name__ == "__main__":
    main()
