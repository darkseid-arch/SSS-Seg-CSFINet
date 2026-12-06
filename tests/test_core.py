import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from csfinet import CSFINet
from csfinet.data import SegmentationDataset, validate_disjoint, CLASSES, COLORS, augment_pair
from csfinet.losses import MixtureLoss
from csfinet.metrics import Confusion
from csfinet.model import BFFM, CFSM, VGGEncoder
from run import sliding_logits

torch.set_num_threads(2)


@pytest.mark.parametrize("shape", [(32, 32), (35, 49)])
def test_complete_model_gradients(shape):
    torch.manual_seed(7)
    model = CSFINet(base=8, channels=8, fusion_window=4)
    image = torch.rand(2, 3, *shape)
    target = torch.randint(0, 5, (2, *shape))
    target[:, :2] = 255
    result = model(image)
    assert result["logits"].shape == (2, 5, *shape)
    loss = MixtureLoss()(result, target)
    loss.backward()
    assert torch.isfinite(loss)
    for name, p in model.named_parameters():
        assert p.grad is not None, name
        assert torch.isfinite(p.grad).all(), name


def test_checkpoint_and_threshold(tmp_path):
    model = CSFINet(base=8, channels=8, fusion_window=4).eval()
    model.update_threshold(1.)
    model.update_threshold(0.5)
    assert 0.5 < model.cfsm.threshold < 0.9
    path = tmp_path / "model.pt"
    torch.save(dict(config=model.config, state=model.state_dict()), path)
    state = torch.load(path, weights_only=True)
    other = CSFINet(**state["config"]).eval()
    other.load_state_dict(state["state"])
    x = torch.rand(1, 3, 35, 49)
    with torch.no_grad():
        torch.testing.assert_close(model(x)["logits"], other(x)["logits"])
    assert model.cfsm.threshold == other.cfsm.threshold


def test_full_and_single_window_fusion():
    torch.manual_seed(1)
    full, window = BFFM(8, window=0, dropout=0).eval(), BFFM(8, window=8, dropout=0).eval()
    window.load_state_dict(full.state_dict())
    main = torch.rand(2, 8, 5, 7)
    supplements = [torch.rand(2, 8, 3, 4) for _ in range(4)]
    with torch.no_grad():
        torch.testing.assert_close(full(main, supplements), window(main, supplements))


def test_padded_fusion_gradients():
    block = BFFM(8, window=4, dropout=0)
    main = torch.rand(2, 8, 7, 9, requires_grad=True)
    result = block(main, [torch.rand(2, 8, 3, 2) for _ in range(4)])
    assert result.shape == main.shape
    result.square().mean().backward()
    assert torch.isfinite(main.grad).all()


def test_ignore_loss_and_known_metrics():
    logits = torch.randn(1, 5, 4, 4, requires_grad=True)
    loss = MixtureLoss()(logits, torch.full((1, 4, 4), 255))
    loss.backward()
    assert loss.item() == 0 and torch.isfinite(logits.grad).all()
    m = Confusion(2)
    m.update(torch.tensor([0, 1, 1, 0]), torch.tensor([0, 0, 1, 255]))
    assert m.compute()["mIoU"] == pytest.approx(0.5)
    assert m.compute()["mPA"] == pytest.approx(0.75)
    confident = torch.full((1, 5, 4, 4), -20.)
    confident[:, 2] = 20
    assert MixtureLoss()(confident, torch.full((1, 4, 4), 2)).item() < 1e-3


def test_palette_augmentation_and_disjoint(tmp_path):
    labels = (np.arange(32 * 32).reshape(32, 32) % 5).astype(np.uint8)
    Image.fromarray(np.array(COLORS, dtype=np.uint8)[labels]).save(tmp_path / "mask.png")
    Image.fromarray(np.repeat(labels[..., None], 3, axis=2)).save(tmp_path / "image.png")
    path = tmp_path / "train.json"
    path.write_text(json.dumps([dict(image="image.png", mask="mask.png", group="source1")]))
    x, y = SegmentationDataset(path)[0]
    assert set(y.unique().tolist()) == set(range(5))
    assert len(CLASSES) == 5
    aug_x, aug_y = augment_pair(x, y)
    assert aug_x.shape == x.shape and aug_y.shape == y.shape
    assert set(aug_y.unique().tolist()) <= set(range(5)) | {255}
    with pytest.raises(ValueError, match="overlapping"):
        validate_disjoint(path, path)


def test_pretrained_vgg_loader(tmp_path):
    encoder = VGGEncoder(8)
    indices = (0, 2, 5, 7, 10, 12, 14, 17, 19, 21, 24, 26, 28)
    convs = [m for m in encoder.modules() if isinstance(m, torch.nn.Conv2d)]
    state = {}
    for i, conv in zip(indices, convs):
        state[f"features.{i}.weight"] = torch.full_like(conv.weight, 0.1)
        state[f"features.{i}.bias"] = torch.full_like(conv.bias, 0.2)
    path = tmp_path / "vgg.pt"
    torch.save(state, path)
    encoder.load_vgg16(path)
    assert torch.allclose(convs[-1].weight, torch.full_like(convs[-1].weight, 0.1))
    with pytest.raises(ValueError, match="matching"):
        VGGEncoder(16).load_vgg16(path)


def test_tiled_inference():
    model = CSFINet(base=8, channels=8, fusion_window=4).eval()
    result = sliding_logits(model, torch.rand(1, 3, 37, 49), tile=32, overlap=8)
    assert result.shape == (1, 5, 37, 49) and torch.isfinite(result).all()


@pytest.mark.parametrize("disabled", ["selection", "multiscale", "global_modeling", "branch_fusion"])
def test_component_ablation(disabled):
    model = CSFINet(base=8, channels=8, fusion_window=4, **{disabled: False}).eval()
    with torch.no_grad():
        assert torch.isfinite(model(torch.rand(1, 3, 32, 32))["logits"]).all()


def test_source_group_split(tmp_path):
    images, masks = tmp_path / "images", tmp_path / "masks"
    images.mkdir()
    masks.mkdir()
    groups = {}
    for i in range(12):
        name = f"{i:02d}.png"
        Image.fromarray(np.zeros((32, 32), dtype=np.uint8)).save(images / name)
        Image.fromarray(np.zeros((32, 32), dtype=np.uint8)).save(masks / name)
        groups[name] = f"survey_{i // 2}"
    mapping = tmp_path / "groups.json"
    mapping.write_text(json.dumps(groups))
    output = tmp_path / "splits"
    root = Path(__file__).resolve().parents[1]
    subprocess.run([sys.executable, str(root / "prepare_data.py"), "split", "--images", str(images),
                    "--masks", str(masks), "--groups", str(mapping), "--output", str(output)], check=True)
    paths = [output / f"{name}.json" for name in ("train", "val", "test")]
    validate_disjoint(*paths)
    assert sum(len(json.loads(path.read_text())) for path in paths) == 12
