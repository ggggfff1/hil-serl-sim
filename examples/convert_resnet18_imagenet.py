#!/usr/bin/env python3
"""Convert torchvision ResNet18 ImageNet weights to hil-serl-sim Flax format.

Usage (run once):
    cd ~/robot/hil-serl-sim/examples
    python convert_resnet18_imagenet.py

Output: ~/.serl/resnet18_params.pkl
"""

import os
import sys
import pickle as pkl
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))


# ──────────────────────────────────────────────────────────────────────────────
# 1. Discover Flax ResNetEncoder parameter structure
# ──────────────────────────────────────────────────────────────────────────────
print("Initialising Flax ResNet18 to discover parameter structure...")
import jax
import jax.numpy as jnp
from flax.traverse_util import flatten_dict, unflatten_dict
from serl_launcher.vision.resnet_v1 import ResNetEncoder, ResNetBlock

flax_model = ResNetEncoder(
    stage_sizes=(2, 2, 2, 2),
    block_cls=ResNetBlock,
    pre_pooling=False,
    pooling_method="none",
)
dummy = jnp.zeros((1, 128, 128, 3), dtype=jnp.float32)
flax_params = flax_model.init(jax.random.PRNGKey(0), dummy)["params"]

flat_flax = flatten_dict(flax_params)
print("\nFlax ResNet18 param structure:")
for k, v in sorted(flat_flax.items()):
    print(f"  {'/'.join(k)}: {v.shape}")

# Detect the GroupNorm class name used (MyGroupNorm or GroupNorm)
norm_class = None
for k in flat_flax:
    for part in k:
        if part.startswith("MyGroupNorm") or part.startswith("GroupNorm"):
            norm_class = part.rsplit("_", 1)[0]  # strip trailing index
            break
    if norm_class:
        break
assert norm_class is not None, "Could not detect GroupNorm class name"
print(f"\nDetected norm class name: {norm_class}")


# ──────────────────────────────────────────────────────────────────────────────
# 2. Load PyTorch ResNet18 ImageNet weights
# ──────────────────────────────────────────────────────────────────────────────
print("\nLoading torchvision ResNet18 with ImageNet weights...")
try:
    import torch
    import torchvision.models as models
except ImportError:
    sys.exit("torch/torchvision not installed. Run: pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu")

torch_model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
torch_model.eval()
sd = {k: v.numpy() for k, v in torch_model.state_dict().items()}
print(f"Loaded {sum(v.size for v in sd.values()) / 1e6:.2f}M PyTorch params")


# ──────────────────────────────────────────────────────────────────────────────
# 3. Weight conversion helpers
# ──────────────────────────────────────────────────────────────────────────────
def to_flax_conv(w):
    """PyTorch (O, I, H, W) → Flax (H, W, I, O)"""
    return np.transpose(w, (2, 3, 1, 0))


def to_flax_conv_1x1(w):
    """PyTorch (O, I, 1, 1) → Flax (1, 1, I, O)"""
    return np.transpose(w, (2, 3, 1, 0))


# ──────────────────────────────────────────────────────────────────────────────
# 4. Build the converted params dict (matching Flax structure)
# ──────────────────────────────────────────────────────────────────────────────
# PyTorch layer → (Flax block name, has_downsample)
BLOCK_MAP = [
    ("layer1.0", "ResNetBlock_0", False),
    ("layer1.1", "ResNetBlock_1", False),
    ("layer2.0", "ResNetBlock_2", True),
    ("layer2.1", "ResNetBlock_3", False),
    ("layer3.0", "ResNetBlock_4", True),
    ("layer3.1", "ResNetBlock_5", False),
    ("layer4.0", "ResNetBlock_6", True),
    ("layer4.1", "ResNetBlock_7", False),
]

converted = {}

# Stem
converted["conv_init"] = {"kernel": to_flax_conv(sd["conv1.weight"])}
converted["norm_init"] = {
    "scale": sd["bn1.weight"],
    "bias": sd["bn1.bias"],
}

# Blocks
for pt_name, flax_name, has_proj in BLOCK_MAP:
    block = {
        "Conv_0": {"kernel": to_flax_conv(sd[f"{pt_name}.conv1.weight"])},
        f"{norm_class}_0": {
            "scale": sd[f"{pt_name}.bn1.weight"],
            "bias": sd[f"{pt_name}.bn1.bias"],
        },
        "Conv_1": {"kernel": to_flax_conv(sd[f"{pt_name}.conv2.weight"])},
        f"{norm_class}_1": {
            "scale": sd[f"{pt_name}.bn2.weight"],
            "bias": sd[f"{pt_name}.bn2.bias"],
        },
    }
    if has_proj:
        block["conv_proj"] = {
            "kernel": to_flax_conv_1x1(sd[f"{pt_name}.downsample.0.weight"])
        }
        block["norm_proj"] = {
            "scale": sd[f"{pt_name}.downsample.1.weight"],
            "bias": sd[f"{pt_name}.downsample.1.bias"],
        }
    converted[flax_name] = block


# ──────────────────────────────────────────────────────────────────────────────
# 5. Shape-check against Flax param structure
# ──────────────────────────────────────────────────────────────────────────────
print("\nShape verification (converted → expected Flax shape):")
flat_converted = flatten_dict(converted)
errors = []
for k, v in flat_converted.items():
    if k in flat_flax:
        expected = flat_flax[k].shape
        got = v.shape
        status = "✓" if got == expected else f"MISMATCH (expected {expected})"
        print(f"  {'/'.join(k)}: {got}  {status}")
        if got != expected:
            errors.append(k)
    else:
        print(f"  {'/'.join(k)}: {v.shape}  [NOT IN FLAX TREE]")

if errors:
    print(f"\nWARNING: {len(errors)} shape mismatch(es). Check the conversion.")
else:
    print("\nAll shapes match!")


# ──────────────────────────────────────────────────────────────────────────────
# 6. Save
# ──────────────────────────────────────────────────────────────────────────────
save_dir = os.path.expanduser("~/.serl")
os.makedirs(save_dir, exist_ok=True)
save_path = os.path.join(save_dir, "resnet18_params.pkl")

with open(save_path, "wb") as f:
    pkl.dump(converted, f)

total_params = sum(v.size for v in flat_converted.values())
print(f"\nSaved {total_params / 1e6:.3f}M parameters → {save_path}")
print("Done. You can now use --fm_use_pretrained_backbone in train_bc.py.")
