"""
Convert SmolVLM2 PyTorch weights (HuggingFace format) → Flax parameter dict
for ``SmolVLMWithExpert`` defined in ``smolvlm_flax.py``.

Usage
-----
    python -m serl_launcher.utils.convert_smolvlm \
        --model_id HuggingFaceTB/SmolVLM2-256M-Video-Instruct \
        --output_path ~/.serl/smolvlm2-256m_flax_params.pkl \
        --num_vlm_layers 16

The converted parameters are stored as a nested dict of numpy arrays and can
be loaded with ``jax.tree.map(jnp.array, params)`` into the Flax model.
"""

from __future__ import annotations

import argparse
import copy
import os
import pickle
import re
from typing import Any

import numpy as np

try:
    import torch
except ImportError:
    torch = None


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _to_np(t) -> np.ndarray:
    """PyTorch tensor → numpy, handling bfloat16."""
    if t.dtype == torch.bfloat16:
        return t.detach().float().cpu().numpy()
    return t.detach().cpu().numpy()


def _transpose_linear(w: np.ndarray) -> np.ndarray:
    """PyTorch Linear weight [out, in] → Flax Dense kernel [in, out]."""
    assert w.ndim == 2
    return w.T


def _transpose_conv2d(w: np.ndarray) -> np.ndarray:
    """PyTorch Conv2d weight [Cout, Cin, kH, kW] → Flax Conv kernel [kH, kW, Cin, Cout]."""
    assert w.ndim == 4
    return np.transpose(w, (2, 3, 1, 0))


# ---------------------------------------------------------------------------
# Vision encoder (SigLIP)
# ---------------------------------------------------------------------------

def convert_vision_model(pt_vision, prefix: str = "vision_model") -> dict:
    """Convert SmolVLMVisionTransformer weights."""
    params: dict[str, Any] = {}

    # --- embeddings ---
    emb = pt_vision.embeddings
    emb_p: dict[str, Any] = {}
    # Conv2d patch_embedding
    emb_p["patch_embedding"] = {
        "kernel": _transpose_conv2d(_to_np(emb.patch_embedding.weight)),
        "bias": _to_np(emb.patch_embedding.bias),
    }
    emb_p["position_embedding"] = _to_np(emb.position_embedding.weight)
    params["embeddings"] = emb_p

    # --- encoder layers ---
    for i, layer in enumerate(pt_vision.encoder.layers):
        lp: dict[str, Any] = {}
        # layer_norm1
        lp["layer_norm1"] = {
            "scale": _to_np(layer.layer_norm1.weight),
            "bias": _to_np(layer.layer_norm1.bias),
        }
        # self_attn
        attn = layer.self_attn
        lp["self_attn"] = {
            "q_proj": {"kernel": _transpose_linear(_to_np(attn.q_proj.weight)),
                       "bias": _to_np(attn.q_proj.bias)},
            "k_proj": {"kernel": _transpose_linear(_to_np(attn.k_proj.weight)),
                       "bias": _to_np(attn.k_proj.bias)},
            "v_proj": {"kernel": _transpose_linear(_to_np(attn.v_proj.weight)),
                       "bias": _to_np(attn.v_proj.bias)},
            "out_proj": {"kernel": _transpose_linear(_to_np(attn.out_proj.weight)),
                         "bias": _to_np(attn.out_proj.bias)},
        }
        # layer_norm2
        lp["layer_norm2"] = {
            "scale": _to_np(layer.layer_norm2.weight),
            "bias": _to_np(layer.layer_norm2.bias),
        }
        # mlp
        lp["mlp"] = {
            "fc1": {"kernel": _transpose_linear(_to_np(layer.mlp.fc1.weight)),
                    "bias": _to_np(layer.mlp.fc1.bias)},
            "fc2": {"kernel": _transpose_linear(_to_np(layer.mlp.fc2.weight)),
                    "bias": _to_np(layer.mlp.fc2.bias)},
        }
        params[f"encoder_layers_{i}"] = lp

    # --- post_layernorm ---
    params["post_layernorm"] = {
        "scale": _to_np(pt_vision.post_layernorm.weight),
        "bias": _to_np(pt_vision.post_layernorm.bias),
    }

    return params


# ---------------------------------------------------------------------------
# Connector
# ---------------------------------------------------------------------------

def convert_connector(pt_connector) -> dict:
    """Convert SmolVLMConnector (pixel shuffle + linear projection)."""
    proj = pt_connector.modality_projection.proj
    return {
        "modality_projection_proj": {
            "kernel": _transpose_linear(_to_np(proj.weight)),
            # no bias in SmolVLMSimpleMLP
        }
    }


# ---------------------------------------------------------------------------
# Text model (Llama layers)
# ---------------------------------------------------------------------------

def _convert_llama_layer(pt_layer, skip_kv: bool = False) -> dict:
    """Convert a single LlamaDecoderLayer.

    Args:
        pt_layer: PyTorch LlamaDecoderLayer.
        skip_kv: If True, omit k_proj and v_proj from self_attn.  Used for
            expert cross-attn layers whose k_proj/v_proj have been replaced
            with a different input dimension (vlm_kv_dim) and are stored
            separately as cross_k_proj / cross_v_proj.
    """
    lp: dict[str, Any] = {}
    # input_layernorm (RMSNorm)
    lp["input_layernorm"] = {"weight": _to_np(pt_layer.input_layernorm.weight)}
    # self_attn
    attn = pt_layer.self_attn
    attn_p: dict[str, Any] = {}
    proj_names = ["q_proj", "o_proj"] if skip_kv else ["q_proj", "k_proj", "v_proj", "o_proj"]
    for proj_name in proj_names:
        proj = getattr(attn, proj_name)
        d: dict[str, Any] = {"kernel": _transpose_linear(_to_np(proj.weight))}
        if proj.bias is not None:
            d["bias"] = _to_np(proj.bias)
        attn_p[proj_name] = d
    lp["self_attn"] = attn_p
    # post_attention_layernorm (RMSNorm)
    lp["post_attention_layernorm"] = {
        "weight": _to_np(pt_layer.post_attention_layernorm.weight)
    }
    # mlp
    mlp = pt_layer.mlp
    mlp_p: dict[str, Any] = {}
    for proj_name in ["gate_proj", "up_proj", "down_proj"]:
        proj = getattr(mlp, proj_name)
        d = {"kernel": _transpose_linear(_to_np(proj.weight))}
        if proj.bias is not None:
            d["bias"] = _to_np(proj.bias)
        mlp_p[proj_name] = d
    lp["mlp"] = mlp_p
    return lp


def convert_text_model(pt_text_model, num_vlm_layers: int) -> dict:
    """Convert the Llama text model (embedding + layers + norm)."""
    params: dict[str, Any] = {}
    params["embed_tokens"] = {
        "embedding": _to_np(pt_text_model.get_input_embeddings().weight)
    }
    for i in range(num_vlm_layers):
        params[f"layers_{i}"] = _convert_llama_layer(pt_text_model.layers[i])
    params["norm"] = {"weight": _to_np(pt_text_model.norm.weight)}
    return params


# ---------------------------------------------------------------------------
# Expert model
# ---------------------------------------------------------------------------

def convert_expert(pt_expert, num_expert_layers: int,
                   self_attn_every_n_layers: int = 2,
                   use_cross_attn: bool = True) -> dict:
    """Convert the ActionExpert (smaller Llama without embed_tokens).

    For cross-attn layers (where ``layer_idx % self_attn_every_n_layers != 0``),
    the PyTorch model replaces k_proj/v_proj with projections that take
    ``vlm_kv_dim`` input instead of ``expert_hidden``.  These are stored as
    ``cross_k_proj_{i}`` / ``cross_v_proj_{i}`` and must NOT be stored under
    ``layers_{i}/self_attn/k_proj`` (wrong shape for the Flax model).
    """
    params: dict[str, Any] = {}

    for i in range(num_expert_layers):
        is_cross_layer = (
            use_cross_attn
            and self_attn_every_n_layers > 0
            and i % self_attn_every_n_layers != 0
        )
        params[f"layers_{i}"] = _convert_llama_layer(
            pt_expert.layers[i], skip_kv=is_cross_layer)

    params["norm"] = {"weight": _to_np(pt_expert.norm.weight)}

    if use_cross_attn:
        for i in range(num_expert_layers):
            if self_attn_every_n_layers > 0 and i % self_attn_every_n_layers == 0:
                continue
            layer = pt_expert.layers[i]
            k_proj = layer.self_attn.k_proj
            v_proj = layer.self_attn.v_proj
            params[f"cross_k_proj_{i}"] = {
                "kernel": _transpose_linear(_to_np(k_proj.weight))
            }
            if k_proj.bias is not None:
                params[f"cross_k_proj_{i}"]["bias"] = _to_np(k_proj.bias)
            params[f"cross_v_proj_{i}"] = {
                "kernel": _transpose_linear(_to_np(v_proj.weight))
            }
            if v_proj.bias is not None:
                params[f"cross_v_proj_{i}"]["bias"] = _to_np(v_proj.bias)

    return params


# ---------------------------------------------------------------------------
# Full model conversion
# ---------------------------------------------------------------------------

def convert_smolvlm_with_expert(
    model_id: str = "HuggingFaceTB/SmolVLM2-256M-Video-Instruct",
    num_vlm_layers: int = 16,
    num_expert_layers: int = -1,
    expert_width_multiplier: float = 0.75,
    attention_mode: str = "cross_attn",
    self_attn_every_n_layers: int = 2,
    load_vlm_weights: bool = True,
    device: str = "cpu",
) -> dict:
    """Build the PyTorch SmolVLMWithExpertModel, extract weights, convert to
    Flax-compatible numpy dict.

    Returns nested dict matching the Flax ``SmolVLMWithExpert`` param tree.
    """
    if torch is None:
        raise ImportError("PyTorch is required for weight conversion.")

    # Import and build the PyTorch model
    import sys
    smolvla_dir = os.path.join(
        os.path.dirname(__file__), "..", "..", "..", "third_party",
        "lerobot", "src")
    if smolvla_dir not in sys.path:
        sys.path.insert(0, smolvla_dir)

    from lerobot.policies.smolvla.smolvlm_with_expert import SmolVLMWithExpertModel

    pt_model = SmolVLMWithExpertModel(
        model_id=model_id,
        load_vlm_weights=load_vlm_weights,
        train_expert_only=True,
        freeze_vision_encoder=True,
        attention_mode=attention_mode,
        num_expert_layers=num_expert_layers,
        num_vlm_layers=num_vlm_layers,
        self_attn_every_n_layers=self_attn_every_n_layers,
        expert_width_multiplier=expert_width_multiplier,
        device=device,
    )
    pt_model.eval()

    actual_num_vlm_layers = pt_model.num_vlm_layers
    actual_num_expert_layers = pt_model.num_expert_layers

    # Build Flax params dict
    flax_params: dict[str, Any] = {}

    # Vision
    flax_params["vision_model"] = convert_vision_model(
        pt_model.get_vlm_model().vision_model)

    # Connector
    flax_params["connector"] = convert_connector(
        pt_model.get_vlm_model().connector)

    # Text model
    flax_params["text_model"] = convert_text_model(
        pt_model.get_vlm_model().text_model,
        actual_num_vlm_layers)

    # Expert
    use_cross = "cross" in attention_mode
    flax_params["expert"] = convert_expert(
        pt_model.lm_expert,
        actual_num_expert_layers,
        self_attn_every_n_layers=self_attn_every_n_layers,
        use_cross_attn=use_cross)

    return flax_params, pt_model


def save_params(params: dict, path: str):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(params, f)
    print(f"Saved Flax params to {path}")


def load_params(path: str) -> dict:
    with open(path, "rb") as f:
        return pickle.load(f)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Convert SmolVLM2 PyTorch weights to Flax")
    parser.add_argument("--model_id", default="HuggingFaceTB/SmolVLM2-256M-Video-Instruct",
                        help="HuggingFace model ID (default: 256M)")
    parser.add_argument("--output_path", default=None,
                        help="Output path (default: ~/.serl/smolvlm_<variant>_flax_params.pkl)")
    parser.add_argument("--num_vlm_layers", type=int, default=16)
    parser.add_argument("--num_expert_layers", type=int, default=-1)
    parser.add_argument("--expert_width_multiplier", type=float, default=0.75)
    parser.add_argument("--attention_mode", default="cross_attn")
    parser.add_argument("--self_attn_every_n_layers", type=int, default=2)
    parser.add_argument("--load_vlm_weights", type=bool, default=True,
                        help="Load pretrained VLM weights (default: True)")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    if args.output_path is None:
        variant = args.model_id.split("/")[-1].replace("-Video-Instruct", "").lower()
        args.output_path = os.path.expanduser(
            f"~/.serl/{variant}_flax_params.pkl")

    print(f"Model:        {args.model_id}")
    print(f"VLM layers:   {args.num_vlm_layers}")
    print(f"Expert mult:  {args.expert_width_multiplier}")
    print(f"Attn mode:    {args.attention_mode}")
    print(f"Load weights: {args.load_vlm_weights}")
    print(f"Output:       {args.output_path}")
    print()

    params, pt_model = convert_smolvlm_with_expert(
        model_id=args.model_id,
        num_vlm_layers=args.num_vlm_layers,
        num_expert_layers=args.num_expert_layers,
        expert_width_multiplier=args.expert_width_multiplier,
        attention_mode=args.attention_mode,
        self_attn_every_n_layers=args.self_attn_every_n_layers,
        load_vlm_weights=args.load_vlm_weights,
        device=args.device,
    )

    total_params = sum(v.size for v in _iter_leaves(params))
    print(f"Total converted parameters: {total_params:,}")
    save_params(params, args.output_path)


def _iter_leaves(d):
    """Iterate over all numpy array leaves in a nested dict."""
    if isinstance(d, np.ndarray):
        yield d
    elif isinstance(d, dict):
        for v in d.values():
            yield from _iter_leaves(v)


if __name__ == "__main__":
    main()
