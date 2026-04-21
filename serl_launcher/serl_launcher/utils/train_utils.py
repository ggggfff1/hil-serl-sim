import os
import pickle as pkl
import requests
from collections import defaultdict
from tqdm import tqdm
import matplotlib.pyplot as plt

import imageio
import jax
import jax.numpy as jnp
import numpy as np
import tensorflow as tf
import wandb
from flax.core import frozen_dict
from flax.training import checkpoints

def ask_for_frame(images_dict):    
    # Create a new figure
    fig, axes = plt.subplots(5, 5, figsize=(15, 20))
    
    # Flatten the axes array for easier indexing
    axes = axes.flatten()
    for i, (idx, img) in enumerate(images_dict.items()):
        # Display the image
        axes[i].imshow(img)
        
        # Remove axis ticks
        axes[i].set_xticks([])
        axes[i].set_yticks([])
        
        # Overlay the index number
        axes[i].text(10, 30, str(idx), color='white', fontsize=12, 
                     bbox=dict(facecolor='black', alpha=0.7))
    
    plt.tight_layout()
    plt.show(block=False)

    while True:
        try:
            first_success = int(input("First success frame number: "))
            assert first_success in images_dict.keys()
            break
        except:
            continue

    plt.close(fig)
    
    return first_success

def concat_batches(offline_batch, online_batch, axis=1):
    batch = defaultdict(list)

    if not isinstance(offline_batch, dict):
        offline_batch = offline_batch.unfreeze()

    if not isinstance(online_batch, dict):
        online_batch = online_batch.unfreeze()

    for k, v in offline_batch.items():
        if type(v) is dict:
            batch[k] = concat_batches(offline_batch[k], online_batch[k], axis=axis)
        else:
            batch[k] = jnp.concatenate((offline_batch[k], online_batch[k]), axis=axis)

    return frozen_dict.freeze(batch)


def load_recorded_video(
    video_path: str,
):
    with tf.io.gfile.GFile(video_path, "rb") as f:
        video = np.array(imageio.mimread(f, "MP4")).transpose((0, 3, 1, 2))
        assert video.shape[1] == 3, "Numpy array should be (T, C, H, W)"

    return wandb.Video(video, fps=20)


def _unpack(batch):
    """
    Helps to minimize CPU to GPU transfer.
    Assuming that if next_observation is missing, it's combined with observation:

    :param batch: a batch of data from the replay buffer, a dataset dict
    :return: a batch of unpacked data, a dataset dict
    """

    for pixel_key in batch["observations"].keys():
        if pixel_key not in batch["next_observations"]:
            obs_pixels = batch["observations"][pixel_key][:, :-1, ...]
            next_obs_pixels = batch["observations"][pixel_key][:, 1:, ...]

            obs = batch["observations"].copy(add_or_replace={pixel_key: obs_pixels})
            next_obs = batch["next_observations"].copy(
                add_or_replace={pixel_key: next_obs_pixels}
            )
            batch = batch.copy(
                add_or_replace={"observations": obs, "next_observations": next_obs}
            )

    return batch


def load_resnet18_params(agent, image_keys=("image",)):
    """Load ImageNet pretrained ResNet18 weights into a FlowMatchingAgent's backbone.

    Run examples/convert_resnet18_imagenet.py once to generate ~/.serl/resnet18_params.pkl.

    The function searches for the backbone parameter path automatically, so it works
    regardless of how Flax names the submodules internally.
    """
    from flax.traverse_util import flatten_dict, unflatten_dict

    file_path = os.path.expanduser("~/.serl/resnet18_params.pkl")
    if not os.path.exists(file_path):
        raise FileNotFoundError(
            f"ResNet18 pretrained weights not found at '{file_path}'.\n"
            "Run: python examples/convert_resnet18_imagenet.py"
        )

    with open(file_path, "rb") as f:
        encoder_params = pkl.load(f)  # top-level keys: conv_init, norm_init, ResNetBlock_*

    total = sum(np.array(v).size for v in jax.tree_util.tree_leaves(encoder_params))
    print(f"Loaded {total / 1e6:.3f}M parameters from ResNet-18 pretrained on ImageNet-1K")

    # ── Find backbone path in agent params ──────────────────────────────────
    # We search for a path that ends with backbone_{image_key}/conv_init/kernel
    # to locate where the ResNetEncoder lives in the param tree.
    new_params = agent.state.params  # may be FrozenDict or plain dict
    flat = flatten_dict(new_params)

    for image_key in image_keys:
        # Find the path prefix of conv_init/kernel that belongs to this image_key.
        # Flax names dict-valued module fields as fieldname_key (e.g. image_encoders_front),
        # so we look for any path ending with conv_init/kernel that contains image_key.
        prefix = None
        for path in flat:
            if path[-2:] == ("conv_init", "kernel") and any(
                image_key in part for part in path
            ):
                prefix = path[:-2]  # everything before conv_init/kernel
                break

        if prefix is None:
            print(f"WARNING: could not find backbone params for image_key='{image_key}'.")
            print("Available paths with 'conv_init':")
            for p in flat:
                if "conv_init" in p:
                    print("  ", "/".join(p))
            continue

        replaced = 0
        # encoder_params top-level keys: conv_init, norm_init, ResNetBlock_N, ...
        for top_key, subtree in encoder_params.items():
            sub_flat = flatten_dict({top_key: subtree})
            for suffix, val in sub_flat.items():
                full_path = prefix + suffix
                if full_path in flat:
                    flat[full_path] = np.array(val)
                    replaced += 1

        print(f"replaced {replaced} param arrays in backbone_{image_key}")

    new_params = unflatten_dict(flat)
    agent = agent.replace(state=agent.state.replace(params=new_params))
    return agent


def load_resnet10_params(agent, image_keys=("image",), public=True):
    """
    Load pretrained resnet10 params from github release to an agent.
    :return: agent with pretrained resnet10 params
    """
    file_name = "resnet10_params.pkl"
    if not public:  # if github repo is not public, load from local file
        with open(file_name, "rb") as f:
            encoder_params = pkl.load(f)
    else:  # when repo is released, download from url
        # Construct the full path to the file
        file_path = os.path.expanduser("~/.serl/")
        if not os.path.exists(file_path):
            os.makedirs(file_path)
        file_path = os.path.join(file_path, file_name)
        # Check if the file exists
        if os.path.exists(file_path):
            print(f"The ResNet-10 weights already exist at '{file_path}'.")
        else:
            url = f"https://github.com/rail-berkeley/serl/releases/download/resnet10/{file_name}"
            print(f"Downloading file from {url}")

            # Streaming download with progress bar
            try:
                response = requests.get(url, stream=True)
                total_size = int(response.headers.get("content-length", 0))
                block_size = 1024  # 1 Kibibyte
                t = tqdm(total=total_size, unit="iB", unit_scale=True)
                with open(file_path, "wb") as f:
                    for data in response.iter_content(block_size):
                        t.update(len(data))
                        f.write(data)
                t.close()
                if total_size != 0 and t.n != total_size:
                    raise Exception("Error, something went wrong with the download")
            except Exception as e:
                raise RuntimeError(e)
            print("Download complete!")

        with open(file_path, "rb") as f:
            encoder_params = pkl.load(f)

    param_count = sum(x.size for x in jax.tree_util.tree_leaves(encoder_params))
    print(
        f"Loaded {param_count/1e6}M parameters from ResNet-10 pretrained on ImageNet-1K"
    )

    from flax.traverse_util import flatten_dict, unflatten_dict

    new_params = agent.state.params
    flat = flatten_dict(new_params)

    for image_key in image_keys:
        # Dynamically find the backbone path for this image_key.
        # Works with both BC agents (encoder/encoder_{key}/...) and FM agents (image_encoders_{key}/backbone/...).
        prefix = None
        for path in flat:
            if path[-2:] == ("conv_init", "kernel") and any(image_key in part for part in path):
                prefix = path[:-2]
                break

        if prefix is None:
            # Fallback: try old BC-style path
            try:
                old_path = ("modules_actor", "encoder", f"encoder_{image_key}")
                test_key = old_path + ("conv_init", "kernel")
                if test_key in flat:
                    prefix = old_path
            except:
                pass

        if prefix is None:
            print(f"WARNING: could not find backbone params for image_key='{image_key}'")
            continue

        replaced = 0
        # encoder_params has structure like {conv_init: {kernel: ...}, ResNetBlock_0: {...}, ...}
        flat_enc = flatten_dict(encoder_params)
        for suffix, val in flat_enc.items():
            full_path = prefix + suffix
            if full_path in flat:
                flat[full_path] = np.array(val)
                replaced += 1

        print(f"replaced {replaced} param arrays for {image_key}")

    new_params = unflatten_dict(flat)
    agent = agent.replace(state=agent.state.replace(params=new_params))
    return agent


def load_mobilenetv2_params(agent, image_keys=("image",)):
    """Load ImageNet pretrained MobileNetV2 weights into an agent's backbone.

    Run examples/convert_mobilenetv2_imagenet.py once to generate
    ~/.serl/mobilenetv2_params.pkl.

    The pkl is a flat dict of conv kernels and GroupNorm scale/bias
    (same format as the ResNet pkl files).
    """
    from flax.traverse_util import flatten_dict, unflatten_dict

    file_path = os.path.expanduser("~/.serl/mobilenetv2_params.pkl")
    if not os.path.exists(file_path):
        raise FileNotFoundError(
            f"MobileNetV2 pretrained weights not found at '{file_path}'.\n"
            "Run: python examples/convert_mobilenetv2_imagenet.py"
        )

    with open(file_path, "rb") as f:
        encoder_params = pkl.load(f)

    total = sum(
        np.array(v).size for v in jax.tree_util.tree_leaves(encoder_params)
    )
    print(f"Loaded {total / 1e6:.3f}M parameters from MobileNetV2 pretrained on ImageNet-1K")

    new_params = agent.state.params
    flat = flatten_dict(new_params)

    for image_key in image_keys:
        # MobileNetV2 backbone param paths contain "stem/Conv_0/kernel"
        prefix = None
        for path in flat:
            if len(path) >= 3 and path[-3:] == ("stem", "Conv_0", "kernel") and any(
                image_key in part for part in path
            ):
                prefix = path[:-3]
                break

        if prefix is None:
            print(f"WARNING: could not find MobileNetV2 backbone params for image_key='{image_key}'")
            print("Available paths with 'stem':")
            for p in flat:
                if "stem" in p:
                    print("  ", "/".join(p))
            continue

        replaced = 0
        flat_enc = flatten_dict(encoder_params)
        for suffix, val in flat_enc.items():
            full_path = prefix + suffix
            if full_path in flat:
                flat[full_path] = np.array(val)
                replaced += 1

        print(f"replaced {replaced} param arrays in backbone_{image_key}")

    new_params = unflatten_dict(flat)
    agent = agent.replace(state=agent.state.replace(params=new_params))
    return agent
