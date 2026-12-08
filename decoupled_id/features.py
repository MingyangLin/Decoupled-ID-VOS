"""Frozen patch features and mask pooling with a shared full-frame letterbox."""
from contextlib import nullcontext
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

try:
    from scipy import ndimage
except ImportError:
    ndimage = None


OPENAI_L14_SHA256 = "b8cca3fd41ae0c99ba7e8951adf17d267cdb84cd88be6f7c2e0eca1737a03836"


def _letterbox(image, size, resample, fill):
    width, height = size
    scale = min(width / image.width, height / image.height)
    shape = (max(1, round(scale * image.width)), max(1, round(scale * image.height)))
    resized = image.resize(shape, resample=resample)
    output = Image.new(image.mode, size, fill)
    output.paste(resized, ((width - shape[0]) // 2, (height - shape[1]) // 2))
    return output


class RGBSmoke:
    """Small image-derived feature map for testing the pipeline on a CPU."""

    size = (64, 64)
    grid = (16, 16)
    metadata = dict(encoder="rgb-smoke", weights=None, layer="mean RGB and luminance",
                    input_size=[64, 64], grid=[16, 16], dtype="float32", device="cpu")

    def encode(self, images):
        result = []
        for image in images:
            aligned = _letterbox(image, self.size, Image.Resampling.BILINEAR, (0, 0, 0))
            rgb = np.asarray(aligned.resize(self.grid, Image.Resampling.BOX), dtype=np.float32) / 255.0
            result.append(np.concatenate((rgb, 1.0 - rgb.mean(axis=2, keepdims=True)), axis=2))
        return result


class OpenCLIP:
    def __init__(self, weights, device):
        import torch
        import open_clip

        if not weights or str(weights).lower() in {"none", "random"}:
            raise ValueError("openclip requires a pretrained tag or a checkpoint file")
        self.torch = torch
        self.device = torch.device(device)
        weights = str(weights)
        model_name = "ViT-L-14-quickgelu" if weights == "openai" else "ViT-L-14"
        checkpoint = Path(weights)
        if checkpoint.is_file():
            checkpoint_sha = sha256()
            with checkpoint.open("rb") as handle:
                for chunk in iter(lambda: handle.read(1 << 20), b""):
                    checkpoint_sha.update(chunk)
            weight_ref = {"file": checkpoint.name, "sha256": checkpoint_sha.hexdigest()}
        else:
            if weights not in open_clip.list_pretrained_tags_by_model(model_name):
                raise ValueError(f"unknown {model_name} pretrained tag or absent checkpoint: {weights}")
            weight_ref = {"tag": weights}

        if weight_ref.get("sha256") == OPENAI_L14_SHA256:
            # Official OpenAI release is a TorchScript archive. Load only its
            # visual weights into the matching QuickGELU tower, with strict keys.
            model_name = "ViT-L-14-quickgelu"
            model = open_clip.create_model(model_name, device="cpu")
            script = torch.jit.load(str(checkpoint), map_location="cpu")
            visual_weights = {k.removeprefix("visual."): v for k, v in script.state_dict().items()
                              if k.startswith("visual.")}
            model.visual.load_state_dict(visual_weights, strict=True)
            del script, visual_weights
            print(f"Loaded verified OpenAI visual weights into {model_name} (strict key match).")
        else:
            model = open_clip.create_model(model_name, pretrained=weights, device="cpu",
                                           require_pretrained=True)
        self.visual = model.visual.to(self.device).eval().requires_grad_(False)
        cfg = open_clip.get_model_preprocess_cfg(model)
        self.mean = np.asarray(cfg["mean"], dtype=np.float32)
        self.std = np.asarray(cfg["std"], dtype=np.float32)
        self.fill = tuple(int(round(v * 255)) for v in self.mean)
        h, w = self.visual.image_size
        self.size = (w, h)
        gh, gw = self.visual.grid_size
        self.grid = (gw, gh)
        self.amp = None
        if self.device.type == "cuda":
            self.amp = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        self.metadata = dict(encoder="openclip", model=model_name, weights=weight_ref,
                             open_clip_torch=version("open-clip-torch"), torch=str(torch.__version__),
                             layer="final visual transformer block, post-LN, pre-projection",
                             input_size=[h, w], grid=[gh, gw], device=str(self.device),
                             dtype=str(self.amp or torch.float32), mean=self.mean.tolist(), std=self.std.tolist())

    def encode(self, images):
        data = []
        for image in images:
            aligned = _letterbox(image, self.size, Image.Resampling.BICUBIC, self.fill)
            array = np.asarray(aligned, dtype=np.float32) / 255
            data.append(((array - self.mean) / self.std).transpose(2, 0, 1))
        batch = self.torch.from_numpy(np.stack(data)).to(self.device)
        autocast = self.torch.autocast("cuda", dtype=self.amp) if self.amp else nullcontext()
        with self.torch.inference_mode(), autocast:
            maps = self.visual.forward_intermediates(
                batch, indices=[-1], normalize_intermediates=True,
                intermediates_only=True, output_fmt="NCHW")["image_intermediates"][-1]
        if tuple(maps.shape[-2:]) != self.grid[::-1]:
            raise ValueError("unexpected OpenCLIP spatial grid")
        return maps.permute(0, 2, 3, 1).float().cpu().numpy()


def aligned_mask(mask, input_size):
    source = Image.fromarray(np.multiply(mask, 255, dtype=np.uint8, order="C"))
    return np.asarray(_letterbox(source, input_size, Image.Resampling.BOX, 0)) > 0


def _pool(features, mask):
    gh, gw, _ = features.shape
    h, w = mask.shape
    support = mask.reshape(gh, h // gh, gw, w // gw).mean(axis=(1, 3), dtype=np.float32)
    if not support.any():
        return None
    vec = np.einsum("ij,ijd->d", support, features)
    norm = float(np.linalg.norm(vec))
    if not np.isfinite(norm):
        raise ValueError("nonfinite patch descriptor")
    return vec / norm if norm > 1e-8 else None


def content_mask(source_size, input_size):
    valid = Image.new("L", source_size, 255)
    return np.asarray(_letterbox(valid, input_size, Image.Resampling.NEAREST, 0)) > 0


def _morphology(foreground):
    if ndimage is not None:
        # SciPy's nearest border replicates edge pixels, as PIL rank filters do.
        raw = foreground.view(np.uint8)
        eroded = ndimage.minimum_filter(raw, size=3, mode="nearest").view(bool)
        dilated = ndimage.maximum_filter(raw, size=9, mode="nearest").view(bool)
        return eroded, dilated
    image = Image.fromarray(foreground.astype(np.uint8) * 255)
    eroded = np.asarray(image.filter(ImageFilter.MinFilter(3))) > 0
    dilated = np.asarray(image.filter(ImageFilter.MaxFilter(9))) > 0
    return eroded, dilated


def descriptors(features, foreground, occupied, content):
    eroded, dilated = _morphology(foreground)
    appearance = _pool(features, eroded if eroded.any() else foreground)
    ring = dilated & ~occupied & content
    return appearance, _pool(features, ring)

