#!/usr/bin/env python3
# Licence: this script is derived from HYPIR's inference code (HYPIR/enhancer/sd2.py and configs/sd2_gradio.yaml in
# https://github.com/XPixelGroup/HYPIR: the LoRA setup, timestep and one-step sampling follow it). It is therefore
# NOT covered by Denoise's own licence (The Unlicense) but by the HYPIR Software License Agreement
# (scripts/neural/licenses/LICENSE-HYPIR.txt): non-commercial use only; commercial use needs SupPixel's permission.
"""Builds the Core ML model behind Denoise's "Neural Detail" mode (stills).

HYPIR-SD2 (XPixelGroup / SupPixel, https://github.com/XPixelGroup/HYPIR; non-commercial use only, weights not to be
redistributed: see scripts/neural/licenses/LICENSE-HYPIR.txt) is a one-step diffusion restorer:
Stable Diffusion 2.1 base with a LoRA, run once at a fixed timestep. This script

  1. loads SD 2.1 base and the HYPIR LoRA and merges the LoRA into the UNet weights,
  2. bakes the text prompt in as a constant (the app never needs a text encoder),
  3. wraps encode -> one UNet step -> decode into one module: 512x512 sRGB image in, 512x512 image out,
  4. converts it to a Core ML ML Program (FP16) and installs it where the app looks for it:
     ~/Library/Application Support/Denoise/Models/HYPIR-SD2.mlpackage

The app tiles full images through this model and keeps only the fine detail it adds (see Neural.swift).

The app runs this itself (Neural Detail -> Set Up AI Model... -> Download & Build), in a private Python environment
it sets up with uv, and deletes everything but the compiled model afterwards. To run it by hand instead
(once: ~3.6 GB of weights, then about a minute to convert on an M1 Pro):
    uv venv --python 3.12 .venv-neural
    uv pip install --python .venv-neural/bin/python -r scripts/neural/requirements.txt
    .venv-neural/bin/python scripts/neural/convert_hypir.py

Options: --base DIR / --lora FILE to use already downloaded weights; --out PATH; --check (compare Core ML with PyTorch).
"""
import argparse, os, sys, time
import numpy as np
import torch
import torch.nn as nn

PROMPT = "a photo with shallow depth of field, in-focus subject, smoothly blurred out-of-focus background"
MODEL_T = 200        # HYPIR's fixed timestep (model_t = coeff_t = 200)
LORA_RANK = 256
LORA_MODULES = ["to_k", "to_q", "to_v", "to_out.0", "conv", "conv1", "conv2", "conv_shortcut", "conv_out",
                "proj_in", "proj_out", "ff.net.2", "ff.net.0.proj"]
TILE = 512
DEFAULT_OUT = os.path.expanduser("~/Library/Application Support/Denoise/Models/HYPIR-SD2.mlpackage")


class OneStep(nn.Module):
    """image [1,3,512,512] in 0...1 (sRGB) -> restored image [1,3,512,512] in 0...1."""

    def __init__(self, vae, unet, text_embed, alpha_bar):
        super().__init__()
        self.vae, self.unet = vae, unet
        self.register_buffer("text", text_embed)
        self.register_buffer("t", torch.tensor([MODEL_T], dtype=torch.int64))
        self.sf = float(vae.config.scaling_factor)
        self.sa, self.s1a = float(np.sqrt(alpha_bar)), float(np.sqrt(1 - alpha_bar))

    def forward(self, image):
        z = self.vae.encode(image * 2 - 1).latent_dist.mean      # deterministic (HYPIR samples; the difference is tiny)
        z_in = z * self.sf
        eps = self.unet(z_in, self.t, encoder_hidden_states=self.text, return_dict=False)[0]
        x0 = (z_in - self.s1a * eps) / self.sa                    # DDPM pred_original_sample, epsilon prediction
        img = self.vae.decode(x0 / self.sf, return_dict=False)[0]
        return ((img + 1) / 2).clamp(0, 1)


def build(base, lora):
    from diffusers import AutoencoderKL, DDPMScheduler, UNet2DConditionModel
    from transformers import CLIPTextModel, CLIPTokenizer
    from peft import LoraConfig
    from peft.tuners.tuners_utils import BaseTunerLayer

    sched = DDPMScheduler.from_pretrained(base, subfolder="scheduler")
    assert sched.config.prediction_type == "epsilon"
    alpha_bar = float(sched.alphas_cumprod[MODEL_T])

    tok = CLIPTokenizer.from_pretrained(base, subfolder="tokenizer")
    te = CLIPTextModel.from_pretrained(base, subfolder="text_encoder", variant=_variant(base, "text_encoder")).float().eval()
    with torch.no_grad():
        ids = tok([PROMPT], max_length=tok.model_max_length, padding="max_length", truncation=True, return_tensors="pt").input_ids
        text = te(ids)[0].float()
    del te

    vae = AutoencoderKL.from_pretrained(base, subfolder="vae", variant=_variant(base, "vae")).float().eval()
    unet = UNet2DConditionModel.from_pretrained(base, subfolder="unet", variant=_variant(base, "unet")).float().eval()
    unet.add_adapter(LoraConfig(r=LORA_RANK, lora_alpha=LORA_RANK, init_lora_weights="gaussian", target_modules=LORA_MODULES))
    sd = torch.load(lora, map_location="cpu", weights_only=True)
    missing, unexpected = unet.load_state_dict({k: v.float() for k, v in sd.items()}, strict=False)
    assert not unexpected, f"unexpected keys: {unexpected[:5]}"
    assert not [k for k in missing if "lora" in k], "LoRA weights missing"
    n = 0
    for m in unet.modules():
        if isinstance(m, BaseTunerLayer):
            m.merge(); n += 1
    # The timestep is fixed: bake its embedding in as a constant (coremltools cannot convert the
    # timestep handling of the diffusers UNet).
    with torch.no_grad():
        t = torch.tensor([MODEL_T], dtype=torch.int64)
        t_proj = unet.time_proj(t).float()
        emb = unet.time_embedding(t_proj).float()
    unet.time_proj = Const(t_proj)
    unet.time_embedding = Const(emb)
    print(f"merged LoRA into {n} layers; alpha_bar(t={MODEL_T}) = {alpha_bar:.5f}")
    return OneStep(vae, unet, text, alpha_bar).eval()


class Const(nn.Module):
    def __init__(self, v):
        super().__init__()
        self.register_buffer("v", v)

    def forward(self, *args, **kwargs):
        return self.v


def _patch_coremltools():
    """coremltools 9 casts constant length-1 shape tensors with int(array), which NumPy 2 refuses."""
    from coremltools.converters.mil.frontend.torch import ops
    from coremltools.converters.mil import Builder as mb
    orig = ops._cast

    def _cast(context, node, dtype, dtype_name):
        x = ops._get_inputs(context, node, expected=1)[0]
        if x.can_be_folded_to_const() and isinstance(x.val, np.ndarray) and x.val.size == 1:
            context.add(mb.const(val=dtype(x.val.reshape(()).item()), name=node.name), node.name)
            return
        orig(context, node, dtype, dtype_name)
    ops._cast = _cast


def _variant(base, sub):
    d = os.path.join(base, sub)
    if os.path.isdir(d) and not any(f.startswith("diffusion_pytorch_model.safetensors") or f == "model.safetensors" for f in os.listdir(d)):
        return "fp16"
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", help="local stable-diffusion-2-1-base folder (default: download sd2-community mirror)")
    ap.add_argument("--lora", help="local HYPIR_sd2.pth (default: download lxq007/HYPIR)")
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--check", action="store_true", help="compare the Core ML output with PyTorch on a test tile")
    a = ap.parse_args()

    from huggingface_hub import snapshot_download, hf_hub_download
    base = a.base or snapshot_download("sd2-community/stable-diffusion-2-1-base", allow_patterns=[
        "model_index.json", "scheduler/*", "tokenizer/*", "*/config.json", "unet/diffusion_pytorch_model.fp16.safetensors",
        "vae/diffusion_pytorch_model.fp16.safetensors", "text_encoder/model.fp16.safetensors"])
    lora = a.lora or hf_hub_download("lxq007/HYPIR", "HYPIR_sd2.pth")

    import coremltools as ct
    _patch_coremltools()
    model = build(base, lora)
    x = torch.rand(1, 3, TILE, TILE)
    t0 = time.time()
    with torch.no_grad():
        traced = torch.jit.trace(model, x, check_trace=False)
    print(f"traced in {time.time() - t0:.0f}s")
    t0 = time.time()
    ml = ct.convert(traced, inputs=[ct.TensorType(name="image", shape=(1, 3, TILE, TILE), dtype=np.float32)],
                    outputs=[ct.TensorType(name="restored", dtype=np.float32)],
                    convert_to="mlprogram", compute_precision=ct.precision.FLOAT16,
                    minimum_deployment_target=ct.target.macOS14, compute_units=ct.ComputeUnit.CPU_AND_GPU)
    ml.short_description = "HYPIR-SD2 one-step restoration (512x512 sRGB tile), for Denoise Neural Detail"
    ml.user_defined_metadata.update({"prompt": PROMPT, "model_t": str(MODEL_T), "tile": str(TILE),
                                     "source": "https://github.com/XPixelGroup/HYPIR (HYPIR licence: non-commercial), SD 2.1 base (CreativeML Open RAIL++-M)"})
    print(f"converted in {time.time() - t0:.0f}s")
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    ml.save(a.out)
    print("saved", a.out)

    if a.check:
        img = torch.rand(1, 3, TILE, TILE) * 0.2 + torch.linspace(0, 0.7, TILE)[None, None, None, :]
        with torch.no_grad():
            ref = model(img).numpy()
        t0 = time.time()
        out = ml.predict({"image": img.numpy()})["restored"]
        print(f"Core ML tile: {time.time() - t0:.1f}s; max |CoreML - PyTorch| = {np.abs(out - ref).max():.4f}, "
              f"mean = {np.abs(out - ref).mean():.5f}, NaN: {bool(np.isnan(out).any())}")


if __name__ == "__main__":
    main()
