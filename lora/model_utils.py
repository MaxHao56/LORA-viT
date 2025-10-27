# model_utils.py
import os, torch
from peft import LoraConfig, get_peft_model
from swinir.models.network_swinir import SwinIR

def load_swinir(upscale=4, pretrained_path=None):
    model = SwinIR(
        upscale=upscale,
        in_chans=3,
        img_size=64,
        window_size=8,
        img_range=1.0,
        depths=[6,6,6,6],
        embed_dim=60,
        num_heads=[6,6,6,6],
        mlp_ratio=2,
        upsampler='pixelshuffle'
    )
    if pretrained_path and os.path.exists(pretrained_path):
        ckpt = torch.load(pretrained_path, map_location="cpu")
        key = "params_ema" if "params_ema" in ckpt else "params"
        model.load_state_dict(ckpt[key], strict=False)
        print(f"Loaded pretrained weights from {pretrained_path}")
    return model


def apply_lora(model):
    cfg = LoraConfig(
        r=8,
        lora_alpha=16,
        lora_dropout=0.05,
        target_modules=["qkv", "proj"],
        bias="none",
        task_type="FEATURE_EXTRACTION"
    )

    model = get_peft_model(model, cfg)
    if hasattr(model, "model") and hasattr(model.model, "forward"):
        model.forward = model.model.forward  # fix injected forward
    model.print_trainable_parameters()
    return model
