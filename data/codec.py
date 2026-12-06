"""Independent T=1 PushT frames with the frozen Wan2.1 VAE.

Uses the standalone rCM Wan2.1 tokenizer documented in NOTICE.
"""

import os
from pathlib import Path

import numpy as np
import torch

from . import ARTIFACTS


IMAGE_SHAPE = (224, 224, 3)
LATENT_SHAPE = (16, 28, 28)
WEIGHT = ARTIFACTS / "wan/Wan2.1_VAE.pth"


def weight_path(weight=None):
    return Path(weight or os.environ.get("WAN_VAE_WEIGHTS") or WEIGHT).expanduser().resolve()


class FrameCodec:
    """RGB batches go in as NumPy uint8, latent batches come out on device."""

    def __init__(self, device="cuda", micro_batch=4, weight=None):
        if micro_batch < 1:
            raise ValueError("micro_batch must be positive")

        from .wan_vae import WanVAE

        weights = weight_path(weight)
        if not weights.is_file():
            raise FileNotFoundError(f"Missing {weights}. See docs/data.md for the Wan2.1 VAE weights.")

        self.device = torch.device(device)
        self.micro_batch = micro_batch
        self.vae = WanVAE(device=str(self.device), dtype=torch.bfloat16,
                          is_amp=False, vae_pth=str(weights))

    @torch.inference_mode()
    def encode_rgb(self, images):
        """Encode [B,224,224,3] to float16 [B,16,28,28]."""
        if not isinstance(images, np.ndarray) or images.dtype != np.uint8:
            raise TypeError("images must be a NumPy uint8 array")
        if images.ndim != 4 or images.shape[1:] != IMAGE_SHAPE or not len(images):
            raise ValueError(f"expected a nonempty RGB batch, got {images.shape}")

        result = torch.empty((len(images), *LATENT_SHAPE), dtype=torch.float16,
                             device=self.device)
        for start in range(0, len(images), self.micro_batch):
            stop = min(start + self.micro_batch, len(images))
            batch = images[start:stop]
            if not batch.flags.writeable or not batch.flags.c_contiguous:
                batch = batch.copy(order="C")
            rgb = torch.from_numpy(batch).to(self.device)
            rgb = rgb.permute(0, 3, 1, 2).unsqueeze(2)
            rgb = rgb.to(torch.bfloat16).div_(127.5).sub_(1)
            # The native entry starts and ends with an empty causal cache.
            z = self.vae.encode(rgb)
            if z.shape != (stop - start, LATENT_SHAPE[0], 1, *LATENT_SHAPE[1:]):
                raise ValueError(f"unexpected WanVAE latent shape {tuple(z.shape)}")
            result[start:stop] = z.squeeze(2)
        return result

    @torch.inference_mode()
    def decode_rgb(self, latents):
        """Decode a NumPy or Torch [B,16,28,28] batch to NumPy uint8 RGB."""
        z = torch.as_tensor(latents)
        if not z.is_floating_point() or z.ndim != 4 or tuple(z.shape[1:]) != LATENT_SHAPE or not len(z):
            raise ValueError(f"expected a nonempty floating-point latent batch, got {z.shape}, {z.dtype}")

        result = np.empty((len(z), *IMAGE_SHAPE), dtype=np.uint8)
        for start in range(0, len(z), self.micro_batch):
            stop = min(start + self.micro_batch, len(z))
            batch = z[start:stop].to(device=self.device, dtype=torch.bfloat16).unsqueeze(2)
            rgb = self.vae.decode(batch)
            if rgb.shape != (stop - start, IMAGE_SHAPE[2], 1, *IMAGE_SHAPE[:2]):
                raise ValueError(f"unexpected WanVAE RGB shape {tuple(rgb.shape)}")
            pixels = rgb.float().clamp_(-1, 1).add_(1).mul_(127.5).round_().to(torch.uint8)
            result[start:stop] = pixels.squeeze(2).permute(0, 2, 3, 1).cpu().numpy()
        return result
