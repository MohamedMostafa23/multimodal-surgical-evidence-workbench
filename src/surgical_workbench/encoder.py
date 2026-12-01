"""Pinned frozen SigLIP2 towers, shared by indexing and all query modalities."""

import threading

import numpy as np
import torch
from PIL import Image
from transformers import AutoModel, AutoProcessor

from .research_contracts import EncoderConfig


class SiglipEncoder:
    def __init__(self, config: EncoderConfig, device: str = "cpu"):
        if device == "cuda" and not torch.cuda.is_available():
            raise ValueError("CUDA was requested but is unavailable")
        if device not in {"cpu", "cuda"}:
            raise ValueError("Device must be cpu or cuda")
        self.config = config
        self.device = device
        self.lock = threading.Lock()
        self.processor = AutoProcessor.from_pretrained(
            config.model_id, revision=config.revision, trust_remote_code=False, use_fast=False,
        )
        self.model = AutoModel.from_pretrained(
            config.model_id, revision=config.revision, trust_remote_code=False,
            use_safetensors=True,
        ).to(device).eval()
        self.model.requires_grad_(False)

    def images(self, images: list[Image.Image]) -> np.ndarray:
        with self.lock, torch.inference_mode():
            inputs = self.processor(images=images, return_tensors="pt").to(self.device)
            features = self.model.get_image_features(**inputs)
            return torch.nn.functional.normalize(features.float(), dim=-1).cpu().numpy()

    def text(self, text: str) -> np.ndarray:
        prompt = self.config.text_template.format(text=text.strip().lower())
        with self.lock, torch.inference_mode():
            inputs = self.processor(
                text=[prompt], padding="max_length", max_length=self.config.max_text_tokens,
                truncation=True, return_tensors="pt",
            ).to(self.device)
            features = self.model.get_text_features(**inputs)
            return torch.nn.functional.normalize(features.float(), dim=-1).cpu().numpy()[0]
