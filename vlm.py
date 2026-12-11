"""Hugging Face TrOCR image-to-text fallback for uncertain label fields."""

from threading import Lock

BASE_MODEL = "microsoft/trocr-small-printed"
BASE_REVISION = "04e994ab854b0089d4929f48c2b4dbe2ce78a340"


def load_model(checkpoint, device, revision=None):
    import torch
    from transformers import TrOCRProcessor, VisionEncoderDecoderModel

    if device == "cpu":
        torch.set_num_threads(min(torch.get_num_threads(), 4))
    options = {"revision": revision} if revision else {}
    processor = TrOCRProcessor.from_pretrained(checkpoint, use_fast=False, **options)
    model = VisionEncoderDecoderModel.from_pretrained(checkpoint, use_safetensors=True, **options)
    return processor, model.to(device)


class TrOCR:
    def __init__(self, checkpoint, device="cpu"):
        self.device = device
        self.processor, self.model = load_model(checkpoint, device)
        self.model.eval()
        self.lock = Lock()

    def read(self, images):
        import torch

        with self.lock, torch.inference_mode():
            inputs = self.processor(images=images, return_tensors="pt").pixel_values.to(self.device)
            ids = self.model.generate(inputs, max_new_tokens=32, num_beams=1, do_sample=False)
            return self.processor.batch_decode(ids, skip_special_tokens=True)
