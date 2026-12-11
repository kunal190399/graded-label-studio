"""Fine-tune the final decoder block of a pretrained TrOCR checkpoint."""

import argparse
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from dataset import load_rows
from label import FIELDS, label_region
from vlm import BASE_MODEL, BASE_REVISION, load_model


class FieldExamples(Dataset):
    def __init__(self, dataset, split):
        self.dataset = dataset
        self.rows = [(row["image"], key, row["fields"][key])
                     for row in load_rows(dataset, split) for key in FIELDS]

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        image, key, text = self.rows[index]
        with Image.open(self.dataset / image) as source:
            label, _ = label_region(source.convert("RGB"), "label")
        return label.crop(FIELDS[key][1]), text


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("dataset", type=Path)
    cli.add_argument("--output", type=Path, default=Path("models/trocr-labels"))
    cli.add_argument("--base", default=BASE_MODEL)
    cli.add_argument("--device", default="cpu")
    cli.add_argument("--epochs", type=int, default=2)
    cli.add_argument("--batch", type=int, default=4)
    cli.add_argument("--max-steps", type=int)
    args = cli.parse_args()
    if min(args.epochs, args.batch) < 1 or (args.max_steps is not None and args.max_steps < 1):
        cli.error("Epochs, batch size and an optional step limit must be positive.")
    if args.output.exists() and any(args.output.iterdir()):
        cli.error("Choose a new or empty checkpoint directory.")
    torch.manual_seed(812)
    processor, model = load_model(args.base, args.device, BASE_REVISION if args.base == BASE_MODEL else None)
    model.config.decoder_start_token_id = model.generation_config.decoder_start_token_id
    if model.config.decoder_start_token_id is None:
        model.config.decoder_start_token_id = processor.tokenizer.eos_token_id
    model.config.pad_token_id = processor.tokenizer.pad_token_id
    model.requires_grad_(False)
    decoder_block = model.decoder.model.decoder.layers[-1]
    decoder_block.requires_grad_(True)
    model.decoder.get_output_embeddings().requires_grad_(True)
    # This encoder returns frozen features while the final decoder block learns.
    model.eval()
    decoder_block.train()

    def collate(batch):
        images, texts = zip(*batch)
        pixels = processor(images=list(images), return_tensors="pt").pixel_values
        labels = processor.tokenizer(list(texts), padding=True, truncation=True, max_length=36,
                                     return_tensors="pt").input_ids
        labels[labels == processor.tokenizer.pad_token_id] = -100
        return pixels, labels

    loader = DataLoader(FieldExamples(args.dataset, "train"), batch_size=args.batch,
                        shuffle=True, collate_fn=collate)
    params = [value for value in model.parameters() if value.requires_grad]
    optimiser = torch.optim.AdamW(params, lr=2e-5)
    steps = 0
    for epoch in range(args.epochs):
        for pixels, labels in loader:
            optimiser.zero_grad(set_to_none=True)
            loss = model(pixel_values=pixels.to(args.device), labels=labels.to(args.device), use_cache=False).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            optimiser.step()
            steps += 1
            if steps == 1 or steps % 20 == 0:
                print(f"epoch {epoch + 1}, step {steps}, loss {loss.item():.4f}", flush=True)
            if args.max_steps is not None and steps >= args.max_steps:
                break
        if args.max_steps is not None and steps >= args.max_steps:
            break
    model.save_pretrained(args.output, safe_serialization=True)
    processor.save_pretrained(args.output)
    print(f"Saved checkpoint after {steps} updates to {args.output}")


if __name__ == "__main__":
    main()
