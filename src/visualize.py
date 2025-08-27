# src/visualize.py
import os, argparse, random, textwrap
from typing import List
import json
import torch
from PIL import Image
import matplotlib.pyplot as plt
from torchvision import transforms as T

from .vocab import Vocab
from .model import CaptioningModel

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]

def pick_device(name: str):
    if name == "mps" and hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    if name == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")

def load_model(ckpt_path: str, vocab: Vocab, device):
    ckpt = torch.load(ckpt_path, map_location=device)
    cfg = ckpt.get("config", {})
    model = CaptioningModel(
        vocab_size=len(vocab.itos),
        embed_dim=cfg.get("embed_dim", 256),
        hidden_dim=cfg.get("hidden_dim", 512),
        num_layers=cfg.get("num_layers", 1),
        dropout=cfg.get("dropout", 0.1),
        pad_idx=vocab.pad_idx,
        enc_pretrained=False,
        enc_freeze=True
    ).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model

def build_tf(image_size: int, crop_size: int):
    return T.Compose([
        T.Resize(image_size),
        T.CenterCrop(crop_size),
        T.ToTensor(),
        T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])

def load_json(path: str):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

def wrap(text: str, width: int = 40):
    return "\n".join(textwrap.wrap(text, width=width))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="Dataset root containing Flickr8k_Dataset/ and Flickr8k_text/")
    ap.add_argument("--captions_json", default="outputs/captions_clean.json")
    ap.add_argument("--vocab_json", default="outputs/vocab.json")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--split", default="test", choices=["train", "val", "test"])
    ap.add_argument("--num_images", type=int, default=8)
    ap.add_argument("--image_size", type=int, default=256)
    ap.add_argument("--crop_size", type=int, default=224)
    ap.add_argument("--max_len", type=int, default=30)
    ap.add_argument("--device", default="cpu", help="cpu | cuda | mps")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="outputs/vis_grid.png")
    ap.add_argument("--cols", type=int, default=4)
    args = ap.parse_args()

    random.seed(args.seed)
    device = pick_device(args.device)
    print(f"Using device: {device}")

    # load vocab + model
    vocab = Vocab.load(args.vocab_json)
    model = load_model(args.ckpt, vocab, device)
    tf = build_tf(args.image_size, args.crop_size)

    # load cleaned captions json to get image names + all refs
    data = load_json(args.captions_json)
    items = data[args.split]
    n = min(args.num_images, len(items))
    idxs = random.sample(range(len(items)), k=n)

    # plotting grid
    rows = (n + args.cols - 1) // args.cols
    fig_w = 4.0 * args.cols
    fig_h = 4.0 * rows
    fig, axes = plt.subplots(rows, args.cols, figsize=(fig_w, fig_h))
    if rows == 1 and args.cols == 1:
        axes = [[axes]]
    elif rows == 1:
        axes = [axes]
    elif args.cols == 1:
        axes = [[ax] for ax in axes]

    for k, idx in enumerate(idxs):
        r, c = divmod(k, args.cols)
        ax = axes[r][c]
        item = items[idx]
        img_name = item["image"]
        refs: List[str] = item["captions"]

        img_path = os.path.join(args.root, "Flickr8k_Dataset", img_name)
        pil = Image.open(img_path).convert("RGB")

        # feed model
        x = tf(pil).to(device)
        with torch.no_grad():
            out_ids = model.generate(x, args.max_len, vocab.sos_idx, vocab.eos_idx).tolist()
        hyp = " ".join(vocab.decode(out_ids))
        gt1 = refs[0] if refs else "(no ref)"

        # show image + text
        ax.imshow(pil)
        ax.axis("off")
        title = f"Pred: {hyp}\nGT:   {gt1}"
        ax.set_title(wrap(title, width=50), fontsize=9)

    # hide any unused subplots
    for k in range(n, rows * args.cols):
        r, c = divmod(k, args.cols)
        axes[r][c].axis("off")

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    plt.tight_layout()
    plt.savefig(args.out, dpi=200, bbox_inches="tight")
    print(f"✅ Saved visualization grid to {args.out}")

if __name__ == "__main__":
    main()
