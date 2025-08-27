import os, random, math, time
import argparse
from typing import Tuple
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.nn.utils.rnn import pack_padded_sequence
from tqdm import tqdm
from functools import partial   
from .vocab import Vocab
from .dataset import Flickr8kDataset, pad_collate
from .model import CaptioningModel
from .vocab import PAD, SOS, EOS, UNK

def set_seed(seed: int = 42):
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def loss_for_logits(logits, targets, pad_idx):
    # logits: (B, T, V), targets: (B, T)
    B, T, V = logits.size()
    logits = logits.reshape(B*T, V)
    targets = targets.reshape(B*T)
    loss = nn.functional.cross_entropy(logits, targets, ignore_index=pad_idx)
    return loss

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--captions_json", default="outputs/captions_clean.json")
    ap.add_argument("--vocab_json", default="outputs/vocab.json")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--num_workers", type=int, default=4)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--embed_dim", type=int, default=256)
    ap.add_argument("--hidden_dim", type=int, default=512)
    ap.add_argument("--num_layers", type=int, default=1)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--image_size", type=int, default=256)
    ap.add_argument("--crop_size", type=int, default=224)
    ap.add_argument("--max_len", type=int, default=30)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--save_dir", default="checkpoints")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--no_pretrained", action="store_true", help="Do not use pretrained CNN weights")
    ap.add_argument("--unfreeze_cnn", action="store_true", help="Train CNN as well")
    args = ap.parse_args()

    set_seed(args.seed)
    # Robust device picker: supports mps (Apple), cuda, cpu
    if args.device == "mps" and hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        device = torch.device("mps")
    elif args.device == "cuda" and torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")
    print(f"Using device: {device}")

    vocab = Vocab.load(args.vocab_json)

    # datasets
    train_ds = Flickr8kDataset(args.root, args.captions_json, "train", vocab, max_len=args.max_len,
                               image_size=args.image_size, crop_size=args.crop_size)
    val_ds   = Flickr8kDataset(args.root, args.captions_json, "val", vocab, max_len=args.max_len,
                               image_size=args.image_size, crop_size=args.crop_size)

    collate = partial(pad_collate, pad_idx=vocab.pad_idx)

    train_dl = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True,
        num_workers=args.num_workers, collate_fn=collate
    )
    val_dl = DataLoader(
        val_ds, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, collate_fn=collate
    )

    model = CaptioningModel(vocab_size=len(vocab.itos),
                            embed_dim=args.embed_dim,
                            hidden_dim=args.hidden_dim,
                            num_layers=args.num_layers,
                            dropout=args.dropout,
                            pad_idx=vocab.pad_idx,
                            enc_pretrained=not args.no_pretrained,
                            enc_freeze=not args.unfreeze_cnn).to(device)

    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr)
    best_val = float("inf")
    os.makedirs(args.save_dir, exist_ok=True)

    for epoch in range(1, args.epochs+1):
        model.train()
        pbar = tqdm(train_dl, desc=f"Epoch {epoch}/{args.epochs} [train]")
        total_loss = 0.0
        for imgs, caps, lengths in pbar:
            imgs, caps = imgs.to(device), caps.to(device)
            optimizer.zero_grad()
            logits = model(imgs, caps)
            loss = nn.functional.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                caps.reshape(-1),
                ignore_index=vocab.pad_idx
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += loss.item()
            pbar.set_postfix(loss=loss.item())

        avg_train = total_loss / len(train_dl)

        # validation
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for imgs, caps, lengths in tqdm(val_dl, desc=f"Epoch {epoch}/{args.epochs} [val]"):
                imgs, caps = imgs.to(device), caps.to(device)
                logits = model(imgs, caps)
                loss = nn.functional.cross_entropy(
                    logits.reshape(-1, logits.size(-1)),
                    caps.reshape(-1),
                    ignore_index=vocab.pad_idx
                )
                val_loss += loss.item()
        avg_val = val_loss / len(val_dl)
        print(f"Epoch {epoch}: train={avg_train:.4f}  val={avg_val:.4f}")

        # checkpoint
        ckpt_path = os.path.join(args.save_dir, f"epoch{epoch:02d}_val{avg_val:.4f}.pt")
        torch.save({
            "model": model.state_dict(),
            "vocab": vocab.itos,
            "config": vars(args)
        }, ckpt_path)

        if avg_val < best_val:
            best_val = avg_val
            best_path = os.path.join(args.save_dir, "best.pt")
            torch.save({
                "model": model.state_dict(),
                "vocab": vocab.itos,
                "config": vars(args)
            }, best_path)
            print(f"✅ Saved new best to {best_path}")

if __name__ == "__main__":
    main()
