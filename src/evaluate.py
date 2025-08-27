# src/evaluate.py
import os, argparse, random, json
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
from functools import partial
from nltk.translate.bleu_score import corpus_bleu, SmoothingFunction

from .vocab import Vocab
from .dataset import Flickr8kDataset, pad_collate
from .model import CaptioningModel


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
        enc_pretrained=False,   # weights restored from checkpoint
        enc_freeze=True
    ).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--captions_json", default="outputs/captions_clean.json")
    ap.add_argument("--vocab_json", default="outputs/vocab.json")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--batch_size", type=int, default=1)  # eval loop assumes 1 for generation
    ap.add_argument("--num_workers", type=int, default=2)
    ap.add_argument("--image_size", type=int, default=256)
    ap.add_argument("--crop_size", type=int, default=224)
    ap.add_argument("--max_len", type=int, default=30)
    ap.add_argument("--device", default="cpu")  # cpu | cuda | mps
    ap.add_argument("--num_samples", type=int, default=5)
    ap.add_argument("--beam", type=int, default=1, help=">1 enables beam search")
    args = ap.parse_args()

    device = pick_device(args.device)
    print(f"Using device: {device}")

    # Vocab + dataset/dataloader
    vocab = Vocab.load(args.vocab_json)
    test_ds = Flickr8kDataset(args.root, args.captions_json, "test", vocab,
                              max_len=args.max_len, image_size=args.image_size, crop_size=args.crop_size)
    collate = partial(pad_collate, pad_idx=vocab.pad_idx)
    test_dl = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False,
                         num_workers=args.num_workers, collate_fn=collate)

    # Load cleaned captions for MULTI-REF BLEU (use tokenized strings)
    with open(args.captions_json, "r", encoding="utf-8") as f:
        test_entries = json.load(f)["test"]
    img_to_refs = {e["image"]: [cap.split() for cap in e["captions"]] for e in test_entries}

    # Model
    model = load_model(args.ckpt, vocab, device)
    use_beam = args.beam > 1 and hasattr(model, "generate_beam")

    # Collect corpus refs/hyps
    smoothie = SmoothingFunction().method3
    corpus_refs = []  # list of list-of-token-lists
    corpus_hyps = []  # list of token-lists

    print("Evaluating corpus BLEU on test set...")
    idx_counter = 0
    with torch.no_grad():
        for img, cap, length in tqdm(test_dl):
            img = img.to(device)  # (1,3,H,W)

            if use_beam:
                out_ids = model.generate_beam(img[0], args.max_len, vocab.sos_idx, vocab.eos_idx, beam_size=args.beam)
            else:
                out_ids = model.generate(img[0], args.max_len, vocab.sos_idx, vocab.eos_idx)

            hyp_tokens = vocab.decode(out_ids.tolist())  # list[str] (stops at <eos>)

            # image name is stable with shuffle=False
            img_name = test_ds.items[idx_counter]["image"]
            idx_counter += 1

            refs_tokens = img_to_refs.get(img_name, [["(no", "ref)"]])

            corpus_hyps.append(hyp_tokens)
            corpus_refs.append(refs_tokens)

    # Multi-ref corpus BLEU (BLEU-1..4)
    def cbleu(weights):
        return corpus_bleu(corpus_refs, corpus_hyps, smoothing_function=smoothie, weights=weights)

    print(f"Corpus BLEU-1: {cbleu((1.0, 0.0, 0.0, 0.0)):.4f}")
    print(f"Corpus BLEU-2: {cbleu((0.5, 0.5, 0.0, 0.0)):.4f}")
    print(f"Corpus BLEU-3: {cbleu((1/3, 1/3, 1/3, 0.0)):.4f}")
    print(f"Corpus BLEU-4: {cbleu((0.25, 0.25, 0.25, 0.25)):.4f}")

    # Show a few samples
    print("\nSample predictions:")
    for i in range(min(args.num_samples, len(test_ds))):
        img, cap_ids, _ = test_ds[i]
        img_d = img.to(device)
        if use_beam:
            out_ids = model.generate_beam(img_d, args.max_len, vocab.sos_idx, vocab.eos_idx, beam_size=args.beam).tolist()
        else:
            out_ids = model.generate(img_d, args.max_len, vocab.sos_idx, vocab.eos_idx).tolist()
        hyp = " ".join(vocab.decode(out_ids))
        # show the first GT caption for readability
        img_name = test_ds.items[i]["image"]
        gt1 = " ".join(img_to_refs.get(img_name, [["(no ref)"]])[0])
        print(f"[{i+1}]")
        print("GT :", gt1)
        print("HYP:", hyp)
        print("---")


if __name__ == "__main__":
    main()
