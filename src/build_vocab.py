import os, json, random
from collections import defaultdict
from typing import Dict, List, Tuple
from .text_utils import clean_caption, tokenize
from .vocab import Vocab
import argparse

def read_flickr8k_annotations(root: str) -> Dict[str, List[str]]:
    tok_path = os.path.join(root, "Flickr8k_text", "Flickr8k.token.txt")
    if not os.path.exists(tok_path):
        raise FileNotFoundError(f"Missing annotations: {tok_path}")
    mapping = defaultdict(list)
    with open(tok_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line: continue
            img_id, cap = line.split("\t")
            img_name = img_id.split("#")[0]
            mapping[img_name].append(cap)
    return dict(mapping)

def get_split_lists(root: str, images: List[str]) -> Tuple[List[str], List[str], List[str]]:
    txt_dir = os.path.join(root, "Flickr8k_text")
    train_f = os.path.join(txt_dir, "Flickr_8k.trainImages.txt")
    dev_f   = os.path.join(txt_dir, "Flickr_8k.devImages.txt")
    test_f  = os.path.join(txt_dir, "Flickr_8k.testImages.txt")
    if all(os.path.exists(p) for p in [train_f, dev_f, test_f]):
        def read_list(p):
            return [l.strip() for l in open(p, "r").read().splitlines() if l.strip()]
        return read_list(train_f), read_list(dev_f), read_list(test_f)
    # else create 80/10/10
    rng = random.Random(42)
    imgs = images[:]
    rng.shuffle(imgs)
    n = len(imgs)
    n_train = int(0.8*n); n_val = int(0.1*n)
    train = imgs[:n_train]
    val = imgs[n_train:n_train+n_val]
    test = imgs[n_train+n_val:]
    return train, val, test

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="Path to Flickr8k root")
    ap.add_argument("--min_freq", type=int, default=3)
    ap.add_argument("--max_len", type=int, default=30)
    ap.add_argument("--out", default="outputs")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)

    ann = read_flickr8k_annotations(args.root)
    images = sorted(list(ann.keys()))
    train, val, test = get_split_lists(args.root, images)

    # build vocab from train captions only
    corpus = []
    for img in train:
        for cap in ann[img]:
            cap = clean_caption(cap)
            toks = tokenize(cap)
            corpus.append(toks)

    vocab = Vocab(min_freq=args.min_freq)
    vocab.build(corpus)
    vocab_path = os.path.join(args.out, "vocab.json")
    vocab.save(vocab_path)

    # save prepared captions with cleaning + length
    def caps_for(split):
        items = []
        for img in split:
            caps = []
            for c in ann[img]:
                cc = clean_caption(c)
                caps.append(cc)
            items.append({"image": img, "captions": caps})
        return items

    data_json = {
        "train": caps_for(train),
        "val": caps_for(val),
        "test": caps_for(test),
        "meta": {"max_len": args.max_len, "min_freq": args.min_freq}
    }
    json_path = os.path.join(args.out, "captions_clean.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(data_json, f, ensure_ascii=False, indent=2)

    print(f"Saved vocab to {vocab_path} with {len(vocab.itos)} tokens")
    print(f"Saved cleaned captions JSON to {json_path}")
    print(f"Splits: train={len(train)} val={len(val)} test={len(test)}")

if __name__ == "__main__":
    main()
