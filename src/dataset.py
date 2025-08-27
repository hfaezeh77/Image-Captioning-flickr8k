import os, json
from typing import Tuple, List
from PIL import Image
import torch
from torch.utils.data import Dataset
from torchvision import transforms as T
from .text_utils import tokenize
from .vocab import Vocab

class Flickr8kDataset(Dataset):
    def __init__(self, root: str, captions_json: str, split: str, vocab: Vocab, max_len: int = 30,
                 image_size: int = 256, crop_size: int = 224):
        self.root = root
        self.vocab = vocab
        self.max_len = max_len

        data = json.load(open(captions_json, "r", encoding="utf-8"))
        self.items = data[split]
        self.img_dir = os.path.join(root, "Flickr8k_Dataset")

        self.tf = T.Compose([
            T.Resize(image_size),
            T.CenterCrop(crop_size),
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])

    def __len__(self): return len(self.items)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, int]:
        item = self.items[idx]
        img_name = item["image"]
        # pick a random caption during training (dataset used for both train/val/test; collate can control sampling)
        cap = item["captions"][0]
        # You can randomize caption selection in training loop.

        img_path = os.path.join(self.img_dir, img_name)
        img = Image.open(img_path).convert("RGB")
        img = self.tf(img)

        toks = tokenize(cap)
        ids = self.vocab.encode(toks, self.max_len)
        ids = torch.tensor(ids, dtype=torch.long)

        # length (without pads) — up to eos inclusive
        length = (ids != self.vocab.pad_idx).sum().item()
        return img, ids, length

def pad_collate(batch, pad_idx: int):
    # images already fixed-size; captions are fixed to max_len by Vocab.encode
    imgs, caps, lengths = zip(*batch)
    imgs = torch.stack(imgs, dim=0)
    caps = torch.stack(caps, dim=0)
    lengths = torch.tensor(lengths, dtype=torch.long)
    return imgs, caps, lengths
