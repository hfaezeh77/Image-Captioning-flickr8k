# Flickr8k Captioning — CNN→RNN (Baseline)

This is a **step‑by‑step baseline** for image captioning using a **pretrained CNN encoder (EfficientNet‑B0)** and an **LSTM decoder**.  
It matches your project's *first requirement* (CNN–RNN baseline) and includes:
- Text cleaning + tokenization + vocabulary with special tokens `<pad> <sos> <eos> <unk>`
- Train/val/test split (80/10/10) with zero image leakage
- PyTorch `Dataset`/`DataLoader` with padding collate
- Encoder (frozen EfficientNet‑B0) + linear projection
- Decoder (Embedding + LSTM + Linear) with teacher forcing
- Training loop with packed sequences + CrossEntropy (ignore pad)
- Greedy caption generation and BLEU‑1..4 (NLTK) evaluation
- Checkpointing and sample predictions every epoch

> **Dataset expected layout** (standard Flickr8k):
```
/path/to/Flickr8k/
  ├── Flickr8k_Dataset/             # images (*.jpg)
  └── Flickr8k_text/
       ├── Flickr8k.token.txt       # image_name#idx \t caption
       ├── Flickr_8k.trainImages.txt
       ├── Flickr_8k.devImages.txt
       └── Flickr_8k.testImages.txt
```
If your text files are missing, script can create a split automatically (80/10/10).

## Quickstart

1) Install deps (CUDA optional):
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -c "import nltk; nltk.download('punkt_tab'); nltk.download('wordnet'); nltk.download('omw-1.4')"
```

2) Build vocab + prepared caption JSON (adjust `--root`):
```bash
python -m src.build_vocab --root /path/to/Flickr8k --min_freq 3 --max_len 30
```

3) Train baseline (change batch size if you have small GPU):
```bash
python -m src.train --root /path/to/Flickr8k --epochs 10 --batch_size 64 --lr 3e-4
```

4) Evaluate on test set and sample predictions:
```bash
python -m src.evaluate --root /path/to/Flickr8k --ckpt checkpoints/best.pt --num_samples 5
```

### Notes
- EfficientNet‑B0 weights will download on first run (internet required) unless cached; otherwise set `--no_pretrained`.
- For speed on CPU, you may reduce `--image_size` to e.g. 224 and `--batch_size` to 16.
- BLEU via NLTK with smoothing; for strict comparability you can also add SacreBLEU later.
