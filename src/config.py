from dataclasses import dataclass

@dataclass
class Config:
    root: str = ""                  # path to Flickr8k root
    image_size: int = 256
    crop_size: int = 224
    min_freq: int = 3
    max_len: int = 30
    batch_size: int = 64
    num_workers: int = 4
    epochs: int = 10
    lr: float = 3e-4
    embed_dim: int = 256
    hidden_dim: int = 512
    num_layers: int = 1
    dropout: float = 0.1
    pretrained_cnn: bool = True     # set False to avoid downloading weights
    freeze_cnn: bool = True
    seed: int = 42
    save_dir: str = "checkpoints"
    out_dir: str = "outputs"
    device: str = "cuda"
