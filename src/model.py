import torch
import torch.nn as nn
from torchvision.models import efficientnet_b0, EfficientNet_B0_Weights

class EncoderCNN(nn.Module):
    def __init__(self, embed_dim: int, pretrained: bool = True, freeze: bool = True):
        super().__init__()
        if pretrained:
            weights = EfficientNet_B0_Weights.IMAGENET1K_V1
            self.cnn = efficientnet_b0(weights=weights)
        else:
            self.cnn = efficientnet_b0(weights=None)

        # remove classifier; get feature dim
        feat_dim = self.cnn.classifier[1].in_features
        # replace classifier with identity
        self.cnn.classifier = nn.Sequential(nn.Identity())
        self.proj = nn.Linear(feat_dim, embed_dim)

        if freeze:
            for p in self.cnn.parameters():
                p.requires_grad = False

    def forward(self, images):
        feats = self.cnn(images)          # (B, feat_dim)
        feats = self.proj(feats)          # (B, embed_dim)
        return feats

class DecoderRNN(nn.Module):
    def __init__(self, vocab_size: int, embed_dim: int, hidden_dim: int, num_layers: int = 1, dropout: float = 0.1, pad_idx: int = 0):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_idx)
        self.lstm = nn.LSTM(embed_dim, hidden_dim, num_layers=num_layers, batch_first=True, dropout=dropout if num_layers>1 else 0.0)
        self.fc = nn.Linear(hidden_dim, vocab_size)

    def forward(self, features, captions):
        # features: (B, E) image embedding to prepend as first token
        # captions: (B, T) token ids (already include <sos> ... <eos> ... <pad>)
        B, T = captions.size()
        emb_caps = self.embed(captions)            # (B, T, E)
        # prepend image features as the first step context (repeat along time as first token)
        feats = features.unsqueeze(1)              # (B,1,E)
        inputs = torch.cat([feats, emb_caps[:, :-1, :]], dim=1)  # teacher forcing: shift right
        out, _ = self.lstm(inputs)                 # (B, T, H) note: T matches captions length
        logits = self.fc(out)                      # (B, T, V)
        return logits

class CaptioningModel(nn.Module):
    def __init__(self, vocab_size: int, embed_dim: int, hidden_dim: int, num_layers: int, dropout: float, pad_idx: int, enc_pretrained=True, enc_freeze=True):
        super().__init__()
        self.encoder = EncoderCNN(embed_dim, pretrained=enc_pretrained, freeze=enc_freeze)
        self.decoder = DecoderRNN(vocab_size, embed_dim, hidden_dim, num_layers, dropout, pad_idx)

    def forward(self, images, captions):
        feats = self.encoder(images)
        logits = self.decoder(feats, captions)
        return logits
    
    @torch.no_grad()
    def generate_beam(self, image, max_len: int, sos_idx: int, eos_idx: int, beam_size: int = 3, alpha: float = 0.7):
        """
        Beam search with length-normalization: score / (len^alpha)
        image: (3,H,W) tensor on same device as model
        """
        self.eval()
        feat = self.encoder(image.unsqueeze(0))  # (1,E)

        # beams: list of (tokens, hidden, score)
        beams = [([sos_idx], None, 0.0)]
        finished = []

        for _ in range(max_len - 1):
            new_beams = []
            for tokens, hidden, score in beams:
                last = tokens[-1]
                if last == eos_idx:
                    finished.append((tokens, score))
                    continue
                inp = torch.tensor([[last]], device=image.device)
                emb = self.decoder.embed(inp)  # (1,1,E)

                # first step: inject image feature
                if len(tokens) == 1:
                    step_in = emb  # we already used feat as prefix during training via teacher forcing
                else:
                    step_in = emb

                out, hidden = self.decoder.lstm(step_in, hidden)
                logits = self.decoder.fc(out[:, -1, :])  # (1,V)
                log_probs = torch.log_softmax(logits, dim=-1).squeeze(0)  # (V,)

                topk = torch.topk(log_probs, beam_size)
                for next_id, lp in zip(topk.indices.tolist(), topk.values.tolist()):
                    new_tokens = tokens + [next_id]
                    new_score = score + lp
                    new_beams.append((new_tokens, hidden, new_score))

            # keep best K
            new_beams.sort(key=lambda x: x[2], reverse=True)
            beams = new_beams[:beam_size]

            # early stop if all beams ended
            if len(finished) >= beam_size and all(b[0][-1] == eos_idx for b in beams):
                break

        if not finished:
            finished = [(b[0], b[2]) for b in beams]

        # length-normalized best
        def norm_sc(pair):
            toks, sc = pair
            L = max(1, len(toks))
            return sc / (L ** alpha)
        best = max(finished, key=norm_sc)[0]
        return torch.tensor(best, device=image.device)

    @torch.no_grad()
    def generate(self, image, max_len: int, sos_idx: int, eos_idx: int) -> torch.Tensor:
        self.eval()
        feat = self.encoder(image.unsqueeze(0))    # (1,E)
        # greedy decode
        seq = [sos_idx]
        hidden = None
        for _ in range(max_len-1):
            inp = torch.tensor([seq[-1]], device=image.device).unsqueeze(0)  # (1,1)
            emb = self.decoder.embed(inp)                                    # (1,1,E)
            if len(seq) == 1:
                # first step, prepend image feature
                step_in = torch.cat([feat.unsqueeze(1), emb*0], dim=1)[:,0:1,:]  # (1,1,E)
            else:
                step_in = emb
            out, hidden = self.decoder.lstm(step_in, hidden)
            logit = self.decoder.fc(out[:, -1, :])             # (1,V)
            next_id = int(logit.argmax(dim=-1))
            seq.append(next_id)
            if next_id == eos_idx:
                break
        return torch.tensor(seq, device=image.device)
