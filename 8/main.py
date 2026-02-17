import os
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"
import re
import time
import math
import random
from dataclasses import dataclass
from typing import List, Tuple, Dict

import numpy as np
import pandas as pd

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio
from torch.utils.data import Dataset, DataLoader

from jiwer import wer

def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


ALLOWED_CHARS = list("abcdefghijklmnopqrstuvwxyz'?! ")

def normalize_text(s: str) -> str:
    s = s.lower()
    s = re.sub(r"[^a-z'\?\!\s]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


@dataclass
class CharVocab:
    char2idx: Dict[str, int]
    idx2char: List[str]
    blank_idx: int = 0

    @classmethod
    def build(cls, chars: List[str]) -> "CharVocab":
        idx2char = ["<blank>"] + chars
        char2idx = {c: i for i, c in enumerate(idx2char)}
        return cls(char2idx=char2idx, idx2char=idx2char, blank_idx=0)

    def encode(self, text: str) -> List[int]:
        ids = []
        for ch in text:
            if ch in self.char2idx:
                ids.append(self.char2idx[ch])
        return ids

    def decode_ids(self, ids: List[int]) -> str:
        out = []
        for i in ids:
            if i == self.blank_idx:
                continue
            if 0 <= i < len(self.idx2char):
                out.append(self.idx2char[i])
        return "".join(out)


def ctc_greedy_decode(logits: torch.Tensor, blank: int = 0) -> List[List[int]]:
    pred = torch.argmax(logits, dim=-1)
    results = []
    for b in range(pred.size(0)):
        seq = pred[b].tolist()
        out = []
        prev = None
        for p in seq:
            if p != prev and p != blank:
                out.append(p)
            prev = p
        results.append(out)
    return results


class AudioFeaturizer(nn.Module):
    def __init__(
        self,
        sample_rate: int = 22050,
        n_mels: int = 80,
        n_fft: int = 1024,
        hop_length: int = 256,
        win_length: int = 1024,
    ):
        super().__init__()
        self.sample_rate = sample_rate
        self.melspec = torchaudio.transforms.MelSpectrogram(
            sample_rate=sample_rate,
            n_fft=n_fft,
            hop_length=hop_length,
            win_length=win_length,
            n_mels=n_mels,
            center=True,
            power=2.0,
        )
        self.amp_to_db = torchaudio.transforms.AmplitudeToDB(stype="power")

    @torch.no_grad()
    def forward(self, wav: torch.Tensor, sr: int) -> torch.Tensor:
        if wav.dim() == 1:
            wav = wav.unsqueeze(0)
        if sr != self.sample_rate:
            wav = torchaudio.functional.resample(wav, sr, self.sample_rate)

        mel = self.melspec(wav)
        mel_db = self.amp_to_db(mel)

        feat = mel_db.squeeze(0).transpose(0, 1).contiguous()
        mean = feat.mean(dim=0, keepdim=True)
        std = feat.std(dim=0, keepdim=True).clamp_min(1e-5)
        feat = (feat - mean) / std
        return feat.float()


class LJSpeechDataset(Dataset):
    def __init__(self, root: str, df: pd.DataFrame, vocab: CharVocab, featurizer: AudioFeaturizer):
        self.root = root
        self.wavs_dir = os.path.join(root, "wavs")
        self.df = df.reset_index(drop=True)
        self.vocab = vocab
        self.featurizer = featurizer

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx: int):
        file_id = self.df.loc[idx, "file_name"]
        text = self.df.loc[idx, "text"]

        wav_path = os.path.join(self.wavs_dir, f"{file_id}.wav")
        wav, sr = torchaudio.load(wav_path)
        feat = self.featurizer(wav, sr)

        text = normalize_text(text)
        target_ids = self.vocab.encode(text)

        target = torch.tensor(target_ids, dtype=torch.long)
        return feat, target, text, file_id


def collate_fn(batch):
    feats, targets, texts, file_ids = zip(*batch)

    feat_lengths = torch.tensor([f.size(0) for f in feats], dtype=torch.long)
    target_lengths = torch.tensor([t.numel() for t in targets], dtype=torch.long)

    feat_dim = feats[0].size(1)
    T_max = int(max(feat_lengths).item())
    padded = torch.zeros(len(feats), T_max, feat_dim, dtype=torch.float32)
    for i, f in enumerate(feats):
        padded[i, : f.size(0)] = f

    targets_concat = torch.cat(targets, dim=0)

    return padded, feat_lengths, targets_concat, target_lengths, list(texts), list(file_ids)


def conv_out_len(L: torch.Tensor, kernel: int, stride: int, pad: int, dilation: int = 1) -> torch.Tensor:
    return torch.floor((L + 2 * pad - dilation * (kernel - 1) - 1) / stride + 1).to(torch.long)


class DeepSpeech2Like(nn.Module):
    def __init__(
        self,
        n_mels: int,
        vocab_size: int,
        rnn_hidden: int = 256,
        rnn_layers: int = 3,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 32, kernel_size=(11, 41), stride=(2, 2), padding=(5, 20), bias=False)
        self.bn1 = nn.BatchNorm2d(32)
        self.conv2 = nn.Conv2d(32, 32, kernel_size=(11, 21), stride=(1, 2), padding=(5, 10), bias=False)
        self.bn2 = nn.BatchNorm2d(32)

        f1 = math.floor((n_mels + 2 * 20 - (41 - 1) - 1) / 2 + 1)
        f2 = math.floor((f1 + 2 * 10 - (21 - 1) - 1) / 2 + 1)
        self.freq_after = f2
        rnn_in = 32 * self.freq_after

        self.rnn = nn.LSTM(
            input_size=rnn_in,
            hidden_size=rnn_hidden,
            num_layers=rnn_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if rnn_layers > 1 else 0.0,
        )
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(rnn_hidden * 2, vocab_size)

    def forward(self, x: torch.Tensor, feat_lengths: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        B, T, Freq = x.shape
        x = x.unsqueeze(1)

        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))


        x = x.transpose(1, 2).contiguous()
        x = x.view(B, x.size(1), -1)


        out_lengths = feat_lengths.clone()
        out_lengths = conv_out_len(out_lengths, kernel=11, stride=2, pad=5)
        out_lengths = conv_out_len(out_lengths, kernel=11, stride=1, pad=5)

        x, _ = self.rnn(x)
        x = self.dropout(x)
        logits = self.fc(x)
        return logits, out_lengths



def batch_ctc_loss(criterion, logits, out_lengths, targets_concat, target_lengths):
    log_probs = F.log_softmax(logits, dim=-1).transpose(0, 1).contiguous()
    return criterion(log_probs, targets_concat, out_lengths, target_lengths)


@torch.no_grad()
def evaluate_wer(
    model: nn.Module,
    loader: DataLoader,
    vocab: CharVocab,
    device: torch.device,
    max_batches: int = 20,
) -> float:
    model.eval()
    preds_text, refs_text = [], []

    for i, (x, x_len, tgt_concat, tgt_len, texts, _) in enumerate(loader):
        if i >= max_batches:
            break
        x = x.to(device)
        x_len = x_len.to(device)

        logits, out_len = model(x, x_len)
        decoded_ids = ctc_greedy_decode(logits, blank=vocab.blank_idx)
        for j, ids in enumerate(decoded_ids):
            preds_text.append(vocab.decode_ids(ids))
            refs_text.append(normalize_text(texts[j]))

    return float(wer(refs_text, preds_text))


def train(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    vocab: CharVocab,
    device: torch.device,
    out_dir: str,
    epochs: int = 5,
    lr: float = 1e-3,
    grad_clip: float = 5.0,
):
    os.makedirs(out_dir, exist_ok=True)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CTCLoss(blank=vocab.blank_idx, zero_infinity=True)

    best_val_wer = 1e9
    best_path = os.path.join(out_dir, "ds2_best.pt")

    for ep in range(1, epochs + 1):
        t0 = time.time()
        model.train()
        total_loss = 0.0
        total_samples = 0

        for x, x_len, tgt_concat, tgt_len, _, _ in train_loader:
            x = x.to(device)
            x_len = x_len.to(device)
            tgt_concat = tgt_concat.to(device)
            tgt_len = tgt_len.to(device)

            optimizer.zero_grad(set_to_none=True)
            logits, out_len = model(x, x_len)

            loss = batch_ctc_loss(criterion, logits, out_len, tgt_concat, tgt_len)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()

            bs = x.size(0)
            total_loss += float(loss.item()) * bs
            total_samples += bs

        avg_loss = total_loss / max(total_samples, 1)

        val_wer = evaluate_wer(model, val_loader, vocab, device, max_batches=10)

        dt = time.time() - t0
        print(f"epoch {ep:02d}/{epochs} | train loss={avg_loss:.4f} | val WER={val_wer:.4f} | time={dt:.1f}s")

        if val_wer < best_val_wer:
            best_val_wer = val_wer
            torch.save(model.state_dict(), best_path)

    print(f"\nBest val WER={best_val_wer:.4f}. Saved: {best_path}")
    return best_path


@torch.no_grad()
def transcribe_wav(model: nn.Module, wav_path: str, featurizer: AudioFeaturizer, vocab: CharVocab, device: torch.device):
    model.eval()
    wav, sr = torchaudio.load(wav_path)
    feat = featurizer(wav, sr)
    x = feat.unsqueeze(0).to(device)
    x_len = torch.tensor([feat.size(0)], dtype=torch.long, device=device)

    logits, out_len = model(x, x_len)
    ids = ctc_greedy_decode(logits, blank=vocab.blank_idx)[0]
    return vocab.decode_ids(ids)


def main():
    set_seed(42)

    ROOT = "LJSpeech-1.1"
    META = os.path.join(ROOT, "metadata.csv")
    WAVS = os.path.join(ROOT, "wavs")
    assert os.path.exists(META), f"metadata.csv not found: {META}"
    assert os.path.isdir(WAVS), f"wavs folder not found: {WAVS}"

    OUT_DIR = "lr8_outputs"
    os.makedirs(OUT_DIR, exist_ok=True)

    device = get_device()
    print("Device:", device)

    df = pd.read_csv(META, sep="|", header=None, quoting=3)
    df.columns = ["file_name", "transcription", "normalized_transcription"]
    df = df[["file_name", "normalized_transcription"]].rename(columns={"normalized_transcription": "text"})
    df = df.sample(frac=1.0, random_state=42).reset_index(drop=True)


    df = df.iloc[:3000].reset_index(drop=True)

    n = len(df)
    n_train = int(0.90 * n)
    n_val = int(0.05 * n)
    df_train = df.iloc[:n_train].reset_index(drop=True)
    df_val = df.iloc[n_train:n_train + n_val].reset_index(drop=True)
    df_test = df.iloc[n_train + n_val:].reset_index(drop=True)

    print(f"Train: {len(df_train)} | Val: {len(df_val)} | Test: {len(df_test)}")

    vocab = CharVocab.build(ALLOWED_CHARS)
    print("Vocab size (incl blank):", len(vocab.idx2char))

    featurizer = AudioFeaturizer(sample_rate=22050, n_mels=80, n_fft=1024, hop_length=256, win_length=1024)

    train_ds = LJSpeechDataset(ROOT, df_train, vocab, featurizer)
    val_ds = LJSpeechDataset(ROOT, df_val, vocab, featurizer)
    test_ds = LJSpeechDataset(ROOT, df_test, vocab, featurizer)

    BATCH = 16
    train_loader = DataLoader(train_ds, batch_size=BATCH, shuffle=True, num_workers=0, collate_fn=collate_fn)
    val_loader = DataLoader(val_ds, batch_size=BATCH, shuffle=False, num_workers=0, collate_fn=collate_fn)
    test_loader = DataLoader(test_ds, batch_size=BATCH, shuffle=False, num_workers=0, collate_fn=collate_fn)

    model = DeepSpeech2Like(
        n_mels=80,
        vocab_size=len(vocab.idx2char),
        rnn_hidden=256,
        rnn_layers=3,
        dropout=0.2,
    ).to(device)

    best_path = train(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        vocab=vocab,
        device=device,
        out_dir=OUT_DIR,
        epochs=5,
        lr=1e-3,
    )

    model.load_state_dict(torch.load(best_path, map_location=device))
    test_wer = evaluate_wer(model, test_loader, vocab, device, max_batches=50)
    print("\n===== TEST =====")
    print(f"WER (subset eval): {test_wer:.4f}")

    final_path = os.path.join(OUT_DIR, "ds2_final.pt")
    torch.save(model.state_dict(), final_path)
    print("Saved model:", final_path)

    print("\n===== DEMO (from test split) =====")
    demo_n = min(5, len(df_test))
    for i in range(demo_n):
        fid = df_test.loc[i, "file_name"]
        ref = normalize_text(df_test.loc[i, "text"])
        wav_path = os.path.join(ROOT, "wavs", f"{fid}.wav")
        hyp = transcribe_wav(model, wav_path, featurizer, vocab, device)
        print("-" * 80)
        print("File:", fid)
        print("REF:", ref[:200])
        print("HYP:", hyp[:200])

    print("\nType path to a .wav (or 'exit'):")
    while True:
        p = input("> ").strip()
        if p.lower() in ("exit", "quit", ""):
            break
        if not os.path.exists(p) or not p.lower().endswith(".wav"):
            print("Please provide existing .wav path.")
            continue
        hyp = transcribe_wav(model, p, featurizer, vocab, device)
        print("Prediction:", hyp)


if __name__ == "__main__":
    main()
