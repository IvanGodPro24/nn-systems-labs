import os
import re
import time
import random
import json
from dataclasses import dataclass
from typing import List, Tuple, Dict

import numpy as np
import pandas as pd

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

from sklearn.metrics import confusion_matrix, accuracy_score, precision_score, recall_score, f1_score

import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def simple_clean(text: str) -> str:
    text = text.lower()
    text = re.sub(r"<br\s*/?>", " ", text)
    text = re.sub(r"[^a-z0-9\s']", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def tokenize(text: str) -> List[str]:
    return text.split()


def read_yelp_csv(path: str) -> Tuple[List[str], List[int]]:
    df = pd.read_csv(path, header=None, encoding="utf-8", on_bad_lines="skip")
    if df.shape[1] < 2:
        raise ValueError(f"CSV має замало колонок: {path}. Очікується мінімум 2: label,text")

    labels_raw = df.iloc[:, 0].astype(int).tolist()
    texts_raw = df.iloc[:, 1].astype(str).tolist()

    labels = [0 if y == 1 else 1 for y in labels_raw]
    texts = texts_raw
    return texts, labels


@dataclass
class Vocab:
    stoi: Dict[str, int]
    itos: List[str]
    pad_idx: int
    unk_idx: int

    def encode(self, tokens: List[str]) -> List[int]:
        return [self.stoi.get(t, self.unk_idx) for t in tokens]


def build_vocab(texts: List[str], max_vocab=40000, min_freq=2) -> Vocab:
    from collections import Counter

    counter = Counter()
    for t in texts:
        tokens = tokenize(simple_clean(t))
        counter.update(tokens)

    itos = ["<pad>", "<unk>"]
    pad_idx, unk_idx = 0, 1

    for word, freq in counter.most_common(max_vocab):
        if freq < min_freq:
            break
        if word not in ("<pad>", "<unk>"):
            itos.append(word)

    stoi = {w: i for i, w in enumerate(itos)}
    return Vocab(stoi=stoi, itos=itos, pad_idx=pad_idx, unk_idx=unk_idx)


def pad_or_truncate(ids: List[int], max_len: int, pad_idx: int) -> List[int]:
    if len(ids) >= max_len:
        return ids[:max_len]
    return ids + [pad_idx] * (max_len - len(ids))


class TextDataset(Dataset):
    def __init__(self, texts: List[str], labels: List[int], vocab: Vocab, max_len=200):
        self.texts = texts
        self.labels = labels
        self.vocab = vocab
        self.max_len = max_len

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        text = simple_clean(self.texts[idx])
        tokens = tokenize(text)
        ids = self.vocab.encode(tokens)
        ids = pad_or_truncate(ids, self.max_len, self.vocab.pad_idx)
        x = torch.tensor(ids, dtype=torch.long)
        y = torch.tensor(self.labels[idx], dtype=torch.long)
        return x, y


class LSTMSentiment(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        embed_dim: int = 128,
        hidden_dim: int = 128,
        num_layers: int = 1,
        bidirectional: bool = True,
        dropout: float = 0.3,
        pad_idx: int = 0,
        num_classes: int = 2
    ):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_idx)

        self.lstm = nn.LSTM(
            input_size=embed_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=bidirectional,
            dropout=dropout if num_layers > 1 else 0.0
        )

        out_dim = hidden_dim * (2 if bidirectional else 1)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(out_dim, num_classes)

    def forward(self, x):
        emb = self.embedding(x)
        out, (h, c) = self.lstm(emb)

        last_h = h[-1]
        if self.lstm.bidirectional:
            forward = h[-2]
            backward = h[-1]
            last_h = torch.cat([forward, backward], dim=1)

        z = self.dropout(last_h)
        return self.fc(z)


def run_epoch(model, loader, optimizer, criterion, device, train=True):
    model.train(train)
    total_loss = 0.0
    y_true_all, y_pred_all = [], []

    for x, y in loader:
        x = x.to(device)
        y = y.to(device)

        if train:
            optimizer.zero_grad(set_to_none=True)

        logits = model(x)
        loss = criterion(logits, y)

        if train:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

        total_loss += float(loss.item()) * x.size(0)

        preds = torch.argmax(logits, dim=1)
        y_true_all.append(y.detach().cpu().numpy())
        y_pred_all.append(preds.detach().cpu().numpy())

    y_true_all = np.concatenate(y_true_all)
    y_pred_all = np.concatenate(y_pred_all)

    avg_loss = total_loss / len(loader.dataset)
    acc = accuracy_score(y_true_all, y_pred_all)
    return avg_loss, acc, y_true_all, y_pred_all


def metrics(y_true, y_pred):
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, average="macro", zero_division=0)
    rec = recall_score(y_true, y_pred, average="macro", zero_division=0)
    f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
    return acc, prec, rec, f1


def plot_confusion(cm, labels, save_path):
    plt.figure(figsize=(6, 5))
    plt.imshow(cm)
    plt.title("Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.colorbar()
    plt.xticks(range(len(labels)), labels, rotation=20, ha="right")
    plt.yticks(range(len(labels)), labels)
    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.show(block=True)
    plt.close()


@torch.no_grad()
def predict_text(model, text: str, vocab: Vocab, device, max_len=200) -> Tuple[int, float]:
    model.eval()
    text = simple_clean(text)
    ids = vocab.encode(tokenize(text))
    ids = pad_or_truncate(ids, max_len, vocab.pad_idx)
    x = torch.tensor(ids, dtype=torch.long).unsqueeze(0).to(device)
    logits = model(x)
    probs = torch.softmax(logits, dim=1)[0].detach().cpu().numpy()
    pred = int(np.argmax(probs))
    conf = float(np.max(probs))
    return pred, conf


def main():
    set_seed(42)

    DATA_DIR = "dataset"
    TRAIN_PATH = os.path.join(DATA_DIR, "train.csv")
    TEST_PATH  = os.path.join(DATA_DIR, "test.csv")

    OUT_DIR = "lr7_outputs"
    os.makedirs(OUT_DIR, exist_ok=True)

    device = get_device()
    print("Device:", device)

    train_texts, train_labels = read_yelp_csv(TRAIN_PATH)
    test_texts, test_labels = read_yelp_csv(TEST_PATH)

    n = len(train_texts)
    idx = np.arange(n)
    np.random.shuffle(idx)
    val_size = int(0.1 * n)
    val_idx = idx[:val_size]
    tr_idx  = idx[val_size:]

    tr_texts = [train_texts[i] for i in tr_idx]
    tr_labels= [train_labels[i] for i in tr_idx]
    va_texts = [train_texts[i] for i in val_idx]
    va_labels= [train_labels[i] for i in val_idx]

    print(f"Train: {len(tr_texts)} | Val: {len(va_texts)} | Test: {len(test_texts)}")

    vocab = build_vocab(tr_texts, max_vocab=40000, min_freq=2)
    print("Vocab size:", len(vocab.itos))

    with open(os.path.join(OUT_DIR, "vocab.json"), "w", encoding="utf-8") as f:
        json.dump(vocab.itos, f, ensure_ascii=False)

    MAX_LEN = 200
    BATCH = 128

    train_ds = TextDataset(tr_texts, tr_labels, vocab, max_len=MAX_LEN)
    val_ds = TextDataset(va_texts, va_labels, vocab, max_len=MAX_LEN)
    test_ds = TextDataset(test_texts, test_labels, vocab, max_len=MAX_LEN)

    train_loader = DataLoader(train_ds, batch_size=BATCH, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds,   batch_size=BATCH, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds,  batch_size=BATCH, shuffle=False, num_workers=0)

    model = LSTMSentiment(
        vocab_size=len(vocab.itos),
        embed_dim=128,
        hidden_dim=128,
        num_layers=1,
        bidirectional=True,
        dropout=0.3,
        pad_idx=vocab.pad_idx,
        num_classes=2
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss()

    EPOCHS = 3
    best_val = -1.0
    best_path = os.path.join(OUT_DIR, "lstm_best.pt")

    for ep in range(1, EPOCHS + 1):
        t0 = time.time()
        tr_loss, tr_acc, _, _ = run_epoch(model, train_loader, optimizer, criterion, device, train=True)
        va_loss, va_acc, _, _ = run_epoch(model, val_loader, optimizer, criterion, device, train=False)

        print(f"epoch {ep:02d}/{EPOCHS} | "
              f"train loss={tr_loss:.4f} acc={tr_acc:.4f} | "
              f"val loss={va_loss:.4f} acc={va_acc:.4f} | "
              f"time={time.time()-t0:.1f}s")

        if va_acc > best_val:
            best_val = va_acc
            torch.save(model.state_dict(), best_path)

    print(f"\nBest val acc={best_val:.4f}. Saved: {best_path}")

    model.load_state_dict(torch.load(best_path, map_location=device))
    te_loss, te_acc, y_true, y_pred = run_epoch(model, test_loader, optimizer, criterion, device, train=False)
    acc, prec, rec, f1 = metrics(y_true, y_pred)

    print("\n===== TEST METRICS =====")
    print(f"Loss:      {te_loss:.4f}")
    print(f"Accuracy:  {acc:.4f}")
    print(f"Precision: {prec:.4f}")
    print(f"Recall:    {rec:.4f}")
    print(f"F1-score:  {f1:.4f}")

    cm = confusion_matrix(y_true, y_pred)
    cm_path = os.path.join(OUT_DIR, "confusion_matrix.png")
    plot_confusion(cm, labels=["neg", "pos"], save_path=cm_path)
    print("Saved:", cm_path)

    final_path = os.path.join(OUT_DIR, "lstm_final.pt")
    torch.save(model.state_dict(), final_path)
    print("Saved model:", final_path)

    print("\n===== DEMO PREDICTIONS =====")
    demo_samples = [
        tr_texts[0],
        tr_texts[1],
        "This place was amazing. Great service and delicious food!",
        "Terrible experience. I will never come back again."
    ]
    for s in demo_samples:
        pred, conf = predict_text(model, s, vocab, device, max_len=MAX_LEN)
        label = "pos" if pred == 1 else "neg"
        print(f"[{label} | conf={conf:.3f}] {s[:120]}")

    print("\nType a review (or 'exit'):")
    while True:
        t = input("> ").strip()
        if t.lower() in ("exit", "quit", ""):
            break
        pred, conf = predict_text(model, t, vocab, device, max_len=MAX_LEN)
        label = "pos" if pred == 1 else "neg"
        print(f"Prediction: {label} (conf={conf:.3f})")


if __name__ == "__main__":
    main()
