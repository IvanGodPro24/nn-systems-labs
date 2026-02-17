import os
import random
import re
import time
from collections import Counter
from dataclasses import dataclass
from typing import List, Tuple, Dict

import matplotlib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from nltk.tokenize import word_tokenize
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from torch.utils.data import Dataset, DataLoader
from transformers import BertTokenizerFast
import spacy

matplotlib.use("TkAgg")
import matplotlib.pyplot as plt


def tok_whitespace(text: str):
    return text.split()


def tok_nltk(text: str):
    return word_tokenize(text)

NLP = spacy.load("en_core_web_sm", disable=["tagger", "parser", "ner", "lemmatizer"])


def tok_spacy(text: str):
    return [t.text for t in NLP(text)]

def tok_spacy_pipe(texts: List[str]):
    for doc in NLP.pipe(texts, batch_size=512):
        yield [t.text for t in doc]

BERT_TOK = BertTokenizerFast.from_pretrained("bert-base-uncased")

def tok_bert_wordpiece(text: str):
    return BERT_TOK.tokenize(text)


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


def build_vocab_spacy(texts, max_vocab=40000, min_freq=2):
    counter = Counter()
    cleaned = [simple_clean(t) for t in texts]

    for i, doc in enumerate(NLP.pipe(cleaned, batch_size=512)):
        if i % 10000 == 0:
            print(f"build_vocab progress: {i}/{len(cleaned)}")
        counter.update([t.text for t in doc])

    itos = ["<pad>", "<unk>"]
    pad_idx, unk_idx = 0, 1
    for word, freq in counter.most_common(max_vocab):
        if freq < min_freq:
            break
        if word not in ("<pad>", "<unk>"):
            itos.append(word)

    stoi = {w: i for i, w in enumerate(itos)}
    return Vocab(stoi=stoi, itos=itos, pad_idx=pad_idx, unk_idx=unk_idx)


def build_vocab(texts, tokenizer_fn, max_vocab=40000, min_freq=2):
    counter = Counter()

    for i, t in enumerate(texts):
        if i % 10000 == 0:
            print(f"build_vocab progress: {i}/{len(texts)}")
        tokens = tokenizer_fn(simple_clean(t))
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
    def __init__(self, texts, labels, vocab, tokenizer_fn, max_len=200):
        self.texts = texts
        self.labels = labels
        self.vocab = vocab
        self.tok = tokenizer_fn
        self.max_len = max_len

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        text = simple_clean(self.texts[idx])
        tokens = self.tok(text)
        ids = self.vocab.encode(tokens)
        ids = pad_or_truncate(ids, self.max_len, self.vocab.pad_idx)
        return torch.tensor(ids, dtype=torch.long), torch.tensor(self.labels[idx], dtype=torch.long)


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


def run_experiment(name, tokenizer_fn, tr_texts, tr_labels, va_texts, va_labels, test_texts, test_labels, device,
                   out_dir):
    print(f"\n=== EXPERIMENT: {name} ===")

    if name == "spacy":
        vocab = build_vocab_spacy(tr_texts, max_vocab=40000, min_freq=2)
    else:
        vocab = build_vocab(tr_texts, tokenizer_fn, max_vocab=40000, min_freq=2)

    print("Vocab size:", len(vocab.itos))

    MAX_LEN = 200
    BATCH = 128
    EPOCHS = 3

    train_ds = TextDataset(tr_texts, tr_labels, vocab, tokenizer_fn, max_len=MAX_LEN)
    val_ds = TextDataset(va_texts, va_labels, vocab, tokenizer_fn, max_len=MAX_LEN)
    test_ds = TextDataset(test_texts, test_labels, vocab, tokenizer_fn, max_len=MAX_LEN)

    train_loader = DataLoader(train_ds, batch_size=BATCH, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=BATCH, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=BATCH, shuffle=False, num_workers=0)

    model = LSTMSentiment(vocab_size=len(vocab.itos), embed_dim=128, hidden_dim=128,
                          num_layers=1, bidirectional=True, dropout=0.3, pad_idx=vocab.pad_idx, num_classes=2).to(
        device)

    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss()

    best_val = -1.0
    best_path = os.path.join(out_dir, f"best_{name}.pt")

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
    te_loss, _, y_true, y_pred = run_epoch(model, test_loader, optimizer, criterion, device, train=False)
    acc, prec, rec, f1 = metrics(y_true, y_pred)

    print(f"TEST: loss={te_loss:.4f} acc={acc:.4f} prec={prec:.4f} rec={rec:.4f} f1={f1:.4f}")

    return {
        "tokenizer": name,
        "vocab_size": len(vocab.itos),
        "test_loss": float(te_loss),
        "accuracy": float(acc),
        "precision": float(prec),
        "recall": float(rec),
        "f1": float(f1),
    }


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
    TEST_PATH = os.path.join(DATA_DIR, "test.csv")

    results = []
    OUT_DIR = "lr7_outputs"
    os.makedirs(OUT_DIR, exist_ok=True)

    tokenizers = [
        ("whitespace", tok_whitespace),
        ("nltk", tok_nltk),
        ("bert_wordpiece", tok_bert_wordpiece),
    ]

    device = get_device()
    print("Device:", device)

    train_texts, train_labels = read_yelp_csv(TRAIN_PATH)
    test_texts, test_labels = read_yelp_csv(TEST_PATH)

    n = len(train_texts)
    idx = np.arange(n)
    np.random.shuffle(idx)
    val_size = int(0.1 * n)
    val_idx = idx[:val_size]
    tr_idx = idx[val_size:]

    tr_texts = [train_texts[i] for i in tr_idx]
    tr_labels = [train_labels[i] for i in tr_idx]
    va_texts = [train_texts[i] for i in val_idx]
    va_labels = [train_labels[i] for i in val_idx]

    print(f"Train: {len(tr_texts)} | Val: {len(va_texts)} | Test: {len(test_texts)}")

    for name, tok in tokenizers:
        r = run_experiment(name, tok, tr_texts, tr_labels, va_texts, va_labels, test_texts, test_labels, device,
                           OUT_DIR)
        results.append(r)

    print("\n===== TOKENIZATION COMPARISON =====")
    for r in results:
        print(r)

    df = pd.DataFrame(results)
    df.to_csv(os.path.join(OUT_DIR, "tokenization_results.csv"), index=False)
    print("Saved:", os.path.join(OUT_DIR, "tokenization_results.csv"))


if __name__ == "__main__":
    main()
