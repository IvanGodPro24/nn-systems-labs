import os
import time
import random
import numpy as np

import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt

from PIL import Image

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from sklearn.metrics import confusion_matrix, accuracy_score, precision_score, recall_score, f1_score


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_transforms(img_size=299):
    train_tf = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=10),
        transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.15),
        transforms.ToTensor(),
        transforms.Normalize((0.485, 0.456, 0.406),
                             (0.229, 0.224, 0.225)),
    ])

    test_tf = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize((0.485, 0.456, 0.406),
                             (0.229, 0.224, 0.225)),
    ])
    return train_tf, test_tf


def load_folder_dataset(root_dir, img_size=299):
    train_tf, test_tf = build_transforms(img_size)

    train_dir = os.path.join(root_dir, "train")
    val_dir   = os.path.join(root_dir, "val")
    test_dir  = os.path.join(root_dir, "test")

    train_ds = datasets.ImageFolder(train_dir, transform=train_tf)
    val_ds   = datasets.ImageFolder(val_dir,   transform=test_tf)
    test_ds  = datasets.ImageFolder(test_dir,  transform=test_tf)

    class_names = train_ds.classes
    return train_ds, val_ds, test_ds, class_names, test_tf


class ConvBNReLU(nn.Module):
    def __init__(self, in_ch, out_ch, k, s=1, p=0):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, kernel_size=k, stride=s, padding=p, bias=False)
        self.bn = nn.BatchNorm2d(out_ch)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))


class InceptionA(nn.Module):
    def __init__(self, in_ch, pool_proj=32):
        super().__init__()
        self.b1 = ConvBNReLU(in_ch, 64, 1)

        self.b2 = nn.Sequential(
            ConvBNReLU(in_ch, 48, 1),
            ConvBNReLU(48, 64, 5, p=2),
        )

        self.b3 = nn.Sequential(
            ConvBNReLU(in_ch, 64, 1),
            ConvBNReLU(64, 96, 3, p=1),
            ConvBNReLU(96, 96, 3, p=1),
        )

        self.b4 = nn.Sequential(
            nn.AvgPool2d(kernel_size=3, stride=1, padding=1),
            ConvBNReLU(in_ch, pool_proj, 1),
        )

    def forward(self, x):
        y1 = self.b1(x)
        y2 = self.b2(x)
        y3 = self.b3(x)
        y4 = self.b4(x)
        return torch.cat([y1, y2, y3, y4], dim=1)


class ReductionA(nn.Module):
    def __init__(self, in_ch):
        super().__init__()
        self.b1 = ConvBNReLU(in_ch, 384, 3, s=2, p=0)

        self.b2 = nn.Sequential(
            ConvBNReLU(in_ch, 64, 1),
            ConvBNReLU(64, 96, 3, p=1),
            ConvBNReLU(96, 96, 3, s=2, p=0),
        )

        self.b3 = nn.MaxPool2d(kernel_size=3, stride=2, padding=0)

    def forward(self, x):
        y1 = self.b1(x)
        y2 = self.b2(x)
        y3 = self.b3(x)
        return torch.cat([y1, y2, y3], dim=1)


class InceptionB(nn.Module):
    def __init__(self, in_ch):
        super().__init__()
        self.b1 = ConvBNReLU(in_ch, 192, 1)

        self.b2 = nn.Sequential(
            ConvBNReLU(in_ch, 128, 1),
            ConvBNReLU(128, 128, (1, 7), p=(0, 3)),
            ConvBNReLU(128, 192, (7, 1), p=(3, 0)),
        )

        self.b3 = nn.Sequential(
            ConvBNReLU(in_ch, 128, 1),
            ConvBNReLU(128, 128, (7, 1), p=(3, 0)),
            ConvBNReLU(128, 128, (1, 7), p=(0, 3)),
            ConvBNReLU(128, 128, (7, 1), p=(3, 0)),
            ConvBNReLU(128, 192, (1, 7), p=(0, 3)),
        )

        self.b4 = nn.Sequential(
            nn.AvgPool2d(kernel_size=3, stride=1, padding=1),
            ConvBNReLU(in_ch, 192, 1),
        )

    def forward(self, x):
        y1 = self.b1(x)
        y2 = self.b2(x)
        y3 = self.b3(x)
        y4 = self.b4(x)
        return torch.cat([y1, y2, y3, y4], dim=1)


class ReductionB(nn.Module):
    def __init__(self, in_ch):
        super().__init__()
        self.b1 = nn.Sequential(
            ConvBNReLU(in_ch, 192, 1),
            ConvBNReLU(192, 320, 3, s=2, p=0),
        )

        self.b2 = nn.Sequential(
            ConvBNReLU(in_ch, 192, 1),
            ConvBNReLU(192, 192, (1, 7), p=(0, 3)),
            ConvBNReLU(192, 192, (7, 1), p=(3, 0)),
            ConvBNReLU(192, 192, 3, s=2, p=0),
        )

        self.b3 = nn.MaxPool2d(kernel_size=3, stride=2, padding=0)

    def forward(self, x):
        return torch.cat([self.b1(x), self.b2(x), self.b3(x)], dim=1)


class InceptionC(nn.Module):
    def __init__(self, in_ch):
        super().__init__()
        self.b1 = ConvBNReLU(in_ch, 320, 1)

        self.b2_0 = ConvBNReLU(in_ch, 384, 1)
        self.b2_1a = ConvBNReLU(384, 384, (1, 3), p=(0, 1))
        self.b2_1b = ConvBNReLU(384, 384, (3, 1), p=(1, 0))

        self.b3 = nn.Sequential(
            ConvBNReLU(in_ch, 448, 1),
            ConvBNReLU(448, 384, 3, p=1),
        )
        self.b3a = ConvBNReLU(384, 384, (1, 3), p=(0, 1))
        self.b3b = ConvBNReLU(384, 384, (3, 1), p=(1, 0))

        self.b4 = nn.Sequential(
            nn.AvgPool2d(kernel_size=3, stride=1, padding=1),
            ConvBNReLU(in_ch, 192, 1),
        )

    def forward(self, x):
        y1 = self.b1(x)

        y2 = self.b2_0(x)
        y2 = torch.cat([self.b2_1a(y2), self.b2_1b(y2)], dim=1)

        y3 = self.b3(x)
        y3 = torch.cat([self.b3a(y3), self.b3b(y3)], dim=1)

        y4 = self.b4(x)

        return torch.cat([y1, y2, y3, y4], dim=1)


class InceptionV3Like(nn.Module):
    def __init__(self, num_classes=2):
        super().__init__()
        self.stem = nn.Sequential(
            ConvBNReLU(3, 32, 3, s=2, p=0),
            ConvBNReLU(32, 32, 3, p=0),
            ConvBNReLU(32, 64, 3, p=1),
            nn.MaxPool2d(3, stride=2),
            ConvBNReLU(64, 80, 1),
            ConvBNReLU(80, 192, 3, p=0),
            nn.MaxPool2d(3, stride=2),
        )

        self.incept_a1 = InceptionA(192, pool_proj=32)
        self.incept_a2 = InceptionA(256, pool_proj=64)
        self.incept_a3 = InceptionA(288, pool_proj=64)

        self.red_a = ReductionA(288)

        self.incept_b1 = InceptionB(768)
        self.incept_b2 = InceptionB(768)
        self.incept_b3 = InceptionB(768)

        self.red_b = ReductionB(768)

        self.incept_c1 = InceptionC(1280)
        self.incept_c2 = InceptionC(2048)

        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.drop = nn.Dropout(p=0.3)
        self.fc = nn.Linear(2048, num_classes)

    def forward(self, x):
        x = self.stem(x)
        x = self.incept_a1(x)
        x = self.incept_a2(x)
        x = self.incept_a3(x)
        x = self.red_a(x)
        x = self.incept_b1(x)
        x = self.incept_b2(x)
        x = self.incept_b3(x)
        x = self.red_b(x)
        x = self.incept_c1(x)
        x = self.incept_c2(x)
        x = self.pool(x)
        x = torch.flatten(x, 1)
        x = self.drop(x)
        return self.fc(x)

class InceptionV3LikeSmall(nn.Module):
    def __init__(self, num_classes=2):
        super().__init__()
        self.stem = nn.Sequential(
            ConvBNReLU(3, 24, 3, s=2, p=0),
            ConvBNReLU(24, 24, 3, p=0),
            ConvBNReLU(24, 48, 3, p=1),
            nn.MaxPool2d(3, stride=2),
            ConvBNReLU(48, 64, 1),
            ConvBNReLU(64, 128, 3, p=0),
            nn.MaxPool2d(3, stride=2),
        )

        self.incept_a1 = InceptionA(128, pool_proj=16)
        self.incept_a2 = InceptionA(240, pool_proj=32)

        self.red_a = ReductionA(256)

        self.incept_b1 = InceptionB(736)

        self.red_b = ReductionB(768)

        self.incept_c1 = InceptionC(1280)

        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.drop = nn.Dropout(p=0.4)
        self.fc = nn.Linear(2048, num_classes)

    def forward(self, x):
        x = self.stem(x)
        x = self.incept_a1(x)
        x = self.incept_a2(x)
        x = self.red_a(x)
        x = self.incept_b1(x)
        x = self.red_b(x)
        x = self.incept_c1(x)
        x = self.pool(x)
        x = torch.flatten(x, 1)
        x = self.drop(x)
        return self.fc(x)

def count_params(model):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable

def model_size_mb(model):
    total_params = sum(p.numel() for p in model.parameters())
    return total_params * 4 / (1024**2)

@torch.no_grad()
def benchmark_inference(model, device, img_size=299, iters=200, warmup=20):
    model.eval()
    x = torch.randn(1, 3, img_size, img_size, device=device)

    for _ in range(warmup):
        _ = model(x)

    if device == "mps":
        torch.mps.synchronize()
    t0 = time.time()
    for _ in range(iters):
        _ = model(x)
    if device == "mps":
        torch.mps.synchronize()
    t = time.time() - t0
    ms_per_img = (t / iters) * 1000
    fps = 1000 / ms_per_img
    return ms_per_img, fps

def benchmark_one_epoch(model, train_loader, val_loader, device, lr=1e-4):
    model = model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()

    t0 = time.time()
    run_epoch(model, train_loader, optimizer, criterion, device, train=True)
    if device == "mps":
        torch.mps.synchronize()
    train_time = time.time() - t0

    t1 = time.time()
    run_epoch(model, val_loader, optimizer, criterion, device, train=False)
    if device == "mps":
        torch.mps.synchronize()
    val_time = time.time() - t1

    return train_time, val_time


def evaluate_metrics(y_true, y_pred):
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, average="macro", zero_division=0)
    rec = recall_score(y_true, y_pred, average="macro", zero_division=0)
    f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
    return acc, prec, rec, f1


def run_epoch(model, loader, optimizer, criterion, device, train=True):
    model.train(train)
    total_loss = 0.0
    all_true, all_pred = [], []

    for x, y in loader:
        x = x.to(device)
        y = y.to(device)

        if train:
            optimizer.zero_grad()

        logits = model(x)
        loss = criterion(logits, y)

        if train:
            loss.backward()
            optimizer.step()

        total_loss += float(loss.item()) * x.size(0)
        preds = torch.argmax(logits, dim=1)

        all_true.append(y.detach().cpu().numpy())
        all_pred.append(preds.detach().cpu().numpy())

    all_true = np.concatenate(all_true)
    all_pred = np.concatenate(all_pred)
    avg_loss = total_loss / len(loader.dataset)

    acc = accuracy_score(all_true, all_pred)
    return avg_loss, acc, all_true, all_pred


def plot_history(hist, save_dir):
    os.makedirs(save_dir, exist_ok=True)

    plt.figure()
    plt.plot(hist["train_loss"], label="train loss")
    plt.plot(hist["val_loss"], label="val loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Loss vs Epoch")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "loss_curve.png"), dpi=200)
    plt.show(block=True)
    plt.close()

    plt.figure()
    plt.plot(hist["train_acc"], label="train acc")
    plt.plot(hist["val_acc"], label="val acc")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title("Accuracy vs Epoch")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "acc_curve.png"), dpi=200)
    plt.show(block=True)
    plt.close()


def plot_confusion_matrix(cm, labels, save_path):
    plt.figure(figsize=(6, 5))
    plt.imshow(cm)
    plt.title("Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.colorbar()
    plt.xticks(range(len(labels)), labels, rotation=30, ha="right")
    plt.yticks(range(len(labels)), labels)
    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.show(block=True)
    plt.close()


def predict_image(model, image_path, transform, device, class_names):
    img = Image.open(image_path).convert("RGB")
    x = transform(img).unsqueeze(0).to(device)

    model.eval()
    with torch.no_grad():
        logits = model(x)
        probs = torch.softmax(logits, dim=1).cpu().numpy()[0]
        pred = int(np.argmax(probs))
        conf = float(np.max(probs))

    print(f"\nImage: {image_path}")
    print(f"Predicted: {class_names[pred]} (conf={conf:.4f})")

    plt.figure()
    plt.imshow(img)
    plt.title(f"{class_names[pred]} (conf={conf:.3f})")
    plt.axis("off")
    plt.show(block=True)
    plt.close()

    return pred, conf


def main():
    set_seed(42)

    DATASET_ROOT = "./MyPetDataset"
    SAVE_DIR = "lr5_outputs"
    os.makedirs(SAVE_DIR, exist_ok=True)

    if torch.backends.mps.is_available():
        device = "mps"
    elif torch.cuda.is_available():
        device = "cuda"
    else:
        device = "cpu"
    print("Device:", device)

    train_ds, val_ds, test_ds, class_names, test_tf = load_folder_dataset(DATASET_ROOT, img_size=299)
    print("Classes:", class_names)
    if len(class_names) != 2:
        raise ValueError("Очікується бінарна класифікація.")

    train_loader = DataLoader(train_ds, batch_size=16, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds,   batch_size=16, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds,  batch_size=16, shuffle=False, num_workers=0)

    baseline = InceptionV3Like(num_classes=2).to(device)
    small = InceptionV3LikeSmall(num_classes=2).to(device)

    for name, m in [("Baseline(InceptionV3Like)", baseline), ("Optimized(Small)", small)]:
        total, trainable = count_params(m)
        size_mb = model_size_mb(m)
        ms, fps = benchmark_inference(m, device=device, img_size=299, iters=100, warmup=10)
        print(f"\n[{name}]")
        print(f"Params total: {total:,} | trainable: {trainable:,}")
        print(f"Model weights size ~ {size_mb:.2f} MB (float32)")
        print(f"Inference: {ms:.2f} ms/img  (~{fps:.1f} img/s)")

    bt, bv = benchmark_one_epoch(baseline, train_loader, val_loader, device)
    st, sv = benchmark_one_epoch(small, train_loader, val_loader, device)
    print("\nEpoch timing (1 epoch):")
    print(f"Baseline: train={bt:.1f}s, val={bv:.1f}s")
    print(f"Small:    train={st:.1f}s, val={sv:.1f}s")


    model = InceptionV3Like(num_classes=2).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    criterion = nn.CrossEntropyLoss()

    epochs = 8
    hist = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}

    best_val_acc = -1.0
    best_path = os.path.join(SAVE_DIR, "inceptionv3_like_best.pt")

    for ep in range(1, epochs + 1):
        t0 = time.time()
        tr_loss, tr_acc, _, _ = run_epoch(model, train_loader, optimizer, criterion, device, train=True)
        va_loss, va_acc, _, _ = run_epoch(model, val_loader, optimizer, criterion, device, train=False)

        hist["train_loss"].append(tr_loss)
        hist["train_acc"].append(tr_acc)
        hist["val_loss"].append(va_loss)
        hist["val_acc"].append(va_acc)

        print(f"epoch {ep:02d}/{epochs} | "
              f"train loss={tr_loss:.4f} acc={tr_acc:.4f} | "
              f"val loss={va_loss:.4f} acc={va_acc:.4f} | "
              f"time={time.time()-t0:.1f}s")

        if va_acc > best_val_acc:
            best_val_acc = va_acc
            torch.save(model.state_dict(), best_path)

    print(f"\nBest val acc={best_val_acc:.4f}. Saved: {best_path}")

    plot_history(hist, SAVE_DIR)

    model.load_state_dict(torch.load(best_path, map_location=device))
    test_loss, test_acc, y_true, y_pred = run_epoch(model, test_loader, optimizer, criterion, device, train=False)
    acc, prec, rec, f1 = evaluate_metrics(y_true, y_pred)

    print("\n===== TEST METRICS =====")
    print(f"Loss:      {test_loss:.4f}")
    print(f"Accuracy:  {acc:.4f}")
    print(f"Precision: {prec:.4f}")
    print(f"Recall:    {rec:.4f}")
    print(f"F1-score:  {f1:.4f}")

    cm = confusion_matrix(y_true, y_pred)
    cm_path = os.path.join(SAVE_DIR, "confusion_matrix.png")
    plot_confusion_matrix(cm, class_names, cm_path)
    print("Saved:", cm_path)

    with open(os.path.join(SAVE_DIR, "metrics.txt"), "w", encoding="utf-8") as f:
        f.write("TEST METRICS\n")
        f.write(f"Loss: {test_loss:.6f}\n")
        f.write(f"Accuracy: {acc:.6f}\n")
        f.write(f"Precision: {prec:.6f}\n")
        f.write(f"Recall: {rec:.6f}\n")
        f.write(f"F1: {f1:.6f}\n")

    final_model_path = os.path.join(SAVE_DIR, "inceptionv3_like.pt")
    torch.save(model.state_dict(), final_model_path)
    print("Saved model:", final_model_path)

    external_images = [
        "my_external_cat.jpg",
        "my_external_other.jpg",
    ]
    for p in external_images:
        if os.path.exists(p):
            predict_image(model, p, test_tf, device, class_names)
        else:
            print("External image not found:", p)

    print("\nDone. Results in:", SAVE_DIR)


if __name__ == "__main__":
    main()

