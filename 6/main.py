import os
import time
import random
import numpy as np

import cv2
from PIL import Image

import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt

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


def get_device():
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def build_transforms(img_size=224):
    imagenet_mean = (0.485, 0.456, 0.406)
    imagenet_std  = (0.229, 0.224, 0.225)

    train_tf = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(10),
        transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.15),
        transforms.ToTensor(),
        transforms.Normalize(imagenet_mean, imagenet_std),
    ])

    test_tf = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(imagenet_mean, imagenet_std),
    ])
    return train_tf, test_tf


def load_dataset(root_dir, img_size=224):
    train_tf, test_tf = build_transforms(img_size)

    train_dir = os.path.join(root_dir, "train")
    val_dir = os.path.join(root_dir, "val")
    test_dir = os.path.join(root_dir, "test")

    train_ds = datasets.ImageFolder(train_dir, transform=train_tf)
    val_ds = datasets.ImageFolder(val_dir,   transform=test_tf)
    test_ds = datasets.ImageFolder(test_dir,  transform=test_tf)

    class_names = train_ds.classes
    return train_ds, val_ds, test_ds, class_names, test_tf


class SeparableConv2d(nn.Module):
    def __init__(self, in_ch, out_ch, k=3, s=1, p=1, bias=False):
        super().__init__()
        self.depthwise = nn.Conv2d(in_ch, in_ch, kernel_size=k, stride=s, padding=p,
                                   groups=in_ch, bias=bias)
        self.pointwise = nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=bias)

    def forward(self, x):
        x = self.depthwise(x)
        x = self.pointwise(x)
        return x


class SepBNReLU(nn.Module):
    def __init__(self, in_ch, out_ch, k=3, s=1, p=1):
        super().__init__()
        self.sep = SeparableConv2d(in_ch, out_ch, k=k, s=s, p=p, bias=False)
        self.bn = nn.BatchNorm2d(out_ch)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.act(self.bn(self.sep(x)))


class XBlock(nn.Module):
    def __init__(self, in_ch, out_ch, reps=2, downsample=False):
        super().__init__()
        stride = 2 if downsample else 1

        layers = [SepBNReLU(in_ch, out_ch, k=3, s=1, p=1)]
        for _ in range(reps - 1):
            layers.append(SepBNReLU(out_ch, out_ch, k=3, s=1, p=1))

        if downsample:
            layers.append(nn.MaxPool2d(3, stride=2, padding=1))

        self.block = nn.Sequential(*layers)

        if in_ch != out_ch or downsample:
            self.skip = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_ch),
            )
        else:
            self.skip = nn.Identity()

    def forward(self, x):
        out = self.block(x)
        skip = self.skip(x)
        return out + skip


class XceptionLike(nn.Module):
    def __init__(self, num_classes=2):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 32, 3, stride=2, padding=0, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),

            nn.Conv2d(32, 64, 3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
        )

        self.b1 = XBlock(64, 128, reps=2, downsample=True)
        self.b2 = XBlock(128, 256, reps=2, downsample=True)
        self.b3 = XBlock(256, 728, reps=2, downsample=True)

        self.middle = nn.Sequential(
            *[XBlock(728, 728, reps=3, downsample=False) for _ in range(4)]
        )

        self.b4 = XBlock(728, 1024, reps=2, downsample=True)
        self.exit = nn.Sequential(
            SepBNReLU(1024, 1536),
            SepBNReLU(1536, 2048),
        )

        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.drop = nn.Dropout(0.3)
        self.fc = nn.Linear(2048, num_classes)

    def forward(self, x):
        x = self.stem(x)
        x = self.b1(x)
        x = self.b2(x)
        x = self.b3(x)
        x = self.middle(x)
        x = self.b4(x)
        x = self.exit(x)
        x = self.pool(x)
        x = torch.flatten(x, 1)
        x = self.drop(x)
        return self.fc(x)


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


def eval_metrics(y_true, y_pred):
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
    plt.xticks(range(len(labels)), labels, rotation=30, ha="right")
    plt.yticks(range(len(labels)), labels)
    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.show(block=True)
    plt.close()


def video_detect_intervals(
    model,
    video_path,
    transform,
    device,
    class_names,
    target_class="apple",
    sample_fps=5,
    threshold=0.80,
    smooth_win=5,
    min_duration_sec=0.4
):
    assert target_class in class_names, f"target_class '{target_class}' not found in {class_names}"
    target_idx = class_names.index(target_class)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0:
        fps = 30.0

    step = max(int(round(fps / sample_fps)), 1)

    probs = []
    times = []

    frame_id = 0
    model.eval()

    with torch.no_grad():
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            if frame_id % step == 0:
                t_sec = frame_id / fps
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                img = Image.fromarray(frame_rgb)

                x = transform(img).unsqueeze(0).to(device)
                logits = model(x)
                p = torch.softmax(logits, dim=1)[0, target_idx].item()

                probs.append(p)
                times.append(t_sec)

            frame_id += 1

    cap.release()

    if len(probs) == 0:
        return [], (fps, step)

    probs_np = np.array(probs, dtype=np.float32)
    if 1 < smooth_win <= len(probs_np):
        kernel = np.ones(smooth_win, dtype=np.float32) / smooth_win
        probs_s = np.convolve(probs_np, kernel, mode="same")
    else:
        probs_s = probs_np

    mask = probs_s >= threshold

    intervals = []
    start = None
    for i, on in enumerate(mask):
        if on and start is None:
            start = times[i]
        if (not on) and start is not None:
            end = times[i]
            if (end - start) >= min_duration_sec:
                intervals.append((start, end))
            start = None
    if start is not None:
        end = times[-1]
        if (end - start) >= min_duration_sec:
            intervals.append((start, end))

    return intervals, (fps, step)


def main():
    set_seed(42)

    DATASET_ROOT = "./apple_logos"
    SAVE_DIR = "lr6_outputs"
    os.makedirs(SAVE_DIR, exist_ok=True)

    device = get_device()
    print("Device:", device)

    train_ds, val_ds, test_ds, class_names, test_tf = load_dataset(DATASET_ROOT, img_size=224)
    print("Classes:", class_names)
    if len(class_names) != 2:
        raise ValueError("Очікується 2 класи. apple / not_apple")

    train_loader = DataLoader(train_ds, batch_size=16, shuffle=True, num_workers=0)
    val_loader   = DataLoader(val_ds,   batch_size=16, shuffle=False, num_workers=0)
    test_loader  = DataLoader(test_ds,  batch_size=16, shuffle=False, num_workers=0)

    model = XceptionLike(num_classes=2).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    criterion = nn.CrossEntropyLoss()

    epochs = 10
    best_val = -1.0
    best_path = os.path.join(SAVE_DIR, "xception_best.pt")

    for ep in range(1, epochs + 1):
        t0 = time.time()
        tr_loss, tr_acc, _, _ = run_epoch(model, train_loader, optimizer, criterion, device, train=True)
        va_loss, va_acc, _, _ = run_epoch(model, val_loader, optimizer, criterion, device, train=False)

        print(f"epoch {ep:02d}/{epochs} | "
              f"train loss={tr_loss:.4f} acc={tr_acc:.4f} | "
              f"val loss={va_loss:.4f} acc={va_acc:.4f} | "
              f"time={time.time()-t0:.1f}s")

        if va_acc > best_val:
            best_val = va_acc
            torch.save(model.state_dict(), best_path)

    print(f"\nBest val acc={best_val:.4f}. Saved: {best_path}")

    model.load_state_dict(torch.load(best_path, map_location=device))
    test_loss, test_acc, y_true, y_pred = run_epoch(model, test_loader, optimizer, criterion, device, train=False)
    acc, prec, rec, f1 = eval_metrics(y_true, y_pred)

    print("\n===== TEST METRICS =====")
    print(f"Loss:      {test_loss:.4f}")
    print(f"Accuracy:  {acc:.4f}")
    print(f"Precision: {prec:.4f}")
    print(f"Recall:    {rec:.4f}")
    print(f"F1-score:  {f1:.4f}")

    cm = confusion_matrix(y_true, y_pred)
    cm_path = os.path.join(SAVE_DIR, "confusion_matrix.png")
    plot_confusion(cm, class_names, cm_path)
    print("Saved:", cm_path)

    final_path = os.path.join(SAVE_DIR, "xception_final.pt")
    torch.save(model.state_dict(), final_path)
    print("Saved model:", final_path)

    video_path = "video.mp4"
    if os.path.exists(video_path):
        intervals, meta = video_detect_intervals(
            model=model,
            video_path=video_path,
            transform=test_tf,
            device=device,
            class_names=class_names,
            target_class="apple",
            sample_fps=5,
            threshold=0.80,
            smooth_win=5,
            min_duration_sec=0.4
        )
        print("\n===== VIDEO DETECTION INTERVALS =====")
        if len(intervals) == 0:
            print("Object NOT detected on video with given threshold.")
        else:
            for (a, b) in intervals:
                print(f"{a:.2f}s  -  {b:.2f}s")
    else:
        print("\nVideo not found (video.mp4). Add a video to run пункт 7.")


if __name__ == "__main__":
    main()
