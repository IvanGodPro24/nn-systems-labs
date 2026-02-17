import os
import random
import numpy as np
import importlib.util

import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt

from PIL import Image

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms, models

from sklearn.metrics import confusion_matrix, accuracy_score, precision_score, recall_score, f1_score


def load_translate_dict(raw_path: str) -> dict:
    tr_file = os.path.join(raw_path, "translation.py")
    spec = importlib.util.spec_from_file_location("animals10_translation", tr_file)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    if not hasattr(mod, "translation") or not isinstance(mod.translation, dict):
        raise ValueError("translation.py повинен містити словник: translation = {...}")

    return mod.translation


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_transforms(img_size=224):
    imagenet_mean = (0.485, 0.456, 0.406)
    imagenet_std = (0.229, 0.224, 0.225)

    train_tf = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.RandomHorizontalFlip(p=0.5),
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


def load_animals10(dataset_root: str, img_size=224, seed=42, train_ratio=0.7, val_ratio=0.15):
    set_seed(seed)

    raw_path = os.path.join(dataset_root, "raw-img")
    if not os.path.isdir(raw_path):
        raise FileNotFoundError(
            f"Не знайдено папку {raw_path}\n"
        )

    train_tf, test_tf = build_transforms(img_size)

    IMG_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp")

    base = datasets.ImageFolder(
        root=raw_path,
        is_valid_file=lambda p: p.lower().endswith(IMG_EXTS)
    )

    n = len(base)
    n_train = int(train_ratio * n)
    n_val = int(val_ratio * n)
    n_test = n - n_train - n_val

    train_ds, val_ds, test_ds = random_split(
        base, [n_train, n_val, n_test],
        generator=torch.Generator().manual_seed(seed)
    )

    train_ds.dataset.transform = train_tf
    val_ds.dataset.transform = test_tf
    test_ds.dataset.transform = test_tf

    class_names_it = base.classes
    translation = load_translate_dict(raw_path)
    class_names_en = [translation.get(c, c) for c in class_names_it]

    return train_ds, val_ds, test_ds, class_names_it, class_names_en


def build_alexnet(num_classes=10, pretrained=True, lr=1e-4):
    if pretrained:
        weights = models.AlexNet_Weights.IMAGENET1K_V1
        model = models.alexnet(weights=weights)
    else:
        model = models.alexnet(weights=None)

    if pretrained:
        for p in model.features.parameters():
            p.requires_grad = False

    model.classifier[6] = nn.Linear(in_features=4096, out_features=num_classes)

    optimizer = torch.optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=lr)

    criterion = nn.CrossEntropyLoss()

    return model, optimizer, criterion


def run_epoch(model, loader, optimizer, criterion, device, train=True, log_every=50):
    model.train(train)
    total_loss = 0.0
    all_true = []
    all_pred = []

    for step, (x, y) in enumerate(loader, start=1):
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

        if step % log_every == 0:
            mode = "train" if train else "val"
            print(f"  [{mode}] step {step}/{len(loader)} loss={loss.item():.4f}")

    all_true = np.concatenate(all_true)
    all_pred = np.concatenate(all_pred)

    avg_loss = total_loss / len(loader.dataset)
    acc = accuracy_score(all_true, all_pred)
    return avg_loss, acc, all_true, all_pred


def train_model(model, train_loader, val_loader, optimizer, criterion, device, epochs=5, save_dir="lr4_outputs"):
    os.makedirs(save_dir, exist_ok=True)

    hist = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
    best_val_acc = -1.0
    best_path = os.path.join(save_dir, "alexnet_best.pt")

    for ep in range(1, epochs + 1):
        tr_loss, tr_acc, _, _ = run_epoch(model, train_loader, optimizer, criterion, device, train=True, log_every=50)
        va_loss, va_acc, _, _ = run_epoch(model, val_loader, optimizer, criterion, device, train=False, log_every=50)

        hist["train_loss"].append(tr_loss)
        hist["train_acc"].append(tr_acc)
        hist["val_loss"].append(va_loss)
        hist["val_acc"].append(va_acc)

        print(f"epoch {ep:02d}/{epochs} | "
              f"train loss={tr_loss:.4f} acc={tr_acc:.4f} | "
              f"val loss={va_loss:.4f} acc={va_acc:.4f}")

        if va_acc > best_val_acc:
            best_val_acc = va_acc
            torch.save(model.state_dict(), best_path)

    print(f"\nBest val acc = {best_val_acc:.4f}, saved: {best_path}")
    return hist, best_path


def evaluate_metrics(y_true, y_pred):
    acc = accuracy_score(y_true, y_pred)
    prec_macro = precision_score(y_true, y_pred, average="macro", zero_division=0)
    rec_macro = recall_score(y_true, y_pred, average="macro", zero_division=0)
    f1_macro = f1_score(y_true, y_pred, average="macro", zero_division=0)

    prec_weighted = precision_score(y_true, y_pred, average="weighted", zero_division=0)
    rec_weighted = recall_score(y_true, y_pred, average="weighted", zero_division=0)
    f1_weighted = f1_score(y_true, y_pred, average="weighted", zero_division=0)

    return acc, prec_macro, rec_macro, f1_macro, prec_weighted, rec_weighted, f1_weighted


def plot_confusion_matrix(cm, labels, save_path):
    plt.figure(figsize=(8, 7))
    plt.imshow(cm)
    plt.title("Confusion Matrix (Animals10)")
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.colorbar()
    plt.xticks(range(len(labels)), labels, rotation=45, ha="right")
    plt.yticks(range(len(labels)), labels)
    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.show(block=True)
    plt.close()


def plot_history(hist, save_dir):
    os.makedirs(save_dir, exist_ok=True)

    plt.figure()
    plt.plot(hist["train_loss"], label="train loss")
    plt.plot(hist["val_loss"], label="val loss")
    plt.title("Loss vs Epoch")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "loss_curve.png"), dpi=200)
    plt.show(block=True)
    plt.close()

    plt.figure()
    plt.plot(hist["train_acc"], label="train acc")
    plt.plot(hist["val_acc"], label="val acc")
    plt.title("Accuracy vs Epoch")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "accuracy_curve.png"), dpi=200)
    plt.show(block=True)
    plt.close()


def predict_image(model, image_path, transform, device, class_names_it, class_names_en, topk=3, show=True):
    img = Image.open(image_path).convert("RGB")
    x = transform(img).unsqueeze(0).to(device)

    model.eval()
    with torch.no_grad():
        logits = model(x)
        probs = torch.softmax(logits, dim=1).cpu().numpy()[0]

    top_idx = probs.argsort()[::-1][:topk]
    result = [(class_names_it[i], class_names_en[i], float(probs[i])) for i in top_idx]

    print(f"\nImage: {image_path}")
    for it, en, p in result:
        print(f"  {it:12s} -> {en:10s}  prob={p:.4f}")

    if show:
        plt.figure()
        plt.imshow(img)
        plt.title(f"Top-1: {result[0][1]} ({result[0][2]:.3f})")
        plt.axis("off")
        plt.show(block=True)
        plt.close()

    return result


def main():
    DATASET_ROOT = "./Animals10"

    SAVE_DIR = "lr4_outputs"
    os.makedirs(SAVE_DIR, exist_ok=True)

    if torch.backends.mps.is_available():
        device = "mps"
    elif torch.cuda.is_available():
        device = "cuda"
    else:
        device = "cpu"
    print("Device:", device)

    train_ds, val_ds, test_ds, class_it, class_en = load_animals10(
        dataset_root=DATASET_ROOT,
        img_size=224,
        seed=42,
        train_ratio=0.7,
        val_ratio=0.15
    )
    print("Classes (IT):", class_it)
    print("Classes (EN):", class_en)

    train_loader = DataLoader(train_ds, batch_size=16, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=16, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=16, shuffle=False, num_workers=0)

    model, optimizer, criterion = build_alexnet(num_classes=10, pretrained=True, lr=1e-4)
    model = model.to(device)

    hist, best_path = train_model(
        model, train_loader, val_loader, optimizer, criterion, device,
        epochs=6, save_dir=SAVE_DIR
    )

    plot_history(hist, SAVE_DIR)

    model.load_state_dict(torch.load(best_path, map_location=device))

    test_loss, test_acc, y_true, y_pred = run_epoch(model, test_loader, optimizer, criterion, device, train=False)
    print(f"\nTEST: loss={test_loss:.4f}, acc={test_acc:.4f}")

    acc, pm, rm, f1m, pw, rw, f1w = evaluate_metrics(y_true, y_pred)
    print("\n===== TEST METRICS =====")
    print(f"Accuracy: {acc:.4f}")
    print(f"Precision (macro):   {pm:.4f}")
    print(f"Recall (macro):      {rm:.4f}")
    print(f"F1-score (macro):    {f1m:.4f}")
    print(f"Precision (weighted): {pw:.4f}")
    print(f"Recall (weighted):    {rw:.4f}")
    print(f"F1-score (weighted):  {f1w:.4f}")

    cm = confusion_matrix(y_true, y_pred)
    cm_path = os.path.join(SAVE_DIR, "confusion_matrix.png")
    plot_confusion_matrix(cm, labels=class_en, save_path=cm_path)
    print("Saved:", cm_path)

    with open(os.path.join(SAVE_DIR, "metrics.txt"), "w", encoding="utf-8") as f:
        f.write("TEST METRICS\n")
        f.write(f"Accuracy: {acc:.6f}\n")
        f.write(f"Precision_macro: {pm:.6f}\n")
        f.write(f"Recall_macro: {rm:.6f}\n")
        f.write(f"F1_macro: {f1m:.6f}\n")
        f.write(f"Precision_weighted: {pw:.6f}\n")
        f.write(f"Recall_weighted: {rw:.6f}\n")
        f.write(f"F1_weighted: {f1w:.6f}\n")

    torch.save(model.state_dict(), os.path.join(SAVE_DIR, "alexnet_animals10.pt"))
    print("Saved:", os.path.join(SAVE_DIR, "alexnet_animals10.pt"))

    external_images = [
        "my_cat.jpg",
        "my_dog.jpg",
    ]

    _, test_tf = build_transforms(224)
    for p in external_images:
        if os.path.exists(p):
            predict_image(model, p, test_tf, device, class_it, class_en, topk=3, show=True)
        else:
            print(f"External image not found: {p}")

    print("\nDone. Results are in:", SAVE_DIR)


if __name__ == "__main__":
    main()
