import os
import cv2
import matplotlib

matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
from tensorflow import keras
# noinspection PyUnresolvedReferences
from tensorflow.keras import layers
import numpy as np

from sklearn.metrics import confusion_matrix, classification_report, accuracy_score, precision_recall_fscore_support


def load_and_prepare_mnist():
    (x_train, y_train), (x_test, y_test) = keras.datasets.mnist.load_data()

    x_train = x_train.astype("float32") / 255.0
    x_test = x_test.astype("float32") / 255.0

    x_train = x_train.reshape(-1, 784)
    x_test = x_test.reshape(-1, 784)

    return (x_train, y_train), (x_test, y_test)


def build_model():
    model = keras.Sequential([
        layers.Input(shape=(784,)),
        layers.Dense(128, activation="relu"),
        layers.Dense(64, activation="relu"),
        layers.Dense(10, activation="softmax")
    ])

    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )
    return model


def train_model(model, x_train, y_train, x_test, y_test):
    history = model.fit(
        x_train, y_train,
        epochs=10,
        batch_size=32,
        validation_data=(x_test, y_test),
        verbose=1
    )
    return history


def evaluate_model(model, x_test, y_test):
    loss, acc = model.evaluate(x_test, y_test, verbose=0)
    print(f"\nТочність на тестових даних: {acc * 100:.2f}%")
    print(f"Loss на тестових даних: {loss:.4f}")
    return loss, acc


def metrics_and_confusion(model, x_test, y_test, show_plot=True):
    probs = model.predict(x_test, verbose=0)
    y_pred = np.argmax(probs, axis=1)

    acc = accuracy_score(y_test, y_pred)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_test, y_pred, average="macro", zero_division=0
    )

    print("\n=== Метрики (macro-average) ===")
    print(f"Accuracy : {acc:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall   : {recall:.4f}")
    print(f"F1-score : {f1:.4f}")

    print("\n=== Детальний звіт по класах ===")
    print(classification_report(y_test, y_pred, digits=4))

    cm = confusion_matrix(y_test, y_pred)

    if show_plot:
        plt.figure(figsize=(7, 6))
        plt.imshow(cm, cmap="Blues")
        plt.title("Матриця помилок (Confusion Matrix)")
        plt.xlabel("Передбачений клас")
        plt.ylabel("Істинний клас")
        plt.colorbar()
        plt.xticks(range(10))
        plt.yticks(range(10))

        for i in range(10):
            for j in range(10):
                plt.text(j, i, cm[i, j], ha="center", va="center", fontsize=8)

        plt.tight_layout()
        plt.show()

    return cm


def preprocess_handwritten_image(image_path):
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Файл не знайдено: {image_path}")

    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)

    img_blur = cv2.GaussianBlur(img, (5, 5), 0)

    _, th = cv2.threshold(img_blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    th = cv2.morphologyEx(th, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8), iterations=1)

    contours, _ = cv2.findContours(th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    c = max(contours, key=cv2.contourArea)
    x, y, w, h = cv2.boundingRect(c)
    digit = th[y:y + h, x:x + w]

    target = 20
    if h > w:
        new_h = target
        new_w = int(round(w * (target / h)))
    else:
        new_w = target
        new_h = int(round(h * (target / w)))

    digit_resized = cv2.resize(digit, (new_w, new_h), interpolation=cv2.INTER_AREA)

    canvas = np.zeros((28, 28), dtype=np.uint8)
    x_off = (28 - new_w) // 2
    y_off = (28 - new_h) // 2
    canvas[y_off:y_off + new_h, x_off:x_off + new_w] = digit_resized

    ys, xs = np.where(canvas > 0)
    if len(xs) > 0 and len(ys) > 0:
        cx = int(xs.mean())
        cy = int(ys.mean())
        shift_x = 14 - cx
        shift_y = 14 - cy
        M = np.float32([[1, 0, shift_x], [0, 1, shift_y]])
        canvas = cv2.warpAffine(canvas, M, (28, 28), borderValue=0)

    canvas = canvas.astype("float32") / 255.0
    vec = canvas.reshape(1, 784)
    return canvas, vec


def recognize_handwritten_digit(model, image_path, show=True):
    img28, vec = preprocess_handwritten_image(image_path)
    probs = model.predict(vec, verbose=0)[0]
    pred = int(np.argmax(probs))
    conf = float(np.max(probs))

    print(f"\nРозпізнано цифру: {pred} (впевненість: {conf * 100:.2f}%)")

    if show:
        plt.figure(figsize=(3, 3))
        plt.imshow(img28, cmap="gray")
        plt.title(f"Pred: {pred} ({conf * 100:.1f}%)")
        plt.axis("off")
        plt.show()

    return pred, conf


def plot_history(history):
    plt.figure()
    plt.plot(history.history["accuracy"], label="Train accuracy")
    plt.plot(history.history["val_accuracy"], label="Val accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.legend()
    plt.grid(True)
    plt.show()

    plt.figure()
    plt.plot(history.history["loss"], label="Train loss")
    plt.plot(history.history["val_loss"], label="Val loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.grid(True)
    plt.show()


def main():
    (x_train, y_train), (x_test, y_test) = load_and_prepare_mnist()

    model = build_model()
    model.summary()

    history = train_model(model, x_train, y_train, x_test, y_test)

    evaluate_model(model, x_test, y_test)

    metrics_and_confusion(model, x_test, y_test, show_plot=True)

    plot_history(history)

    example_path = "i.jpg"
    if os.path.exists(example_path):
        recognize_handwritten_digit(model, example_path, show=True)
    else:
        print("\nФайл my_digit.png не знайдено.")


if __name__ == "__main__":
    main()
