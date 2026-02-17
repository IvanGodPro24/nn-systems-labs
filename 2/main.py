import os
import numpy as np
import matplotlib

matplotlib.use("TkAgg")
import matplotlib.pyplot as plt

import torch
import torch.nn as nn


def f_xy(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    return x ** 2 + y ** 2 + 3.0 * np.sin(x / 2.0) + 2.0 * np.cos(y / 3.0)


def make_dataset(grid_n: int = 60, low: float = 0.0, high: float = 10.0, seed: int = 0):
    rng = np.random.default_rng(seed)
    xs = np.linspace(low, high, grid_n)
    ys = np.linspace(low, high, grid_n)
    Xg, Yg = np.meshgrid(xs, ys, indexing="xy")

    Zg = f_xy(Xg, Yg)

    X = np.stack([Xg.ravel(), Yg.ravel()], axis=1).astype(np.float32)
    y = Zg.ravel().reshape(-1, 1).astype(np.float32)

    idx = np.arange(X.shape[0])
    rng.shuffle(idx)
    X = X[idx]
    y = y[idx]

    n = X.shape[0]
    n_train = int(0.8 * n)
    X_train, y_train = X[:n_train], y[:n_train]
    X_test, y_test = X[n_train:], y[n_train:]

    return (X_train, y_train), (X_test, y_test), (Xg, Yg, Zg)


class StandardScaler:
    def __init__(self):
        self.mean = None
        self.std = None

    def fit(self, a: np.ndarray):
        self.mean = a.mean(axis=0, keepdims=True)
        self.std = a.std(axis=0, keepdims=True) + 1e-8
        return self

    def transform(self, a: np.ndarray):
        return (a - self.mean) / self.std

    def inverse_transform(self, a: np.ndarray):
        return a * self.std + self.mean


class FeedForwardNet(nn.Module):
    def __init__(self, in_dim=2, hidden=10, out_dim=1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.Tanh(),
            nn.Linear(hidden, out_dim)
        )

    def forward(self, x):
        return self.net(x)


class CascadeForwardNet(nn.Module):
    def __init__(self, in_dim=2, h1=20, h2=None, out_dim=1):
        super().__init__()
        self.use_h2 = h2 is not None

        self.fc1 = nn.Linear(in_dim, h1)

        if self.use_h2:
            self.fc2 = nn.Linear(in_dim + h1, h2)
            self.out = nn.Linear(in_dim + h1 + h2, out_dim)
        else:
            self.out = nn.Linear(in_dim + h1, out_dim)

        self.act = nn.Tanh()

    def forward(self, x):
        h1 = self.act(self.fc1(x))
        if self.use_h2:
            x2 = torch.cat([x, h1], dim=1)
            h2 = self.act(self.fc2(x2))
            x_out = torch.cat([x, h1, h2], dim=1)
            return self.out(x_out)
        else:
            x_out = torch.cat([x, h1], dim=1)
            return self.out(x_out)


class ElmanNet(nn.Module):
    def __init__(self, input_size=2, hidden_size=15, num_layers=1, out_dim=1):
        super().__init__()
        self.rnn = nn.RNN(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            nonlinearity="tanh",
            batch_first=True
        )
        self.out = nn.Linear(hidden_size, out_dim)

    def forward(self, x):
        x_seq = x.unsqueeze(1)
        rnn_out, _ = self.rnn(x_seq)
        last = rnn_out[:, -1, :]
        return self.out(last)


def mean_relative_error_percent(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    denom = np.maximum(np.abs(y_true), 1e-6)
    rel = np.abs(y_pred - y_true) / denom
    return float(rel.mean() * 100.0)


def train_model(
        model: nn.Module,
        X_train_t: torch.Tensor, y_train_t: torch.Tensor,
        X_test_t: torch.Tensor, y_test_t: torch.Tensor,
        epochs: int = 2000,
        lr: float = 1e-3,
        device: str = "cpu"
):
    model = model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()

    train_losses = []
    test_losses = []

    for ep in range(1, epochs + 1):
        model.train()
        opt.zero_grad()
        pred = model(X_train_t)
        loss = loss_fn(pred, y_train_t)
        loss.backward()
        opt.step()
        train_losses.append(float(loss.item()))

        model.eval()
        with torch.no_grad():
            pred_t = model(X_test_t)
            t_loss = loss_fn(pred_t, y_test_t)
            test_losses.append(float(t_loss.item()))

    return train_losses, test_losses


def predict_numpy(model: nn.Module, X_t: torch.Tensor, device="cpu") -> np.ndarray:
    model.eval()
    with torch.no_grad():
        pred = model(X_t.to(device)).cpu().numpy()
    return pred


def save_loss_plot(train_losses, test_losses, title, path):
    plt.figure()
    plt.plot(train_losses, label="train MSE")
    plt.plot(test_losses, label="test MSE")
    plt.xlabel("Epoch")
    plt.ylabel("MSE")
    plt.title(title)
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(path, dpi=200)
    plt.show(block=True)
    plt.close()


def save_surface_compare(Xg, Yg, Z_true, Z_pred, title, path):
    fig = plt.figure()
    ax = fig.add_subplot(111, projection="3d")

    ax.plot_surface(Xg, Yg, Z_true, alpha=0.7)
    ax.plot_surface(Xg, Yg, Z_pred, alpha=0.7)

    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_zlabel("f(x,y)")
    ax.set_title(title + "\n(True surface + NN surface)")

    plt.tight_layout()
    plt.savefig(path, dpi=200)
    plt.show(block=True)
    plt.close()


def main():
    os.makedirs("lr2_outputs", exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Device:", device)

    (X_train, y_train), (X_test, y_test), (Xg, Yg, Zg) = make_dataset(grid_n=60, low=0, high=10, seed=0)

    x_scaler = StandardScaler().fit(X_train)
    y_scaler = StandardScaler().fit(y_train)

    X_train_n = x_scaler.transform(X_train)
    X_test_n = x_scaler.transform(X_test)
    y_train_n = y_scaler.transform(y_train)
    y_test_n = y_scaler.transform(y_test)

    X_train_t = torch.tensor(X_train_n, dtype=torch.float32, device=device)
    y_train_t = torch.tensor(y_train_n, dtype=torch.float32, device=device)
    X_test_t = torch.tensor(X_test_n, dtype=torch.float32, device=device)
    y_test_t = torch.tensor(y_test_n, dtype=torch.float32, device=device)

    experiments = [
        ("FFBP_1x10", "feedforward", {"hidden": 10}),
        ("FFBP_1x20", "feedforward", {"hidden": 20}),

        ("CFBP_1x20", "cascade", {"h1": 20, "h2": None}),
        ("CFBP_2x10", "cascade", {"h1": 10, "h2": 10}),

        ("ELMAN_1x15", "elman", {"hidden_size": 15, "num_layers": 1}),
        ("ELMAN_3x5", "elman", {"hidden_size": 5, "num_layers": 3}),
    ]

    results = []

    for name, kind, params in experiments:
        print("\n=== Experiment:", name, "===")

        if kind == "feedforward":
            model = FeedForwardNet(in_dim=2, hidden=params["hidden"], out_dim=1)
            epochs = 2500
            lr = 1e-3
        elif kind == "cascade":
            model = CascadeForwardNet(in_dim=2, h1=params["h1"], h2=params["h2"], out_dim=1)
            epochs = 3000
            lr = 1e-3
        elif kind == "elman":
            model = ElmanNet(input_size=2, hidden_size=params["hidden_size"], num_layers=params["num_layers"],
                             out_dim=1)
            epochs = 3500
            lr = 1e-3
        else:
            raise ValueError("Unknown kind")

        train_losses, test_losses = train_model(
            model, X_train_t, y_train_t, X_test_t, y_test_t,
            epochs=epochs, lr=lr, device=device
        )

        loss_path = os.path.join("lr2_outputs", f"{name}_loss.png")
        save_loss_plot(train_losses, test_losses, f"{name}: MSE vs Epoch", loss_path)

        y_test_pred_n = predict_numpy(model, X_test_t, device=device)
        y_test_pred = y_scaler.inverse_transform(y_test_pred_n)
        mre = mean_relative_error_percent(y_test, y_test_pred)

        grid_points = np.stack([Xg.ravel(), Yg.ravel()], axis=1).astype(np.float32)
        grid_points_n = x_scaler.transform(grid_points)
        grid_t = torch.tensor(grid_points_n, dtype=torch.float32, device=device)

        z_pred_n = predict_numpy(model, grid_t, device=device)
        z_pred = y_scaler.inverse_transform(z_pred_n).reshape(Xg.shape)

        surf_path = os.path.join("lr2_outputs", f"{name}_surface.png")
        save_surface_compare(Xg, Yg, Zg, z_pred, f"{name}", surf_path)

        results.append((name, float(train_losses[-1]), float(test_losses[-1]), mre, loss_path, surf_path))

        print(f"Saved: {loss_path}")
        print(f"Saved: {surf_path}")
        print(f"Mean relative error (test): {mre:.6f}%")

    print("\n\n===== SUMMARY =====")
    print("Name\t\tTrainMSE\tTestMSE\t\tMeanRelErr%")
    for r in results:
        print(f"{r[0]:12s}\t{r[1]:.6e}\t{r[2]:.6e}\t{r[3]:.6f}")

    with open(os.path.join("lr2_outputs", "summary.txt"), "w", encoding="utf-8") as f:
        f.write("Name\tTrainMSE\tTestMSE\tMeanRelErr%\n")
        for r in results:
            f.write(f"{r[0]}\t{r[1]:.6e}\t{r[2]:.6e}\t{r[3]:.6f}\n")

    print("\nAll results saved to folder: lr2_outputs/")


if __name__ == "__main__":
    main()
