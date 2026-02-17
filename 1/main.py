import numpy as np


def parity_target(X01: np.ndarray) -> np.ndarray:
    s = X01.sum(axis=1)
    return np.where(s % 2 == 1, 1, -1).astype(int)


class RosenblattPerceptron:
    def __init__(self, n_inputs=4, n_associative=300, p_connect=0.7, seed=42):
        self.n_inputs = n_inputs
        self.nA = n_associative
        rng = np.random.default_rng(seed)

        mask = rng.random((n_inputs, self.nA)) < p_connect
        signs = rng.choice([-1, 1], size=(n_inputs, self.nA))
        self.W_sa = (mask * signs).astype(int)

        self.theta_a = rng.integers(low=-1, high=3, size=self.nA)

        self.w_ar = rng.normal(0.0, 0.1, size=self.nA)
        self.b = 0.0

    def A_layer(self, X01: np.ndarray) -> np.ndarray:
        s = X01 @ self.W_sa
        return (s > self.theta_a).astype(int)

    def predict(self, X01: np.ndarray) -> np.ndarray:
        A = self.A_layer(X01)
        score = A @ self.w_ar + self.b
        return np.where(score > 0, 1, -1).astype(int)

    def fit(self, X01: np.ndarray, y: np.ndarray, lr=0.1, epochs=2000, shuffle=True):
        rng = np.random.default_rng(123)
        A = self.A_layer(X01)
        n = X01.shape[0]

        for ep in range(1, epochs + 1):
            idx = np.arange(n)
            if shuffle:
                rng.shuffle(idx)

            errors = 0
            for i in idx:
                a = A[i]
                score = float(a @ self.w_ar + self.b)
                y_hat = 1 if score > 0 else -1

                if y_hat != int(y[i]):
                    self.w_ar += lr * y[i] * a
                    self.b += lr * y[i]
                    errors += 1

            if ep % 50 == 0 or errors == 0:
                y_pred = self.predict(X01)
                acc = (y_pred == y).mean()
                print(f"epoch={ep:4d}  errors={errors:2d}  acc={acc:.3f}")

            if errors == 0:
                break


def main():
    X = np.array([[ (i >> b) & 1 for b in range(3, -1, -1)] for i in range(16)], dtype=int)
    y = parity_target(X)

    model = RosenblattPerceptron(n_inputs=4, n_associative=200, p_connect=0.75, seed=1)
    model.fit(X, y, lr=0.2, epochs=3000)

    y_pred = model.predict(X)
    print("\nTruth table (x1 x2 x3 x4 | target | pred):")
    for xi, ti, pi in zip(X, y, y_pred):
        print(*xi, "|", f"{ti:+d}", "|", f"{pi:+d}")

    acc = (y_pred == y).mean()
    print(f"\nFinal accuracy: {acc*100:.1f}%")


if __name__ == "__main__":
    main()
