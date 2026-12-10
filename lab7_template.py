import numpy as np
import matplotlib.pyplot as plt


# Глобальні налаштування стилю звіту
plt.rcParams["figure.figsize"] = (12.5, 8.5)
plt.rcParams["font.size"] = 10
plt.rcParams["axes.grid"] = True
plt.rcParams["grid.linestyle"] = ":"
plt.rcParams["grid.alpha"] = 0.7


def dft_matrix(x: np.ndarray) -> np.ndarray:
    """Еталон векторизованого прямого ДПФ без циклів (через Broadcasting)."""
    N = x.size
    n = np.arange(N)
    k = n.reshape((N, 1))
    W = np.exp(-2j * np.pi * k * n / N)
    return W @ x


def idft_approx(X: np.ndarray, M: int) -> np.ndarray:
    """Відновлення дійсного сигналу за першими M гармоніками."""
    N = X.size
    if not (0 <= M <= N // 2):
        raise ValueError(f"Кількість гармонік M має бути в межах [0, {N // 2}], отримано {M}")
    X_trunc = np.zeros_like(X, dtype=np.complex128)
    X_trunc[0] = X[0]
    if M > 0:
        X_trunc[1 : M + 1] = X[1 : M + 1]
        X_trunc[-M:] = X[-M:]
    n = np.arange(N).reshape((N, 1))
    k = np.arange(N)
    W_inv = np.exp(2j * np.pi * n * k / N) / N
    x_rec = W_inv @ X_trunc
    return np.real(x_rec)


def fft_recursive(x: np.ndarray) -> np.ndarray:
    """Рекурсивний алгоритм ШПФ (Кулі — Тьюкі) для N = 2^p."""
    # TODO: Реалізувати базовий випадок (N <= 1) та рекурсивне розбиття на x[::2] і x[1::2]
    pass


def main() -> None:
    N = 256
    T = 1.0
    fs = N / T
    t = np.linspace(0, T, N, endpoint=False)
    x0 = (
        4.0 * np.sin(2 * np.pi * 5 * t)
        + 1.2 * np.sin(2 * np.pi * 15 * t)
        + 0.5 * np.sin(2 * np.pi * 25 * t)
    )
    sigma = 0.25
    rng = np.random.default_rng(seed=8)
    noise = rng.normal(loc=0.0, scale=sigma, size=N)
    x = x0 + noise
    np.savez("signal_data.npz", t=t, x=x, x0=x0)
    with np.load("signal_data.npz") as file:
        t_loaded = file["t"]
        x_loaded = file["x"]
        x0_loaded = file["x0"]

    assert np.array_equal(t, t_loaded)
    assert np.array_equal(x, x_loaded)
    assert np.array_equal(x0, x0_loaded)
    t, x = t_loaded, x_loaded
    print(f"Дані успішно збережено та перевірено у файлі 'signal_data.npz' (N = {N}, fs = {fs:.0f} Гц).")


if __name__ == "__main__":
    main()
