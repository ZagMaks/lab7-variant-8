import time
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
    N = x.size
    if N <= 1:
        return x.astype(np.complex128)
    if N % 2 != 0:
        raise ValueError(f"Довжина масиву для ШПФ має бути степенем двійки, отримано N={N}")

    even = fft_recursive(x[::2])
    odd = fft_recursive(x[1::2])
    factor = np.exp(-2j * np.pi * np.arange(N // 2) / N) * odd
    return np.concatenate([even + factor, even - factor])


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

    X_dft = dft_matrix(x)
    X_fft = fft_recursive(x)
    X_ref = np.fft.fft(x)

    dft_ok = bool(np.allclose(X_dft, X_ref))
    fft_ok = bool(np.allclose(X_fft, X_ref))

    N_bench = 1024
    x_bench = rng.normal(0.0, 1.0, size=N_bench)
    repeats = 10
    t_start = time.perf_counter()
    for _ in range(repeats):
        dft_matrix(x_bench)
    dft_time_ms = (time.perf_counter() - t_start) / repeats * 1000.0

    t_start = time.perf_counter()
    for _ in range(repeats):
        fft_recursive(x_bench)
    fft_time_ms = (time.perf_counter() - t_start) / repeats * 1000.0

    speedup = dft_time_ms / fft_time_ms

    print(f"Збіг dft_matrix з np.fft.fft:    {dft_ok}")
    print(f"Збіг fft_recursive з np.fft.fft: {fft_ok}")
    print(
        f"Швидкодія (N = {N_bench}): ДПФ = {dft_time_ms:.2f} мс, "
        f"ШПФ = {fft_time_ms:.2f} мс, прискорення = {speedup:.1f}x"
    )

    M_values = np.arange(1, N // 2 + 1)
    rmse_values = np.empty(M_values.size, dtype=np.float64)

    for idx, M in enumerate(M_values):
        x_rec = idft_approx(X_fft, int(M))
        rmse_values[idx] = np.sqrt(np.mean((x - x_rec) ** 2))

    M1, M2 = 5, 15
    rmse_max = 0.28

    valid_idx = np.where(rmse_values <= rmse_max)[0]
    if valid_idx.size == 0:
        raise RuntimeError("Не знайдено кількості гармонік M, що задовольняє поріг RMSE_max.")

    M_opt = int(M_values[valid_idx[0]])
    rmse_opt = float(rmse_values[valid_idx[0]])

    x_rec_M1 = idft_approx(X_fft, M1)
    x_rec_M2 = idft_approx(X_fft, M2)
    x_rec_opt = idft_approx(X_fft, M_opt)

    rmse_M1 = float(rmse_values[M1 - 1])
    rmse_M2 = float(rmse_values[M2 - 1])

    print(f"RMSE(M1={M1}) = {rmse_M1:.4f} А | RMSE(M2={M2}) = {rmse_M2:.4f} А")
    print(f"Оптимальна кількість гармонік: M_opt = {M_opt} (RMSE = {rmse_opt:.4f} А <= {rmse_max} А)")


if __name__ == "__main__":
    main()
