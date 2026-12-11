import subprocess
import sys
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
    x0 = (4.0 * np.sin(2 * np.pi * 5 * t) + 1.2 * np.sin(2 * np.pi * 15 * t) + 0.5 * np.sin(2 * np.pi * 25 * t))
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

    fig = plt.figure(layout="constrained")
    fig.suptitle("Спектральний аналіз струму нелінійного споживача",fontsize=13,fontweight="bold")

    axes = fig.subplot_mosaic(
        [
            ["time", "time"],
            ["spec", "rmse"],
            ["spec", "hist"],
        ]
    )

    ax_time = axes["time"]
    ax_time.scatter(
        t,
        x,
        s=14,
        color="gray",
        alpha=0.55,
        label="Виміри датчика (з шумом)",
    )
    ax_time.plot(
        t,
        x_rec_M1,
        linestyle="--",
        color="crimson",
        linewidth=1.6,
        label=f"$M_1 = {M1}$ (RMSE = {rmse_M1:.2f} А)",
    )
    ax_time.plot(
        t,
        x_rec_M2,
        linestyle="-.",
        color="darkorange",
        linewidth=1.6,
        label=f"$M_2 = {M2}$ (RMSE = {rmse_M2:.2f} А)",
    )
    ax_time.plot(
        t,
        x_rec_opt,
        linestyle="-",
        color="tab:blue",
        linewidth=2.0,
        label=f"$M_{{opt}} = {M_opt}$ (RMSE = {rmse_opt:.2f} А)",
    )
    ax_time.set_title("Часова область: виміряний сигнал та апроксимація рядом Фур'є")
    ax_time.set_xlabel("Час t, с")
    ax_time.set_ylabel("Струм I, А")
    ax_time.legend(loc="upper right", ncol=2, framealpha=0.92)

    ax_spec = axes["spec"]
    half_N = N // 2
    freqs = np.arange(half_N + 1) * (fs / N)
    amps = (2.0 / N) * np.abs(X_fft[: half_N + 1])
    amps[0] = (1.0 / N) * np.abs(X_fft[0])
    amps[-1] = (1.0 / N) * np.abs(X_fft[half_N])

    ax_spec.bar(freqs, amps, width=0.9, color="teal", edgecolor="black", linewidth=0.4)
    ax_spec.set_title(f"Амплітудний спектр сигналу (0–{int(fs / 2)} Гц)")
    ax_spec.set_xlabel("Частота f, Гц")
    ax_spec.set_ylabel("Амплітуда A, А")
    ax_spec.set_xlim(-2, fs / 2 + 2)
    ax_spec.set_ylim(0, float(np.max(amps)) * 1.18)

    peak_idx = int(np.argmax(amps))
    f_peak = float(freqs[peak_idx])
    a_peak = float(amps[peak_idx])
    ax_spec.annotate(
        f"$f_1 = {f_peak:.0f}$ Гц\n(A = {a_peak:.2f} А)",
        xy=(f_peak, a_peak),
        xytext=(f_peak + 14, a_peak * 0.90),
        arrowprops=dict(arrowstyle="->", lw=1.4, color="black"),
        fontweight="bold",
    )

    # Інформаційний текстовий блок із верифікацією та бенчмарком
    info_text = (
        f"Верифікація та швидкодія (N = {N_bench}):\n"
        f"• Збіг ДПФ з np.fft.fft: {dft_ok}\n"
        f"• Збіг ШПФ з np.fft.fft: {fft_ok}\n"
        f"• Час ДПФ: {dft_time_ms:.1f} мс | ШПФ: {fft_time_ms:.1f} мс\n"
        f"• Прискорення ШПФ: {speedup:.1f}×"
    )
    ax_spec.text(
        0.97,
        0.96,
        info_text,
        transform=ax_spec.transAxes,
        fontsize=9,
        verticalalignment="top",
        horizontalalignment="right",
        bbox=dict(
            boxstyle="round,pad=0.5",
            facecolor="white",
            edgecolor="lightgray",
            alpha=0.95,
        ),
    )

    # --- Графік 3: Залежність похибки RMSE від кількості гармонік M ---
    ax_rmse = axes["rmse"]
    ax_rmse.plot(M_values, rmse_values, color="tab:blue", linewidth=1.8, label="RMSE(M)")
    ax_rmse.axhline(
        rmse_max,
        color="crimson",
        linestyle="--",
        linewidth=1.4,
        label=f"Поріг ({rmse_max:.2f} А)",
    )
    ax_rmse.scatter([M_opt], [rmse_opt], color="crimson", zorder=5, s=45)
    ax_rmse.set_yscale("log")
    ax_rmse.set_title("Похибка апроксимації залежно від кількості гармонік")
    ax_rmse.set_xlabel("Кількість гармонік M")
    ax_rmse.set_ylabel("RMSE, А (log)")
    ax_rmse.legend(loc="lower left")

    ax_rmse.annotate(
        f"$M_{{opt}} = {M_opt}$\n(RMSE = {rmse_opt:.4f} А)",
        xy=(M_opt, rmse_opt),
        xytext=(M_opt + 15, rmse_opt * 0.015),
        arrowprops=dict(arrowstyle="->", color="crimson", lw=1.3),
        color="crimson",
        fontweight="bold",
        bbox=dict(
            boxstyle="round,pad=0.3",
            facecolor="mistyrose",
            edgecolor="crimson",
            alpha=0.85,
        ),
    )

    # --- Графік 4: Гістограма залишків при M_opt ---
    ax_hist = axes["hist"]
    residuals = x - x_rec_opt
    mu_res = float(np.mean(residuals))
    std_res = float(np.std(residuals))

    ax_hist.hist(
        residuals,
        bins=18,
        density=True,
        color="deepskyblue",
        edgecolor="white",
        alpha=0.75,
        label="Залишки e",
    )

    x_norm = np.linspace(residuals.min() - 0.1, residuals.max() + 0.1, 200)
    pdf_norm = (1.0 / (std_res * np.sqrt(2.0 * np.pi))) * np.exp(
        -0.5 * ((x_norm - mu_res) / std_res) ** 2
    )
    ax_hist.plot(
        x_norm,
        pdf_norm,
        color="crimson",
        linewidth=2.0,
        label=f"$N({mu_res:.2f}, {std_res:.2f}^2)$",
    )
    ax_hist.set_title(f"Розподіл залишків при $M_{{opt}} = {M_opt}$")
    ax_hist.set_xlabel("Залишок e, А")
    ax_hist.set_ylabel("Щільність")
    ax_hist.legend(loc="upper right")

    # Збереження у файл перед викликом plt.show()
    report_file = "fourier_analysis_report.png"
    fig.savefig(report_file, dpi=300, bbox_inches="tight")
    print(f"Графічний звіт збережено у файл '{report_file}'.")
    plt.show()


if __name__ == "__main__":
    main()
