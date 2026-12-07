"""Statystyka wspólna dla ablation.py i ablation_plots.py (bez zależności od torch)."""
import numpy as np


def paired_bootstrap(a, b, n_boot, seed=0):
    """Różnica średnich (a-b) po przykładach: (średnia, dolna, górna granica 95% CI, dwustronne p) w punktach procentowych."""
    d = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)   # różnica dla każdego przykładu testowego (sparowanie!)
    d = d[np.isfinite(d)]                                         # przykłady bez wyniku (NaN) nie biorą udziału
    if len(d) == 0:
        return (float("nan"),) * 4
    rng = np.random.default_rng(seed)
    # n_boot losowań ze zwracaniem po przykładach; z każdego losowania średnia różnic -> rozkład średniej
    means = d[rng.integers(0, len(d), size=(n_boot, len(d)))].mean(axis=1)
    # dwustronne p: jak często losowa średnia ląduje po drugiej stronie zera (podwojone mniejsze ogony)
    p = 2 * min((means <= 0).mean(), (means >= 0).mean())
    return 100 * d.mean(), 100 * np.percentile(means, 2.5), 100 * np.percentile(means, 97.5), min(1.0, p)


def mean_sd(vals, digits=1):
    """'średnia ± odchylenie' (tekst) z pominięciem braków; '-' gdy brak wartości."""
    vals = [v for v in vals if v is not None and np.isfinite(v)]
    if not vals:
        return "-"
    return f"{np.mean(vals):.{digits}f} ± {np.std(vals, ddof=1) if len(vals) > 1 else 0:.{digits}f}"
