"""
Generuje wszystkie wykresy i statystyki projektu jednym poleceniem (z korzenia projektu):
    python -m protac_link.visualization.make_all

Uruchamia po kolei: statystyki datasetów, wykresy danych, wykresy tokenizera, wykres fine-tuningu,
wykresy ablacji. Każdy krok działa w osobnym procesie; błąd jednego (np. brak danych na danym etapie pipeline'u) nie
zatrzymuje reszty, tylko trafia do podsumowania na końcu. Inferencję (infer.py) uruchamiasz osobno: wymaga modelu.
"""
import subprocess
import sys
import time

from protac_link.common.config import ROOT

STEPS = [
    ("statystyki datasetów", "protac_link.data.dataset_stats", ["--pretrain-rows", "500000"]),
    ("wykresy danych", "protac_link.visualization.dataset_plots", ["--pretrain-rows", "500000"]),
    ("wykresy tokenizera", "protac_link.visualization.tokenizer_plots", []),
    ("wykresy treningu", "protac_link.visualization.training_plots", []),
    ("wykresy ablacji", "protac_link.analysis.ablation_plots", []),
]


def main():
    results = []
    for name, module, args in STEPS:
        print(f"\n{'=' * 70}\n>>> {name}: {module}\n{'=' * 70}", flush=True)
        t = time.time()
        code = subprocess.run([sys.executable, "-m", module, *args], cwd=ROOT).returncode
        results.append((name, code, time.time() - t))
    print("\nPodsumowanie:")
    for name, code, sec in results:
        print(f"  {'OK    ' if code == 0 else 'BŁĄD '} {name} ({sec:.0f} s)")
    if any(code for _, code, _ in results):
        sys.exit(1)


if __name__ == "__main__":
    main()
