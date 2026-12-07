"""
Uruchamia po kolei etapy PRZYGOTOWANIA DANYCH jednym kliknięciem w PyCharm (Run na tym pliku) albo `python run_pipeline.py`.
Etapy odpalane są w tym samym interpreterze (np. WSL + conda protac_link), a błąd któregokolwiek zatrzymuje całość.
Trening (pretrain / finetune / ablation) uruchamiasz osobno - patrz README.md.

Włącz/wyłącz etapy w liście STEPS. Kolejność ma znaczenie: convert_databases PRZED data_prep, a build_tokenizers PO obu
(korpus tokenizera = próbka pretrainingu + zbiór train fine-tuningu).
"""
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent

LIMIT = 0              # 0 = pełne bazy; np. 300 = szybki test konwertera na 300 PROTAC-ach z każdej bazy
RUN_DATA_PREP = True   # cięcie ChEMBL (ok. 20 min); gotowy plik pretrainingu możesz zostawić (False). Wykluczanie PROTAC-ów: data.exclude w config.yaml
                       # (reguły typu linkera [LINK_x] w pretrainingu są te same co w common/protac_format.py; ich skutki pokazuje linker_stats)

STEPS = [
    # (włączony, moduł, argumenty)
    (True,          "protac_link.data.convert_databases",      ["--limit", str(LIMIT)] if LIMIT else []),   # bazy PROTAC -> DATASETS/unified/
    (True,          "protac_link.data.linker_stats",           []),   # rozkład typów i długości linkerów (diagnostyka reguł)
    (RUN_DATA_PREP, "protac_link.data.data_prep",              []),   # cięcie ChEMBL -> DATASETS/pretraining_dataset.csv
    (True,          "protac_link.data.prepare_finetune_data",  []),   # łączenie baz, tokeny, split train/val/test
    (True,          "protac_link.tokenization.build_tokenizers", []), # tokenizer BPE
    (True,          "protac_link.tokenization.check_tokens",   []),   # diagnostyka tokenizera
    (True,          "protac_link.analysis.compare_distributions", []),  # pretraining vs PROTAC: długość i typ linkera
    (True,          "protac_link.data.dataset_stats",          ["--pretrain-rows", "200000"]),   # statystyki zbiorów -> DATASETS/stats/
    (True,          "protac_link.visualization.dataset_plots", ["--pretrain-rows", "200000"]),   # wykresy danych -> DATASETS/stats/figures/
    (True,          "protac_link.visualization.tokenizer_plots", []),   # wykresy tokenizera -> tokenizer_bpe/figures/
]

for enabled, module, args in STEPS:
    if not enabled:
        continue
    print(f"\n{'=' * 70}\n>>> {module} {' '.join(args)}\n{'=' * 70}", flush=True)
    t = time.time()
    code = subprocess.run([sys.executable, "-m", module, *args], cwd=ROOT).returncode
    if code != 0:
        sys.exit(f"\nEtap {module} zakończył się błędem (kod {code}). Dalsze etapy pominięte.")
    print(f"<<< {module} gotowe w {time.time() - t:.0f} s", flush=True)

print("\nWszystkie wybrane etapy zakończone.")
