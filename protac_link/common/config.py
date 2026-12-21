"""
Wczytywanie config.yaml i rozwiązywanie ścieżek względem KORZENIA PROJEKTU (folder z config.yaml i README.md).
Dzięki temu każdy skrypt działa z dowolnego katalogu roboczego (PyCharm, WSL, `python -m ...`).
"""
import os
from pathlib import Path
from typing import NamedTuple

import yaml

# Korzeń projektu = dwa poziomy nad tym plikiem (common/ -> protac_link/ -> korzeń); stąd wszystkie ścieżki względne z config.yaml
ROOT = Path(__file__).resolve().parents[2]


def abspath(rel):
    """Ścieżka z configu -> bezwzględna (ścieżki bezwzględne zostają bez zmian)."""
    return str(ROOT / rel)


def load_config():
    """Wczytuje config.yaml z korzenia projektu jako słownik. Zmienna środowiskowa PROTAC_CONFIG wskazuje inny plik (np. do porównań
    z innymi danymi bez edycji config.yaml); ścieżki wewnątrz configu dalej są względem korzenia projektu."""
    path = os.environ.get("PROTAC_CONFIG") or (ROOT / "config.yaml")
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def pretrain_path(cfg):
    """
    Plik pretrainingu, na którym uczy się pretrain.py i budują tokenizery: gdy data.pretrain_geometry.enabled, to wersja z tokenami geometrii linkera
    (data/pretrain_geometry.py dopisuje je do data.pretrain_data), w przeciwnym razie zwykły data.pretrain_data.
    """
    d = cfg["data"]
    g = d.get("pretrain_geometry") or {}
    if not g.get("enabled", False):
        return abspath(d["pretrain_data"])
    path = abspath(g.get("output_file", "DATASETS/pretraining_dataset_geom.csv"))
    if not os.path.exists(path):
        raise FileNotFoundError(f"data.pretrain_geometry.enabled = true, ale brak pliku {path}: uruchom `python -m protac_link.data.pretrain_geometry` "
                                f"(po data_prep) albo ustaw enabled: false.")
    return path


def tokenizer_dir(name):
    """Katalog tokenizera, np. 'bpe' -> <ROOT>/tokenizer_bpe."""
    return abspath(f"tokenizer_{name}")


class FinetunePaths(NamedTuple):
    train: str
    val: str
    test: str
    split: str    # strategia splitu, z jaką wygenerowano pliki (zapisuje ją prepare_finetune_data.py)
    suffix: str   # "" dla splitu 'pair', inaczej "_<split>": wyniki innych splitów idą do osobnych katalogów


def finetune_paths(cfg):
    """Pliki train/val/test fine-tuningu i informacja, jaki split w nich jest (brak pliku z markerem = 'pair')."""
    # nazwy plików train/val/test = nazwa pliku fine-tuningu + _train/_val/_test (tworzy je prepare_finetune_data.py)
    base, _ = os.path.splitext(abspath(cfg["data"]["output_file"]))
    marker = f"{base}_split.txt"
    split = "pair"                                  # domyślnie najprostszy split, gdy nie ma pliku z nazwą strategii
    if os.path.exists(marker):
        with open(marker, encoding="utf-8") as f:
            split = f.read().strip() or "pair"
    return FinetunePaths(f"{base}_train.csv", f"{base}_val.csv", f"{base}_test.csv",
                         split, "" if split == "pair" else f"_{split}")
