# protac_link: pakiet z kodem

Cały kod projektu. Uruchamiasz go z korzenia projektu jako moduł: `python -m protac_link.<podpakiet>.<skrypt>`.
Ścieżki są liczone względem korzenia ([common/config.py](common/config.py)), więc katalog roboczy nie ma znaczenia, a
parametry są w `../config.yaml`.

| Podpakiet | Rola | Typowy skrypt |
|---|---|---|
| [common/](common/README.md) | wspólne funkcje: config, RDKit, format wejścia i tokeny | (importowane) |
| [data/](data/README.md) | bazy PROTAC i ChEMBL → pliki treningowe | `convert_databases`, `data_prep`, `prepare_finetune_data` |
| [tokenization/](tokenization/README.md) | tokenizer BPE i jego diagnostyka | `build_tokenizers`, `check_tokens` |
| [training/](training/README.md) | model, pretraining, fine-tuning, generacja i ocena | `pretrain`, `finetune` |
| [inference/](inference/README.md) | generowanie linkerów dla zadanych warheadów/E3/tokenów + raport HTML z cząsteczkami | `infer`, `render` |
| [visualization/](visualization/README.md) | wykresy etapów pipeline'u i rysowanie cząsteczek | `make_all`, `dataset_plots`, `tokenizer_plots`, `training_plots` |
| [analysis/](analysis/README.md) | ablacja, wykresy ablacji, statystyka, diagnostyka | `ablation`, `ablation_plots` |

Przepływ danych (strzałki = pliki w `DATASETS/` i katalogach modeli):

```
bazy PROTAC ──convert_databases──► DATASETS/unified/*.csv ──prepare_finetune_data──► finetune_dataset_1d_{train,val,test}.csv
ChEMBL ──data_prep──► pretraining_dataset.csv                                              │
        └────────────────────┬──────────────────────────────────────────────────────────┘
                       build_tokenizers ──► tokenizer_bpe/
                             │
              pretrain ──► pretrained_models/ ──finetune──► finetuned_models_<split>/ ──ablation──► ablation_runs_<split>/
                                                                   └──infer──► inference_runs/<nazwa>/report.html

statystyki:  unified/, finetune_dataset_*  ──dataset_stats──► DATASETS/stats/      wykresy: visualization/make_all ──► */figures/
```

Zasada zależności między podpakietami: `common` nie importuje niczego z projektu, a pozostałe podpakiety mogą importować
`common` (`training` także własne moduły, `analysis`, `inference` i `visualization` także `training`/`data`). Rysowanie
(`visualization/molecules.py`) jest współdzielone przez inferencję i wykresy danych.
