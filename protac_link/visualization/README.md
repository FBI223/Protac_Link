# visualization: wykresy etapów pipeline'u i rysowanie cząsteczek

Wszystkie wykresy są liczone z zapisanych plików (nie wymagają GPU) i zapisywane jako PNG do podfolderów `figures/` przy
danych, które opisują. Jednolity styl i paleta: `style.py`. Kolory ról w cząsteczkach: warhead niebieski `#257de0`, linker
pomarańczowy `#f47230`, ligand E3 zielony `#00b894` (pierwsze trzy kolory zwalidowanej palety).

| Plik (`python -m protac_link.visualization.<nazwa>`) | Etap | Wynik |
|---|---|---|
| `make_all` | wszystkie poniżej + statystyki + wykresy ablacji, każdy w osobnym procesie; błąd jednego nie zatrzymuje reszty | podsumowanie OK / BŁĄD |
| `dataset_plots` (`--pretrain-rows`, `--examples`) | dane | `DATASETS/stats/figures/`: bazy, długość i typ linkera, klasy w splitach, przecieki, przykłady rozkładu na warhead/linker/E3 |
| `tokenizer_plots` | tokenizacja | `tokenizer_<nazwa>/figures/`: długość w tokenach (z limitem), najczęstsze tokeny, użycie tokenów sterujących, przykład podziału BPE |
| `training_plots` | trening | `finetuned_models_<split>/figures/finetune_porownanie.png` |
| `molecules` | (biblioteka) | rysowanie: `draw_mol`, `draw_fragment`, `draw_protac` (SVG/PNG z podświetleniem ról), `role_legend_html` |
| `style` | (biblioteka) | paleta, kolory splitów/typów/modeli, `apply_style`, `title`, `save` |

Wykresy ablacji rysuje `analysis/ablation_plots.py`, a raport z inferencji `inference/render.py` (oba korzystają z `style` i
`molecules`). Statystyki liczbowe (tabele) dla wykresów danych pochodzą z `data/dataset_stats.py`.

Uruchomienie wszystkiego: `python -m protac_link.visualization.make_all` (z korzenia projektu). Etap, dla którego brakuje
danych (np. nie było jeszcze fine-tuningu), zostanie pominięty z komunikatem.
