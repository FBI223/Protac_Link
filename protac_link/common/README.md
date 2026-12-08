# common: wspólne funkcje

Małe moduły używane przez wszystkie pozostałe podpakiety (jedno źródło prawdy zamiast kopii w każdym skrypcie).

| Plik | Zawartość |
|---|---|
| `config.py` | `ROOT` (korzeń projektu), `abspath(rel)`, `load_config()` (czyta `config.yaml`), `tokenizer_dir(name)`, `finetune_paths(cfg)`: ścieżki plików train/val/test i nazwa splitu zapisana w `_split.txt` |
| `chem.py` | funkcje RDKit: `mol_or_none`, `canon`, `no_stereo`, `n_dummies` (liczba punktów `*`), `heavy_atoms`, `largest_fragment`, `strip_dummies`; `SINGLE_ACYCLIC` (wiązania, w których wolno ciąć) |
| `assemble.py` | `assemble(warhead, e3, linker)`: składa PROTAC z trzech fragmentów (obie orientacje linkera) i oznacza atomy rolą `warhead`/`linker`/`e3` (`role_atoms`); jedna implementacja dla oceny (`assemble_ok`) i rysowania |
| `markdown.py` | `md_table`, `df_to_md`: tabele Markdown do raportów |
| `protac_format.py` | format wejścia modelu i reguły tokenów: `build_input`, `linker_type` (PEG/ALKYL/CYCLIC/LINEAR), `e3_class`, `target_class` (słowa kluczowe `TARGET_KEYWORDS`; klasa `BCL2` obejmuje BCL-2/BCL-xL/BCL-W/MCL-1/BAX/BAK, a nie BCL6), słowniki tokenów `LINK`/`E3`/`TGT`; `split_input(inp)` rozbija wejście modelu na tokeny sterujące, warhead i E3 |

Format wejścia (`build_input`): `[L_n] [LINK_x] [SPAN_n] [E3_x] [TGT_x] warhead* <SEP> E3*`; `[E3_x]` i `[TGT_x]` są opcjonalne (`e3_cls`/`tgt_cls` = None pomija token) i w fine-tuningu domyślnie wyłączone w `config.yaml` (`finetune_conditioning.use_e3_token`/`use_target_token`); słowniki tokenów zostają w tokenizerze (`linker_span(linker)` = liczba wiązań między dwoma `*`; `props.py`: SA, PAINS, rotowalność, donory H linkera; `pains_touches` = PAINS tylko tam, gdzie wzorzec dotyka atomów linkera, używane przy filtrze kandydatów w `inference/infer.py`). Zmiana reguł klas (typ linkera, klasa
ligazy lub celu) odbywa się **tylko tu**; nowy token wymaga też przebudowania tokenizera i powtórzenia pretrainingu.
