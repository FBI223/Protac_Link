# data: przygotowanie danych

Zamienia surowe bazy i ChEMBL na pliki, na których uczą się modele. Kolejność uruchamiania:

| # | Skrypt (`python -m protac_link.data.<nazwa>`) | Wejście | Wyjście |
|---|---|---|---|
| 1 | `convert_databases` (tylko Linux/WSL; opcje `--limit N`, `--procs N`) | `DATASETS/PROTAC_DB`, `PROTACPEDIA`, `TPDDB`, `TACK` | `DATASETS/unified/<baza>.csv` + raport pokrycia |
| 2 | `data_prep` (ok. 20 min, raz; opcja `--exclude`: none, exact lub like) | `DATASETS/chembl_37_chemreps.txt.gz`, `unified/` | `DATASETS/pretraining_dataset.csv` (`input`, `target`) |
| 3 | `prepare_finetune_data` | `DATASETS/unified/*.csv` | `finetune_dataset_1d.csv`, `_train/_val/_test.csv`, `_split.txt` |
| – | `protac_w_pretrainingu` (opcje `--scan-pretrain`, `--max-rows N`, `--procs N`) | `finetune_dataset_1d.csv`, ChEMBL, opcjonalnie `pretraining_dataset.csv` | `DATASETS/stats/protac_w_pretrainingu*.csv`, `chembl_id_do_wykluczenia.txt` |
| – | `linker_stats` (diagnostyka) | `unified/` | rozkłady typów, motywów i długości linkerów (tekst na ekranie) |
| – | `dataset_stats` (opcje `--pretrain-rows N`, `--count-rows`) | `unified/`, pliki fine-tuningu, próbka pretrainingu | `DATASETS/stats/stats_report.md` + CSV |

`run_pipeline.py` w korzeniu uruchamia te kroki jednym poleceniem (`data_prep` jest długi, więc włącza go flaga `RUN_DATA_PREP` w skrypcie).

## Pliki

- `decompose.py` – rozkład PROTAC-a na `warhead* – linker(*,*) – E3*` z użyciem bibliotek PROTAC-DB (linkery, ligandy E3).
  Tnie w każdej parze pojedynczych niepierścieniowych wiązań i punktuje cięcia: więcej kotwic zgodnych z biblioteką = lepiej,
  przy remisie wygrywa dłuższy linker. Klasa `Decomposer`.
- `convert_databases.py` – czytniki baz o różnych formatach (xlsx/csv/txt/parquet) → wspólny format; rozkład równolegle,
  z limitem czasu na cząsteczkę (SIGALRM, dlatego Linux).
- `data_prep.py` – pretraining (wykluczanie PROTAC-ów z ChEMBL wg `data.exclude` w config.yaml, domyślnie `like`: `exact` = cząsteczki identyczne z PROTAC-ami z baz, `like` = exact + cząsteczki z motywem ligandu E3 i >= 40 atomów, `none` = bez wykluczania; flaga `--exclude` ma pierwszeństwo): każdą cząsteczkę ChEMBL tnie w 2 miejscach na `kotwica1 – linker – kotwica2`; wejście ma losowe
  warianty SMILES kotwic (augmentacja), cel jest zawsze kanoniczny; długość linkera 4–30; ok. 10% `[L_AUTO]`, `[LINK_AUTO]` i `[SPAN_AUTO]` (niezależnie); wagi typów linkera (`data.linker_type_weights`): typ z wagą >1 dostaje dodatkowe warianty wejścia (więcej wierszy), z wagą <1 część cięć jest losowo odrzucana.
- `prepare_finetune_data.py` – łączy bazy, deduplikuje, dodaje tokeny sterujące (rzadkie kategorie < `min_token_count` łączy w
  `OTHER`/`AUTO`) i dzieli dane strategią z `config.yaml` (`pair`, `linker`, `warhead`, `warhead_scaffold`, `target`, `e3`,
  `random`); wypisuje raport przecieków między train, val i test.
- `dataset_stats.py` – statystyki datasetów: źródła i nakładanie się baz, rozmiary splitów, przecieki (te same linkery, warheady, cele w train i test),
  kategorie tokenów, rozkład długości i typu linkera, porównanie z pretrainingiem (odległość TV). Tabele są też używane przez
  `visualization/dataset_plots.py`.
- `protac_w_pretrainingu.py` – kontrola wycieku pretraining → fine-tuning: ile i które PROTAC-i z fine-tuningu (train, val, test) są cząsteczkami ChEMBL,
  z których powstał pretraining (poziom 1, z identyfikatorem ChEMBL), a z `--scan-pretrain` także ile wierszy `pretraining_dataset.csv`
  ma dokładnie ten sam linker i parę kotwic (poziom 2, dolne oszacowanie). Zapisuje listę ID ChEMBL PROTAC-ów z val i test do wykluczenia
  z pretrainingu. Skrypt tylko czyta dane.
- `linker_stats.py` – statystyki do ustalania reguł typów linkera (klasa poniżej ok. 5% danych jest za rzadka).

## Uwagi

- Split `target`: grupą jest **składowa połączona białek** (`target_groups`): wpisy z kilkoma białkami (`P10275/P10275`, `smarca2;smarca4`) łączą
  grupy, więc żadne białko nie jest jednocześnie w train i w val/test (sprawdzone: 0 PROTAC-ów z val/test z białkiem z train). `max_group_fraction`
  (domyślnie 0,25) zostawia w train grupy większe niż ćwierć rozmiaru val/test, żeby te zbiory składały się z wielu celów. `search_trials` (3000)
  losuje tyle układów grup i wybiera ten, w którym val i test mają skład `balance_columns` (klasa celu, ligazy, typ linkera) najbliższy całości,
  z jak najmniejszym udziałem największej grupy; seed zapewnia powtarzalność. Etykieta grupy do
  `test_groups`/`val_groups` to np. `U:O60885`.
- Wybór strategii splitu: `config.yaml → data.finetune_split`. Zmiana wymaga ponownego `prepare_finetune_data`, a wyniki
  fine-tuningu trafiają do osobnego katalogu `finetuned_models_<split>/`.
- Filtr biblioteki linkerów w `decompose.py` ma znaną nieścisłość (zakres długości 4–32 zamiast 2–30); zob. README w korzeniu.
- `data_prep` domyślnie wyklucza z ChEMBL PROTAC-i z baz (`data.exclude: like`). Po zmianie pretrainingu trzeba przebudować tokenizer
  i powtórzyć pretraining (zob. „Znane ograniczenia” w README w korzeniu). Skala: pomiar na bieżących danych dał ok. 21% PROTAC-ów
  z fine-tuningu obecnych w ChEMBL (val 27%, test 26%); `protac_w_pretrainingu` pokazuje listę i ID; lista cząsteczek usuniętych z pretrainingu jest w `DATASETS/stats/pretrain_wykluczone_protaci.txt`.
