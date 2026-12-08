# analysis: ablacja, wykresy i diagnostyka

Skrypty pomocnicze do oceny wyników; żaden nie jest potrzebny do samego treningu.

| Skrypt (`python -m protac_link.analysis.<nazwa>`) | Rola |
|---|---|
| `ablation` | ablacja fine-tuningu: ile daje pretraining, tokeny sterujące (E3, cel, długość, typ), dropout tokenów i ilość danych. Warianty w słowniku `VARIANTS`, aktywne w `ACTIVE`, ziarna w `SEEDS`. Wyniki: `ablation_runs_<split>/results/*.json`, `per_example/*.npz` |
| `ablation_plots` | (Ustawienie `RUN_TAG` musi być takie samo jak w `ablation`.) Wykresy z wyników ablacji (przegląd, różnice z 95% CI, krzywa uczenia, jakość vs nowość, porównanie splitów) → `ablation_runs_<split>/wykresy*/` + `dane_wykresow.csv` |
| `compare_distributions` | porównanie rozkładu długości i typu linkera: pretraining vs bazy PROTAC (odległość TV); nie wymaga RDKit |
| `benchmark_step` | diagnostyka wolnego treningu: osobno środowisko GPU, czysta prędkość GPU, dataloader i krok modelu (`--batch N`) |
| `stats` | `paired_bootstrap` (różnica średnich z przedziałem ufności i p) i `mean_sd`; używane przez ablację i jej wykresy, bez torcha |

## Ustawienia ablacji

- Epoki i `patience` z `training.finetune` w config.yaml (te same co w `finetune`); `SCRATCH_MAX_EPOCHS` = 1,5 x epoki (tylko dla `val_loss`).
- `STOP_RULE`: `"val_loss"` (domyślnie) = early stopping i najlepsza epoka po val loss; `"fixed"` = dokładnie `MAX_EPOCHS` epok, bez early stoppingu,
  ostatni model. `fixed` sprawdza, czy wybór epoki po val loss nie zaniża bazy.
- `RUN_TAG` (np. `"v2"`): dopisek do katalogu wyników (`ablation_runs_target_v2`), żeby nie nadpisać poprzedniej ablacji.
- Raport: dla `baseline_freq` werdykt wg `exact` (długość i typ spełnia z konstrukcji); pod tabelą różnic notatka, że przedziały
  ufności nie obejmują zmienności między ziarnami; w ograniczeniach uwaga o wyborze epoki.
- Metryki `exact_any` i `test_exact_ceiling` (sufit `exact` dla par warhead+E3 z wieloma linkerami) liczone są tak samo jak w `finetune`;
  próbki do generacji (`TEST_GEN_SAMPLES`, `SAMPLE_PROMPTS`) są losowe ze stałym ziarnem, więc wszystkie warianty widzą te same przykłady.
- LR wariantów z pretreningiem jest brany automatycznie z wyników `finetune.py` (przebieg z najniższym `val_eval_loss`; bez wyników skrypt
  przerywa z komunikatem). Żeby wymusić wartość, zostaw w `training.finetune.learning_rates` (config.yaml) tylko ją (wyniki innych LR z katalogu są wtedy ignorowane). LR bez pretreningu to
  `training.finetune.scratch_learning_rate`.
- Ocena BEZ wskazówek (`test_auto_valid`, `test_auto_all_ok`, `test_auto_exact`, `test_auto_novel`): te same przykłady testu z wszystkimi tokenami neutralnymi
  (`[L_AUTO]`, `[LINK_AUTO]`, `[SPAN_AUTO]`, `[E3_ANY]`, `[TGT_ANY]`). Dzięki niej widać, ile daje dropout tokenów (`no_dropout` nigdy nie widział tokenów neutralnych).
  Ustawienia domyślne to 3 ziarna i `RUN_TAG = "full"` (wyniki w `ablation_runs_target_full`; stary `quick` zostaje jako archiwum bez oceny AUTO).
- Nowe warianty: `no_span` (bez `[SPAN_n]`) i `no_augment` (bez augmentacji SMILES warheadu/E3 w treningu); `no_cond` usuwa też `[SPAN_n]`.
  Zgodność z `[SPAN_n]` to flaga `span_ok` (wchodzi do `all_ok`); raport ma też SA score i odsetek PAINS. `baseline_freq` wybiera linker o zadanej długości, typie i rozpiętości.
- Szybki test: `STOP_RULE="fixed"`, `MAX_EPOCHS=8`, `RUN_TAG="v2"`, `ACTIVE=["pretrained","no_e3_tgt","no_dropout"]` (+ `baseline_freq`).

`ablation` używa funkcji z `training.finetune` (`fit`, flagi tokenów) i `training.generation`, więc zmiany w fine-tuningu
automatycznie obejmują ablację. Każde ziarno trenuje osobny model, więc pełna ablacja trwa długo; zacznij od małego `ACTIVE`.
