# analysis: ablacja, wykresy i diagnostyka

Skrypty pomocnicze do oceny wyników; żaden nie jest potrzebny do samego treningu.

| Skrypt (`python -m protac_link.analysis.<nazwa>`) | Rola |
|---|---|
| `ablation` | ablacja fine-tuningu: ile daje pretraining, tokeny sterujące (E3, cel, długość, typ), dropout tokenów i ilość danych. Warianty w słowniku `VARIANTS`, aktywne w `ACTIVE`, ziarna w `SEEDS`. Wyniki: `ablation_runs_<split>/results/*.json`, `per_example/*.npz` |
| `novelty_reference` | odniesienie do oceny nowości linkerów (bez torcha): `NoveltyReference` rozróżnia „nowy” (spoza train), „ściśle nowy” (też nie ma w val, test ani pretreningu) i „daleko” (ściśle nowy i Tanimoto do train < 0,7); lista linkerów z pretreningu jest budowana raz i zapisywana obok pliku pretreningu; używają jej `training/honest_generation.py` i `inference/infer.py` |
| `honest_eval` | uczciwa ewaluacja używana przez `ablation` i `prepare_finetune_data` (bez torcha): baseline najbliższego sąsiada (`NeighbourBaseline`), klasyfikator podpowiedzi długości/typu/rozpiętości z warheadu i E3 (`HintPredictor`), przeciek test → train po podobieństwie warheadów (`leakage_stats`, `leakage_lines`) |
| `generation_compare` | Porównanie sposobów generowania bez podpowiedzi (AUTO) na zapisanym modelu z `finetune.py`, bez treningu: zachłanne, beam 10, próbkowanie 50 (T=1,0 i 0,7, z filtrem „sensowny" i bez) i baseline `nn`. Miary: top-k, top-k_any, top-10 na nowych linkerach, % sensownych, zgodność rozkładów długości i typu. Wynik → `finetuned_models_<split>/generation_compare.md`. Zmierzone na 1000 przykładach testu (jedno ziarno): jedna propozycja zachłanna trafia w 4,5%, lista 10 propozycji w 14–15% (baseline `nn` 9,7%); próbkowanie daje wyraźnie lepszy rozkład długości i typu niż beam i zachłanne, a filtr „sensowny" nie zmienia top-k (różnice rzędu 1 pp mieszczą się w szumie przy n=1000); żadna strategia nie trafia w linker spoza train |
| `novelty_sweep` | Test parametrów próbkowania na zapisanym modelu (bez treningu, ok. 4 minut): siatka temperatura x top-p (5 x 4, 50 próbek na zapytanie, 300 zapytań, tryb AUTO) i test liczby próbek (do 200). Dla każdego ustawienia liczy różne sensowne linkery, „ściśle nowe” i „daleko od train” (`novelty_reference`), „użyteczne” (daleko, SA ≤ 4, bez PAINS w linkerze), powtarzalność (wylosowane ≥ 2 razy), podobieństwo do prawdziwego linkera i koszt (odsetek sensownych, pokrycie prawdziwego linkera). Wynik w `novelty_sweep_runs/<model>_<data>/` (`summary.md` z rekomendacją, `results.csv`, `samples.csv`, `sweep_grid.png`, `sweep_samples.png`); `--quick` = szybki test działania |
| `ablation_plots` | (Ustawienie `RUN_TAG` musi być takie samo jak w `ablation`.) Wykresy z wyników ablacji (przegląd, różnice z 95% CI, krzywa uczenia, jakość vs nowość, porównanie splitów) → `ablation_runs_<split>/wykresy*/` + `dane_wykresow.csv` |
| `compare_distributions` | porównanie rozkładu długości i typu linkera: pretraining vs bazy PROTAC (odległość TV); nie wymaga RDKit |
| `benchmark_step` | diagnostyka wolnego treningu: osobno środowisko GPU, czysta prędkość GPU, dataloader i krok modelu (`--batch N`) |
| `stats` | `paired_bootstrap` (różnica średnich z przedziałem ufności i p) i `mean_sd`; używane przez ablację i jej wykresy, bez torcha |

## Jak czytać wyniki: trzy tryby oceny

Wynik „z podpowiedziami" daje modelowi długość, typ i rozpiętość **prawdziwego** linkera, więc mierzy odtwarzanie linkera o znanych
wymiarach, a nie generowanie. Dlatego raport (`summary.md`) ma trzy tabele, od najuczciwszej:

| Tryb | Co dostaje model | Kolumny | Rola |
|---|---|---|---|
| **AUTO** | tokeny neutralne (`[L_AUTO] [LINK_AUTO] [SPAN_AUTO]`) | `AUTO exact`, `AUTO top5`, `AUTO exact na nowych`, `AUTO valid+skład.` | **główny wynik** |
| **PRED** | podpowiedzi przewidziane z warheadu i E3 (las losowy uczony tylko na train; trafność w kolumnach `podp.`) | `PRED exact`, `PRED exact na nowych`, `PRED valid` | realistyczne użycie |
| **ORACLE** | podpowiedzi ze złotego linkera | `exact`, `all_ok`, `len_ok`... | górna granica, tylko dodatek |

- **`na nowych`** = exact liczony wyłącznie na przykładach, których złotego linkera nie ma w train (ok. 17-18% testu przy splicie `target`).
  To jedyna miara, czy model coś generuje, a nie wybiera ze znanej biblioteki. Baseline'y wybierające z train mają tu z konstrukcji 0.
- **`AUTO top5`** = złoty linker jest wśród 5 propozycji beam search (`TOPK`).
- **Baseline'y:** `baseline_nn` (linker z najbardziej podobnej pary warhead+E3 z train, bez podpowiedzi), `baseline_freq_auto` (najczęstszy linker, bez
  podpowiedzi), `baseline_freq` (najczęstszy linker o zadanej długości, typie i rozpiętości, **z** podpowiedziami = oracle). Model, który nie bije
  `baseline_nn` w trybie AUTO, uczy się głównie częstości i podobieństwa, a nie generowania.
- **Przeciek test → train** (sekcja na początku raportu): po identycznych napisach i po podobieństwie warheadów (Tanimoto >= 0,5 i 0,7, Morgan r=2).
  Split `target` rozdziela cele białkowe, ale analogi warheadów z tej samej serii mogą zostać w train; przy splicie z 2026-12 ok. 15% testu miało warhead
  z Tanimoto >= 0,7 w train, a ok. 83% linkerów testu występowało w train.
- Flagi na przykład (`per_example/*.npz`) mają klucze `auto_*`, `pred_*`, `*_novel`; miary na nowych linkerach mają NaN poza przykładami z nowym linkerem,
  a tryb, którego wariant nie oceniał (np. baseline bez podpowiedzi w trybie oracle), jest pustą kolumną `-`, nie 0%.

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
- **Wariant `no_potency`** (bez `[POTENCY_x]`) mierzy, czy token potencji DC50 zmienia wynik AUTO; ma sens, gdy `data.finetune_conditioning.use_potency_token` jest włączony (reszta wariantów ma wtedy ten token w wejściu, a `no_cond` go też usuwa). Token ma pomiar tylko dla ok. 17% PROTAC-ów, więc spodziewaj się małej różnicy w exact; jego użyteczność to raczej sterowanie (scenariusze `potencja_<X>` w `infer.py`).
- **Warianty-koncepcje `plus_dist`, `plus_angle`, `plus_shape`, `plus_geom`** dopisują do wejścia tokeny geometrii linkera (`[DIST_n]`, `[ANG_x]`, `[SHAPE_x]`, z kolumn
  `dist_class`, `ang_class`, `shape_class` plików fine-tuningu; dane trzeba przeliczyć `prepare_finetune_data`). Liczą się na **jednym ziarnie** (`"seeds": [0]` w `VARIANTS`),
  żeby tanio sprawdzać wiele pomysłów; porównuje się je z `pretrained` z tego samego ziarna, a wnioski w raporcie są oznaczone jako eksploracyjne. Różnice rzędu 1-2 pp to szum;
  wariant, który wygląda obiecująco, powtórz na kilku ziarnach (usuń `seeds` z jego definicji). Dropout nowych tokenów jest jak w danych: gdy [L_n], [LINK_x] i [SPAN_n] są neutralne,
  neutralne są też one, a poza tym każdy token osobno z `data.token_dropout`. Ocena AUTO neutralizuje je w teście (tabele AUTO to wynik BEZ podpowiedzi), a tabela ORACLE
  używa prawdziwych wartości, więc daje górną granicę tego, co token mógłby wnieść.
- **Warianty `no_dist`, `no_angle`, `no_shape`, `no_geom`** (też 1 ziarno) to odwrotność `plus_*`: dla danych z włączonymi `use_dist_token` / `use_angle_token` / `use_shape_token` baza `pretrained`
  ma te tokeny, a te warianty fine-tunują ten sam model bez nich („ile daje token”). Bez tokenów w danych są tożsame z `pretrained`, więc wyłącz je z `ACTIVE`.
  `plus_*` z kolei dopisują token do danych, które go nie mają (fine-tuning z nowymi embeddingami); gdy dane już go mają, nic nie zmieniają.
- **Warianty `no_e3`, `no_tgt`, `no_e3_tgt` i `no_augment` usunięto:** po decyzjach z ablacji `full` tokeny `[E3_x]`/`[TGT_x]` i augmentacja są wyłączone
  w `config.yaml`, więc byłyby tożsame z bazą (`pretrained`). Wariant `augment` (augmentacja włączona) zostaje do porównania z bazą.
  Pytanie odwrotne (czy dodanie E3/celu coś daje) wymaga włączenia `use_e3_token`/`use_target_token` w config.yaml i ponownego `prepare_finetune_data`.
- Raport ma tabelę **1b: top-k i wiarygodność** (`top3_any`, `top5_any`, `sensowny`, `sensowne w beam`, `różne sensowne`, rozkład długości i typu TV; kod w `training/honest_generation.py`, te same
  definicje co w `finetune.py`). To miary zagregowane (średnia ± odchylenie z ziaren) bez testów istotności; liczone są dla wariantów z modelem, nie dla baseline'ów. Zakres „sensownego" linkera
  (długość, SA) jest wyznaczany z train i wypisywany w logu (`Sensowny linker (z train): ...`).
- `PRED_HINTS` (klasyfikator podpowiedzi, uczony raz na train), `TOPK` (beam search w trybie AUTO) i `SAMPLE_PROMPTS` to ustawienia na górze `ablation.py`.
- Dropout tokenów jest teraz dwuczęściowy (`data.token_dropout_all` + `data.token_dropout`, patrz `data/README.md`), więc `no_dropout` mierzy realną wartość trybu AUTO;
  wcześniej niezależne losowanie dawało wejście bez żadnej wskazówki w ok. 0,1% przykładów, a wynik AUTO nie mówił nic o dropoutcie.
- Warianty: `no_span` (bez `[SPAN_n]`); `no_cond` usuwa też `[SPAN_n]`.
  Zgodność z `[SPAN_n]` to flaga `span_ok` (wchodzi do `all_ok`); raport ma też SA score i odsetek PAINS. `baseline_freq` wybiera linker o zadanej długości, typie i rozpiętości.
- Szybki test: `STOP_RULE="fixed"`, `MAX_EPOCHS=8`, `RUN_TAG="v2"`, `ACTIVE=["pretrained","no_dropout","baseline_nn"]` (+ `baseline_freq_auto`);
  do testu dymnego dodatkowo `TEST_GEN_SAMPLES=300`, `SAMPLE_PROMPTS=0`.
- Nowy przebieg po zmianach (E3/TGT, dropout, augmentacja) wymaga `prepare_finetune_data` i nowego `RUN_TAG` (np. `"v2"`), żeby nie mieszać z `full`.

`ablation` używa funkcji z `training.finetune` (`fit`, flagi tokenów) i `training.generation`, więc zmiany w fine-tuningu
automatycznie obejmują ablację. Każde ziarno trenuje osobny model, więc pełna ablacja trwa długo; zacznij od małego `ACTIVE`.
