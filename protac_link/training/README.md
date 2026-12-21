# training: modele, trening i ocena

Model to BART (6+6 warstw, ok. 47 mln parametrów) trenowany od zera, a potem dostrajany na PROTAC-ach. Skrypty z sekcją `USTAWIENIA`
(`pretrain`, `finetune`) można uruchomić przyciskiem Run w PyCharm; USTAWIENIA tylko sterują uruchomieniem, parametry uczenia są w `config.yaml`.

| Plik | Rola |
|---|---|
| `models.py` | `get_model("bart", ...)` i `MODEL_CLASSES` do wczytywania zapisanych modeli |
| `train_utils.py` | wspólne narzędzia: podział batcha (`batch_plan`), `LengthBucketTrainer` (batche z przykładów o podobnej długości), tokenizacja bez obcinania, argumenty Trainera (bf16 na GPU), tabele Markdown |
| `generation.py` | `build_prompts`, `generate` (beam search i próbkowanie), `check_sample` i `evaluate_generation`: metryki poprawności linkera |
| `honest_generation.py` | uczciwa ocena testu dla `finetune.py`: `evaluate_honest` (tryb AUTO bez podpowiedzi, tryb PRED, baseline'y bez uczenia, exact na nowych linkerach), `HonestContext` (baseline'y, klasyfikator podpowiedzi i przeciek liczone raz na przebieg), `neutralize` i `novel_target_mask` (używa ich też ablacja) |
| `pretrain.py` | pełny pretraining na `DATASETS/pretraining_dataset.csv` → `pretrained_models/<model>_bpe_pretrained/`; `SKIP_FINISHED` pomija gotowe modele, `RESUME` wznawia przerwany trening z ostatniego checkpointu |
| `finetune.py` | fine-tuning (`fit(..., stop_rule="val_loss"|"fixed")`: early stopping na val albo stała liczba epok),  ocena generacji na val i test → `finetuned_models_<split>/` (`summary.md`, `results/*.json`) |

`finetune.py` raportuje na teście (`summary.md`, sekcja 1) **tryb AUTO** (wynik główny: model dostaje tylko warhead i E3), **PRED** (podpowiedzi przewidziane z warheadu i E3),
baseline'y bez uczenia (`baseline_nn_*`, `baseline_freq_*`), exact na linkerach spoza train (`*_exact_novel`) oraz przeciek test → train; tryb z podpowiedziami ze złotego linkera
(ORACLE) jest w sekcji 2 jako górna granica. Dodatkowo w AUTO: **top-k** (k = 3, 5, 10; `AUTO_BEAMS` = liczba propozycji beam search) i **top-k_any**, **wiarygodność** (poprawny + składalny + długość i SA w zakresie linkerów z train) z liczbą różnych
sensownych propozycji oraz **odległość rozkładów** długości i typu od linkerów testu (`auto_len_tv`, `auto_type_tv` z odniesieniem `ref_*_tv`), raport sekcje 1a i 1b, oraz **podobieństwo Tanimoto do złotego linkera** (sekcja 1c: `auto_sim`, `auto_sim_top3/10`, `auto_near_miss` = propozycja inna niż wzorzec, ale z Tanimoto ≥ 0,7,
`auto_train_sim` = jak blisko najbliższego linkera z train; te same miary dla baseline'u `nn`) oraz **test sterowalności tokenu potencji** (sekcja 1d: `pot_exact_auto/true/wrong`,
`pot_sim_*`, `pot_sensitive`; tylko przykłady testu z pomiarem DC50, generacja zachłanna z `[POTENCY_UNK]`, z prawdziwym kubełkiem i z dwoma błędnymi; działa tylko gdy dane mają token potencji).
Dwie oceny nowych linkerów (bo `exact_novel` jest miarą niemal nieosiągalną: jedna para warhead+E3 ma wiele poprawnych linkerów): **sekcja 1e** (`novelty_yield`, klucze `nov_<beam|t07|t10|t13>_*`):
próbkowanie 50 propozycji (top-p) w temperaturach 0,7 / 1,0 / 1,3 wobec beam search na 300 zapytaniach, miary to ile RÓŻNYCH sensownych linkerów SPOZA TRAIN wychodzi na zapytanie, jaki to
udział puli, Tanimoto do wzorca i pokrycie złotego linkera; ustawienia `NOVELTY_PROMPTS`, `NOVELTY_SAMPLES`, `NOVELTY_TEMPS` w `finetune.py` (0 zapytań = pomiń). „Nowy” = spoza train to miara
łagodna, więc `NOVELTY_STRICT` dodaje ostrzejsze poziomy z `analysis/novelty_reference.py` (klucze `_new`, `_far`, `_queries_far`, `_far_share`, `_in_pre`): **ściśle nowy** (nie ma w train, val, test ani
w pretreningu) i **daleko** (ściśle nowy i Tanimoto do najbliższego linkera z train < 0,7); pierwsze użycie jednorazowo buduje listę linkerów z pretreningu. **Sekcja 1f**
(`distance_control`, klucze `dist_*`; tylko gdy dane i model mają `[DIST_n]`): dla każdego zapytania 3 żądania odległości (prawdziwy przedział złotego linkera oraz ±4 Å) i kontrola z `[DIST_AUTO]`,
próbkowanie `DIST_SAMPLES` linkerów, odległość wygenerowanych sensownych linkerów z konformerów samego linkera i sprawdzenie, czy mieści się w przedziale; trafienie z żądaniem vs bez,
błąd w Å, liczba NOWYCH linkerów spełniających żądanie i nachylenie wewnątrz zapytania (1 = pełne sterowanie, 0 = ignorowanie tokenu). Konformery liczy `GEOM_PROCS` procesów
(cache geometrii tylko do odczytu). Filtr „sensowny" odrzuca oczywiste śmieci,
a nie dowodzi działania biologicznego. Wyłączysz to przez `HONEST_EVAL = False` w USTAWIENIACH `finetune.py` (`PRED_HINTS` wyłącza tylko PRED). Te same liczby
(na tych samych przykładach) liczy ablacja, więc wynik z `finetune.py` jest porównywalny z wariantem `pretrained` z ablacji.

Augmentacja SMILES w fine-tuningu (`training.finetune.augment_smiles`, **domyślnie wyłączona**: ablacja nie wykazała efektu na exact; wariant `augment` w ablacji pozwala ją porównać): `train_utils.AugmentedDataset` przy każdym pobraniu przykładu losuje notację SMILES
warheadu i E3 (target i tokeny sterujące bez zmian; za długi wariant wraca do kanonicznego); batchowanie po długości używa długości kanonicznych.

Uruchomienie (z korzenia): `python -m protac_link.training.pretrain`, potem `...finetune`. Parametry: `config.yaml → training`
(`pretraining`, `finetune`, `models`). Fine-tuning: `finetune.learning_rates` to lista, każdy LR jest osobnym przebiegiem.

## Metryki generacji (`generation.py`)

`valid` – poprawny SMILES z dwoma `*`; `len_ok`, `type_ok`, `span_ok` – zgodność z `[L_n]`, `[LINK_x]` i `[SPAN_n]` z wejścia (`span_ok`: liczba wiązań
między punktami `*` równa wartości tokenu); `assemble_ok` – linker da
się wstawić między warhead i E3 do poprawnej cząsteczki; `all_ok` – wszystko naraz; `exact` – identyczny z linkerem z bazy
(bez stereochemii); `novel` – nie ma go w train; `unique` – różnorodność próbek; `top-k` – trafienie w k wynikach beam search.

To samo wejście (warhead + E3) bywa w danych z kilkoma różnymi linkerami (ok. połowa wierszy testu), więc `exact` ma sufit poniżej 100%:
`exact_ceiling` – jaki odsetek wierszy testu da się w ogóle trafić jednym linkerem (najlepszy możliwy wynik `exact`); `exact_any` – trafienie
w którykolwiek znany linker dla tej pary; `top5_any` – to samo dla beam search. Porównuj `exact` z `exact_ceiling`, nie ze 100%.
Jakość chemiczna (`common/props.py`, dla ważnych linkerów; `ref_*` = to samo dla linkerów z bazy, punkt odniesienia): `sa_mean` – SA score (1 = łatwy,
10 = trudny), `rot_ratio_mean` – udział wiązań rotowalnych, `hbd_mean` – donory wodoru, `pains` – % linkerów z motywem PAINS. Są w `summary.md` fine-tuningu i w ablacji.
Walidacja i test do generacji (`VAL_GEN_SAMPLES`, `TEST_GEN_SAMPLES`) to losowa próbka ze stałym ziarnem (pliki są ułożone wg baz, więc
pierwsze N wierszy byłoby wycinkiem jednej bazy).

## Harmonogram LR w fine-tuningu

Reguła `val_loss` (early stopping) używa stałego LR z rozgrzewką (`LR_SCHEDULER_EARLY_STOP = "constant_with_warmup"`), bo cosine zakłada znaną liczbę
kroków, a early stopping ją skraca. Reguła `fixed` (stała liczba epok) używa `cosine` (`LR_SCHEDULER`). Wyniki obu reguł różnią się więc
nie tylko liczbą epok, ale i harmonogramem LR - nie traktuj ich jako czystego porównania jednej zmiennej.

## Zbiór eval w pretrainingu

Plik `pretraining_dataset.csv` jest uporządkowany cząsteczkami (wiersze jednej cząsteczki - różne cięcia i warianty SMILES - leżą obok siebie).
Losowanie pojedynczych wierszy do eval dawałoby te same cząsteczki co w train i zaniżony loss. `split_by_molecule` (`train_utils.py`)
bierze więc do eval losowe spójne bloki wierszy, a z train usuwa pas `max_combos_per_molecule x (1 + num_augmentations + dodatkowe warianty z wag typów)` wierszy wokół
każdego bloku. Dotyczy `pretrain.py`. Założenie: plik nie był tasowany po `data_prep.py`. Nie wykrywa to tej samej
cząsteczki wpisanej w ChEMBL dwa razy w odległych miejscach pliku (np. różne stereoizomery).

## Pliki i katalogi tworzone w czasie treningu

`pretrained_models/<model>_bpe_checkpoints/` i `finetuned_models*/*/checkpoint-*` to checkpointy pośrednie; po treningu
można je kasować (zajmują najwięcej miejsca). Model końcowy i `tokenizer` leżą w katalogu głównym danego modelu.
