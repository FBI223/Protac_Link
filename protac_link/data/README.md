# data: przygotowanie danych

Zamienia surowe bazy i ChEMBL na pliki, na których uczą się modele. Kolejność uruchamiania:

| # | Skrypt (`python -m protac_link.data.<nazwa>`) | Wejście | Wyjście |
|---|---|---|---|
| 1 | `convert_databases` (tylko Linux/WSL; opcje `--limit N`, `--procs N`, `--only <baza>`) | `DATASETS/PROTAC_DB`, `PROTACPEDIA`, `TPDDB`, `TACK`, `PROTAC_PATENTDB` | `DATASETS/unified/<baza>.csv` + raport pokrycia (`--only patents` przelicza tylko patenty, resztę zostawia) |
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
  z limitem czasu na cząsteczkę (SIGALRM, dlatego Linux). Przenosi też **aktywność degradacji** do `unified/*.csv`: kolumny `dc50_nm` (nM), `dc50_op` (`=` pomiar, `>` / `<` wartość graniczna,
  np. `>1000` = nieaktywny) i `dmax_pct` (0-100). Źródła: PROTAC-DB (`DC50 (nM)`, `Dmax (%)`), PROTACpedia (`Dc50`, `Dmax`, z jednostkami nM/uM) i TACK (wiersze `Value_Type` DC50 / Dmax z operatorem);
  TPDDB podaje tylko kategorie (`+++`), więc go pomijamy, a patenty nie mają DC50. Wartości w stylu `2/8` (kilka linii komórkowych) dają średnią geometryczną, a zakresy (`5-10`), `N.D.` i mieszanki
  pomiarów z wartościami granicznymi są pomijane jako niejednoznaczne; kilka pomiarów tego samego PROTAC-a i celu → jedna wartość (`aggregate_activity`). Zmierzone (po deduplikacji): DC50 ma 22% wierszy PROTAC-DB,
  28% PROTACpedii i 84% TACK. DC50 zależy od linii komórkowej, czasu i metody, więc to dane niejednorodne (nie porównuj wprost różnych źródeł).
- `data_prep.py` – pretraining (wykluczanie PROTAC-ów z ChEMBL wg `data.exclude` w config.yaml, domyślnie `like`: `exact` = cząsteczki identyczne z PROTAC-ami z baz, `like` = exact + cząsteczki z motywem ligandu E3 i >= 40 atomów, `none` = bez wykluczania; flaga `--exclude` ma pierwszeństwo): każdą cząsteczkę ChEMBL tnie w 2 miejscach na `kotwica1 – linker – kotwica2`; wejście ma losowe
  warianty SMILES kotwic (augmentacja), cel jest zawsze kanoniczny; długość linkera 4–30; dropout tokenów: w `data.token_dropout_all` (0,25) wierszy WSZYSTKIE tokeny są neutralne naraz (`[L_AUTO] [LINK_AUTO] [SPAN_AUTO]`), a w pozostałych każdy token osobno z `data.token_dropout` (0,1) (zmiana wymaga ponownego `data_prep` i pretreningu; nie jest potrzebna, żeby tryb AUTO działał, bo uczy go fine-tuning); wagi typów linkera (`data.linker_type_weights`): typ z wagą >1 dostaje dodatkowe warianty wejścia (więcej wierszy), z wagą <1 część cięć jest losowo odrzucana.
- `linker_geometry.py` – geometria 3D linkera z konformerów **samego linkera** (RDKit ETKDGv3, do 20 konformerów, `*` zamienione na atom C, żeby końce stały
  tam, gdzie będą pierwsze atomy kotwic). Dla każdego unikalnego linkera liczy: `dist_med/min/max` (Å między końcami), `ang_med` (kąt między kierunkami wyjścia
  z linkera) i `npr1/npr2` (momenty bezwładności, czyli wydłużenie). Wynik jest w pliku podręcznym `DATASETS/linker_geometry.csv` (`data.linker_geometry.cache`),
  a kolejne uruchomienia liczą tylko brakujące linkery (3445 linkerów z baz: kilka minut, wszystkie z konformerami). Z tego powstają trzy klasy, które
  `prepare_finetune_data` dopisuje do plików jako kolumny `dist_class` (przedziały co 2 Å), `ang_class` (1-4) i `shape_class` (ROD/MID/COMPACT).
  Progi kąta i kształtu to kwartyle tego rozkładu (`ANG_EDGES`, `SHAPE_EDGES` w `common/protac_format.py`): stałe progi dawały prawie jedną klasę, bo kąt
  na końcach elastycznego linkera ma medianę ok. 105°, a NPR1 ok. 0,11. To geometria linkera, a nie PROTAC-a w kompleksie trójskładnikowym, i liczy się ze złotego
  linkera, więc to podpowiedź jak `[L_n]` (w inferencji trzeba ją podać albo zostawić neutralną). Uruchomienie samodzielne: `python -m protac_link.data.linker_geometry`.
- `pretrain_geometry.py` – **WYŁĄCZONE (`data.pretrain_geometry.enabled: false`), pretraining zostaje bez konformerów; bez flagi lub `--force` skrypt odmawia uruchomienia.**
  Opcja na przyszłość: dopisuje tokeny geometrii linkera do pliku pretrainingu (wynik `data_prep.py`), żeby model uczył się ich na milionach przykładów ChEMBL, a nie dopiero
  w fine-tuningu. Szacunek: ok. 1,5-2 godziny liczenia dla ok. 985 tys. linkerów (zmierzone ok. 155 linkerów na sekundę na 30 procesach; mediana jednego linkera to 0,06 s, średnia 0,1 s),
  a plik cache `linker_geometry.csv` zawiera już ok. 50 tys. z nich. Pierwsze uruchomienie pokazało ok. 45 linkerów na sekundę (szacunek 6 h): winne były wiszące linkery
  (ok. 0,13%, bicykliczne cukry ze stereocentrami), przy których RDKit siedział w kodzie C++ minutami i blokował rdzeń, bo limit SIGALRM tam nie działa; teraz jest limit RDKit
  `EMBED_TIMEOUT_S` = 3 s na linker, a po jego przekroczeniu (przy < 3 konformerach) linker dostaje tokeny neutralne. Zbiera ok. 985 tys. unikalnych linkerów (15,1 mln wierszy to głównie warianty SMILES kotwic), liczy ich geometrię (partiami, plik podręczny zapisywany po każdej partii,
  więc przerwanie nie traci pracy) i przepisuje plik **w tej samej kolejności** (`pretrain.py` dzieli dane na bloki całych cząsteczek) do OSOBNEGO pliku
  `data.pretrain_geometry.output_file`; oryginał zostaje. Dropout jak w `data_prep`: gdy `[L_n] [LINK_x] [SPAN_n]` są wszystkie neutralne, neutralna jest też geometria,
  poza tym każdy token osobno z `data.token_dropout`. Żeby `pretrain.py` go użył, ustaw `data.pretrain_geometry.enabled: true`
  (`common/config.py: pretrain_path`); wtedy `pretrain.py` rozszerza słownik o 25 tokenów na końcu (tokenizera nie trzeba przebudowywać, ale pretraining trzeba powtórzyć).
  Próba: `python -m protac_link.data.pretrain_geometry --force --limit 50000 --output /tmp/g.csv --cache /tmp/c.csv`. Uwaga: progi klas kąta i kształtu to kwartyle
  linkerów PROTAC, a linkery z ChEMBL są krótsze i bardziej zbite, więc w pretrainingu klasy będą nierówno obsadzone (w próbie 20 tys. pierwszych wierszy `[SHAPE_COMPACT]` ma 86%);
  znaczenie tokenu zostaje takie samo, a histogram wypisuje skrypt na końcu kroku 2.
- `prepare_finetune_data.py` – łączy bazy, deduplikuje, dodaje tokeny sterujące (rzadkie kategorie < `min_token_count` łączy w
  `OTHER`/`AUTO`) i dzieli dane strategią z `config.yaml` (`pair`, `linker`, `warhead`, `warhead_scaffold`, `target`, `e3`,
  `random`); przenosi kolumny `dc50_nm`, `dc50_op`, `dmax_pct` do plików fine-tuningu (dubel PROTAC-a z innej bazy uzupełnia brakujące pomiary; po dedupe DC50 ma 17% z 25,8 tys. PROTAC-ów z baz,
  w tym 3,4 tys. pomiarów dokładnych) oraz kolumnę `potency` (kubełek DC50: `HIGH` ≤ 10 nM, `MED` 10-100 nM, `LOW` > 100 nM, `UNK` = brak pomiaru; wartość graniczna daje kubełek tylko wtedy, gdy
  rozstrzyga go jednoznacznie, np. `<5` = HIGH, `>500` = LOW, a `<50` to UNK). Z niej powstaje token `[POTENCY_x]` w wejściu (`data.finetune_conditioning.use_potency_token`, domyślnie włączony;
  dropout zamienia go na `[POTENCY_UNK]` tak jak inne tokeny; val i test mają prawdziwy kubełek, a ocena AUTO neutralizuje go). Zmierzone na zbiorze z patentami: train UNK 39,7 tys., HIGH 1,6 tys., MED 1,0 tys.,
  LOW 0,9 tys.; test UNK 2,2 tys., HIGH 72, MED 106, LOW 216. Wiersze z patentów zawsze mają UNK; wypisuje raport przecieków między train, val i test, także po **podobieństwie warheadów** (Tanimoto >= 0,5 i 0,7; `analysis/honest_eval.py`)
  i udział linkerów spoza train. Tokeny w wejściu: `[L_n] [LINK_x] [SPAN_n]` zawsze; `[E3_x]` i `[TGT_x]` tylko po włączeniu
  `data.finetune_conditioning.use_e3_token` / `use_target_token` (domyślnie wyłączone: ablacja nie wykazała ich wpływu, a pretraining ich nie zna, więc
  usunięcie nie wymaga nowego pretreningu ani tokenizera). Dropout tokenów w train: `token_dropout_all` (wszystkie tokeny neutralne naraz, domyślnie 0,25) i
  `token_dropout` (każdy token osobno, 0,1); val i test mają pełne tokeny. Samo niezależne losowanie dawało wejście bez żadnej wskazówki w ok. 0,1% przykładów.
- **Tokeny geometrii linkera** (`[DIST_n]`, `[ANG_x]`, `[SHAPE_x]`): kolumny z geometrią są w plikach fine-tuningu ZAWSZE, ale w wejściu modelu pojawiają się tylko po
  włączeniu `data.finetune_conditioning.use_dist_token` / `use_angle_token` / `use_shape_token` (domyślnie wyłączone: najpierw sprawdź je ablacją, warianty `plus_*`).
  Dropout w train zamienia je na `[DIST_AUTO]` itd. tak jak inne tokeny; ocena AUTO neutralizuje je w val i test. Tokenów nie było w słowniku, więc są dopisywane
  na jego końcu (`train_utils.load_tokenizer`), a fine-tuning rozszerza embeddingi pretrenowanego modelu (`load_pretrained`); nowy pretraining nie jest potrzebny.
- **Patenty w fine-tuningu** (`data.patents` w `config.yaml`, `add_patent_rows` w `prepare_finetune_data.py`). `convert_databases --only patents` rozkłada związki z `PROTAC_PATENTDB`
  (sole i rozpuszczalniki obcinane do największego fragmentu; nazwy celów z patentów dopasowane do UniProt przez nazwy celów z baz; linker musi być w bibliotece PROTAC-DB, więc patenty
  nie dodają nowych linkerów, tylko nowe pary warhead+E3 i nowe cele). Potem `prepare_finetune_data` dopisuje je **wyłącznie do train, po ustaleniu splitu na bazach**, więc val i test
  są dokładnie takie same jak bez patentów (sprawdzone na plikach). Wiersz patentowy odpada, gdy: nie ma celu dopasowanego do UniProt (`require_target`), jego cel jest w grupie celów
  val/test (grupy liczone na sumie baz i patentów), jego warhead ma Tanimoto >= `max_sim_to_eval` (0,7) do warheadu z val/test, jest duplikatem PROTAC-a z baz albo przekracza `max_per_pair`
  (10) wierszy dla tej samej pary warhead+E3. Zmierzone: z 63 tys. wierszy patentów rozkłada się 50 tys. (89%), po deduplikacji z bazami 41 tys., z celem dopasowanym do UniProt 34,6 tys.,
  spoza celów val/test 24,3 tys., po filtrze podobieństwa 23,4 tys., po limicie pary **22,5 tys. wierszy dopisanych do train** (275 patentów, 64 cele): train rośnie z 20,7 do 43,2 tys. (patenty to ok. 52%),
  a val i test zostają bez zmian. Skutki uboczne: odsetek linkerów testu obecnych w train rośnie z 83% do 86% (patenty używają tej samej biblioteki linkerów), a przeciek po podobieństwie warheadów
  zostaje na poziomie sprzed patentów (15% testu z Tanimoto >= 0,7). Patenty to serie SAR, więc model może się dopasować do ich domeny, i tak się stało: porównanie z patentami i bez (te same val i test, 2 ziarna, sparowany bootstrap po przykładach testu) dało
  z patentami AUTO exact 3,33% wobec 4,72% bez (-1,4 pp, CI [-2,1; -0,7]), top-5 9,8% wobec 11,9% (-2,2 pp), udział nowych linkerów w propozycjach 3,7% wobec 7,6%, ale ORACLE exact 37,3% wobec 33,4% (+3,9 pp).
  Dlatego **domyślnie patenty są wyłączone** (`data.patents.enabled: false`); włącz je, jeśli ważniejszy jest tryb z podpowiedziami. Porównanie można powtórzyć z innym plikiem konfiguracji
  (zmienna środowiskowa `PROTAC_CONFIG` wskazuje alternatywny config, ścieżki w nim są nadal względem korzenia projektu). Patentów NIE dodajemy do pretreningu: analogi testowych warheadów podałyby odpowiedź.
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
