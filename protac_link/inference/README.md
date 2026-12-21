# inference: sprawdzanie modeli po fine-tuningu

Generuje linkery dla wybranych warheadów i ligandów E3 w różnych **scenariuszach tokenów sterujących** (długość, typ, rozpiętość,
**geometria 3D**, **potencja**) i zapisuje wynik wraz z raportem HTML, który **uczy**, jak działa model (mini-wykład na początku),
a potem pokazuje **testy T1-T6** z opisem, wynikiem i wnioskiem oraz szczegóły każdego przypadku. Nie wymaga danych treningowych poza zapisanym
modelem i (dla przypadków testowych) plikiem testowym.

| Plik | Rola |
|---|---|
| `infer.py` | wybór modelu i przypadków, scenariusze tokenów, generacja (greedy + próbkowanie), ocena zgodności, **pomiar geometrii wygenerowanych linkerów** (konformery), test temperatury, zapis `results.json` / `results.csv`; na końcu wywołuje `render` |
| `render.py` | rysowanie: `report.html`, `cases/*.png`, wykresy; działa osobno na zapisanym katalogu wyniku (bez modelu i torcha) |
| `report_sections.py` | treść edukacyjna raportu: mini-wykład, testy T1-T6 z wnioskami liczonymi z wyników, ograniczenia, wykresy testów T4 i T6 |

## Uruchomienie (z korzenia projektu)

```powershell
python -m protac_link.inference.infer                                   # domyślnie: najlepszy model wg summary.csv, 6 przypadków (po jednym na klasę celu), wszystkie testy
python -m protac_link.inference.infer --model bart_bpe_ft_lr1e-05 --n-cases 12 --scenarios auto dlugosc pelne
python -m protac_link.inference.infer --target-class KINASE --scenarios typy dlugosci geometrie
python -m protac_link.inference.infer --warhead "<SMILES z *>" --e3 "<SMILES z *>" --e3-class CRBN --length 9 --link-type PEG --dist 8 --name moj_przypadek
python -m protac_link.inference.infer --no-temp-test --geom-procs 4     # bez testu temperatury, mniej procesów do konformerów
python -m protac_link.inference.render                                  # przerysuj ostatni wynik (bez modelu)
```

Pełny domyślny przebieg (6 przypadków, ok. 20 scenariuszy na przypadek, pula 50, test temperatury) trwa ok. 1,5 minuty na GPU. Ustawienia domyślne są na górze `infer.py`
(`MODEL`, `N_CASES`, `SCENARIOS`, `SAMPLES`, `CANDIDATES` = pula do rankingu, `SA_MAX`, `RANK_TOP`, `TEMPERATURE` (domyślnie 1,3, top-p 0,95: wybrane testem `analysis/novelty_sweep`, daje ok. 2,6x więcej użytecznych nowych linkerów niż T=1,0 za ok. 3 pp sensowności; przy wyższej T ranking po częstości w puli traci znaczenie, bo powtórzeń prawie nie ma), `TOP_P`, `SEED`, `GEOM_PROCS`, `TEMPS`...),
a parametry wywołania nadpisują je (`--help` pokazuje wszystkie).

## Co model zna: wykrywanie tokenów

`infer.py` sprawdza, jakie tokeny zna wczytany model (`model_capabilities`): potencja i klasy E3 / celu według `data.finetune_conditioning` w `config.yaml`,
a tokeny geometrii dodatkowo tylko wtedy, gdy słownik modelu ma na nie miejsce (model sprzed ich dodania ma słownik 5000, nowy 5025). Scenariusze, których tokenów model
nie zna, są **pomijane z komunikatem** (i wpisem w `results.json: meta.skipped_scenarios`), a w raporcie jest ich lista. `config.yaml` opisuje aktualne ustawienia,
więc dla starszego modelu trzeba ustawić te flagi tak, jak przy jego treningu.

## Scenariusze

| Nazwa | Tokeny na wejściu |
|---|---|
| `auto` | wszystko neutralne (`[L_AUTO] [LINK_AUTO] [SPAN_AUTO] ...`): model sam wybiera; to tryb AUTO z oceny |
| `dlugosc`, `dlugosc_typ` | tylko `[L_n]` / `[L_n]` + `[LINK_x]` z przypadku |
| `rozpietosc`, `rozpietosc+N` / `rozpietosc-N` | tylko `[SPAN_n]` (prawdziwa albo przesunięta o N wiązań); grupa `rozpietosci` = ±2; własny przypadek: `--span` |
| `typ_<X>` | wymuszony typ linkera `PEG`/`ALKYL`/`CYCLIC`/`LINEAR` (reszta prawdziwa) |
| `dlugosc+N`, `dlugosc-N` | długość z przypadku zmieniona o N atomów |
| `pelne` | wszystkie tokeny prawdziwe, także potencja i geometria (ORACLE: górna granica) |
| `odleglosc`, `odleglosc+N` / `odleglosc-N` | tylko `[DIST_n]`: prawdziwa odległość końców z bazy albo przesunięta o N Å (parzyste); grupa `odleglosci` = -4, 0, +4 |
| `dist_<n>` | tylko `[DIST_n]` o zadanej wartości (4, 6, ..., 18), także dla przypadku własnego |
| `kat_<1..4>`, `ksztalt_<ROD/MID/COMPACT>` | tylko `[ANG_x]` albo `[SHAPE_x]`; grupy `katy` (1, 4), `ksztalty` (ROD, COMPACT) |
| `geometria` | prawdziwa odległość + kąt + kształt z bazy, bez długości, typu i rozpiętości; grupa `geometrie` = wszystkie scenariusze geometrii |
| `potencja_<X>` (HIGH, MED, LOW) | bez wskazówek o linkerze, ale z żądaną potencją `[POTENCY_X]` (DC50 ≤ 10 nM, 10-100 nM, > 100 nM); grupa `potencje` |
| `cel_<X>`, `e3_<X>` | podmieniona klasa celu lub ligazy; tylko dla modeli uczonych z tymi tokenami (domyślnie wyłączone) |
| grupy `typy`, `dlugosci`, `rozpietosci`, `odleglosci`, `katy`, `ksztalty`, `geometrie`, `potencje`, `cele`, `e3` | zestaw scenariuszy naraz; zamiana na klasę, którą przypadek już ma, jest pomijana |

Domyślnie: `auto`, `dlugosc_typ`, `rozpietosc`, `pelne`, `typy`, `dlugosci`, `odleglosci`, `katy`, `ksztalty`, `geometria`, `potencje`. Scenariusze podajesz po spacji
(`--scenarios auto pelne geometrie`). Scenariusze geometrii (`odleglosc*`, `geometria`) wymagają prawdziwej geometrii linkera z bazy, więc dla przypadku własnego trzeba
podać `--dist` (oraz `--ang`, `--shape`); `dist_<n>`, `kat_*`, `ksztalt_*` i `potencja_*` działają bez odniesienia do bazy.

## Pomiar geometrii wyników

Dla każdego pokazanego linkera i dla **całej puli kandydatów** liczymy prawdziwą geometrię z konformerów samego linkera (`data/linker_geometry.py`, ta sama metoda co przy
budowie tokenów: 20 konformerów ETKDG, mediana odległości końców, klasa kąta i kształtu) i porównujemy z żądaniem z tokenów. Cache `DATASETS/linker_geometry.csv` jest tylko
czytany (`lookup_geometry`), brakujące linkery liczone są w pamięci. Wynik: znaczki „odległość = [DIST_n]” / „kąt” / „kształt” przy kartach, a na poziomie scenariusza `pool_geom`:
odsetek puli w żądanej klasie **z żądaniem i bez** (linia bazowa = pula scenariusza `auto` dla tego samego przypadku). Sam odsetek trafień nic nie mówi, bo część linkerów trafi
w przedział przypadkiem; liczy się różnica względem linii bazowej.

## Poziomy nowości

Samo „linkera nie ma w train” to miara łagodna: „nowy” linker bywa drobnym wariantem znanego (np. o kilka grup CH2 dłuższym) albo jest znany z pretreningu. `analysis/novelty_reference.py`
(`NoveltyReference`) dodaje dwa ostrzejsze poziomy, liczone dla linkerów spoza train (w `results.json` pole `strict` przy linkerach i w `pool_items`):

| poziom | definicja |
|---|---|
| nowy | nie ma go w train fine-tuningu |
| ściśle nowy | nie ma go też w val, test ani w pretreningu (ChEMBL); obecność w test to trafienie w prawdziwy linker, nie nowość |
| daleko | ściśle nowy i Tanimoto (Morgan r=2) do najbliższego linkera z train < 0,7 (`FAR_SIM`) |

Lista linkerów z pretreningu (ok. 1 mln, po kanonizacji) jest budowana raz (kilka minut) i zapisywana obok pliku pretreningu jako `<pretrain_data>_linkers_canon.txt`; bez pliku pretreningu
odniesienie działa bez tego poziomu. Odcisk Morgana nie odróżnia długości łańcuchów alkilowych (homologi mają Tanimoto bliskie 1), więc „daleko” jest miarą ostrożną i zaniża różnicę
dla homologów. Wyłączenie: `--no-strict-novelty`. Tę samą miarę liczy ocena w `training/finetune.py` (ustawienie `NOVELTY_STRICT`, klucze `test_nov_<tryb>_new / _far / _queries_far / _far_share / _in_pre`,
sekcja 1e raportu).

## Test temperatury

`temperature_test` w `results.json`: dla scenariusza `auto` losujemy `--temp-samples` (50) linkerów w temperaturach z `TEMPS` (0,7; 1,0; 1,3) oraz 10 propozycji beam search i liczymy odsetek
sensownych, liczbę **różnych** sensownych i **nowych** (spoza train) linkerów na zapytanie. To ten sam pomiar co sekcja 1e w raporcie `finetune.py`, tu na przypadkach z raportu.
„Sensowny” = poprawny SMILES, składalny, długość i SA w zakresie linkerów z train (`honest_generation.Plausibility`); to filtr na oczywiste śmieci, a nie dowód skuteczności.

## Co jest w raporcie

`report.html` (samodzielny plik, obrazy wbudowane) ma pasek nawigacji i pięć części:

1. **Mini-wykład**: zadanie (PROTAC, warhead, linker, ligand E3), wejście i wyjście modelu z prawdziwym przykładem z przebiegu, tabela tokenów (co opisują, skąd w danych, czy ten model je zna),
   dwa etapy treningu (pretraining, fine-tuning, dane i dropout tokenów), tryby AUTO i ORACLE, sposoby generowania (greedy, beam, próbkowanie, pula, filtr), wyniki modelu z pełnej oceny na zbiorze
   testowym (z `results/<model>.json`), lista zmian w projekcie.
2. **Testy**: stały układ pytanie → metoda → oczekiwanie → wynik → wniosek (wnioski liczone z danych według stałych progów, `effect_text`):
   T1 bez wskazówek (AUTO), T2 długość/typ/rozpiętość, T3 ORACLE, T4 geometria 3D (wykres `geometry_test.png` i tabela z linią bazową), T5 potencja, T6 nowość i temperatura (`temperature_test.png`).
   Pod testami zbiorcze podsumowanie scenariuszy topologii (`scenario_summary.png`) i tabela wszystkich scenariuszy.
3. **Przypadki**: dla każdego wejście (warhead, ligand E3, linker i PROTAC z bazy), tabela scenariuszy i szczegóły: tokeny z objaśnieniem, wynik greedy ze zmierzoną geometrią, geometria puli, a dla kluczowych
   scenariuszy (`CORE` w `report_sections.py`) także ranking po filtrze i rozwijana lista próbek.
4. **Ograniczenia**: czego raport nie pokazuje (mało przypadków, nowość ≠ jakość, kopiowanie biblioteki, przybliżona geometria, potencja nie steruje, jedno ziarno).
5. **Słownik** znaczków i filtra jakości.

`cases/<id>.png` to ten sam przypadek jako jeden rysunek (wejście, a pod nim wyniki kluczowych scenariuszy z tokenami, opisem, zmierzoną geometrią i werdyktem).
Zielony tytuł = wynik spełnia podane warunki, czerwony = nie. Przy 6 przypadkach plik HTML ma ok. 13 MB (rysunki SVG cząsteczek); ranking w HTML pokazuje 4 pozycje (`RANK_SHOW`), pełny jest w `results.json`.

## Filtr i ranking kandydatów

Model generuje różne linkery przy każdym losowaniu, a nie każdy nadaje się do użycia. Dla każdego scenariusza losujemy pulę `CANDIDATES`
(domyślnie 50: 1 zachłanny + próbkowane; ustawienie sprawdzone w `analysis/generation_compare.py`) i zostawiamy tylko te linkery, które:

1. spełniają warunki z tokenów (`all_ok`: poprawny SMILES, da się wstawić między warhead i E3, zgodność z `[L_n]`, `[LINK_x]`, `[SPAN_n]` tam, gdzie podano),
2. **nie mają wzorca PAINS dotykającego atomów linkera** (`props.pains_touches`; PAINS leżący w samym warheadzie lub ligandzie E3 nie jest winą linkera),
3. mają SA score ≤ `SA_MAX` (domyślnie 4.0; typowe linkery PROTAC mają ok. 2).

Unikalne linkery sortujemy: najpierw wg częstości w puli, potem wg rosnącego SA; pokazujemy `RANK_TOP` (10) najlepszych. Filtr niczego nie zmienia w modelu ani w statystykach
greedy i próbek. Gdy dla scenariusza nic nie przechodzi (np. sprzeczne warunki), ranking jest pusty, a raport to mówi. Ustawienia z CLI: `--candidates N` (1 = bez rankingu), `--sa-max X`, `--rank-top K`.

## Pliki wynikowe (`inference_runs/<model>_<data>/`)

`results.json` (meta z opisem modelu i danych, przypadki, scenariusze, pule kandydatów `pool_items`, geometria `geom` i `pool_geom`, `temperature_test`), `results.csv` (jeden wiersz = jeden linker, z kolumnami
`geom_dist_A`, `dist_ok`, `ang_ok`, `shape_ok`), `scenario_summary.csv/.png`, `geometry_test.png`, `temperature_test.png`, `cases/*.png`, `report.html`.
