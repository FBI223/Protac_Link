# Protac_Link: generowanie linkerów PROTAC modelami sekwencja-do-sekwencji

Projekt uczy model **BART** generować **linker PROTAC** (łącznik między ligandem białka docelowego, czyli
*warheadem*, a ligandem ligazy E3) na podstawie dwóch kotwic i prostych parametrów sterujących: długości, typu linkera,
(opcjonalnie) klasy ligazy E3 i klasy celu białkowego. W aktualnej konfiguracji sterują długość, typ i rozpiętość linkera;
tokeny E3 i celu są domyślnie wyłączone (ablacja nie wykazała ich wpływu).

Uczenie ma dwa etapy, a oba używają **jednego tokenizera BPE**:

1. **Pretraining na ChEMBL (ogólna chemia).** Z ok. 2,9 mln cząsteczek wycinamy losowo fragment środkowy (linker) i dwie
   kotwice po bokach. Model uczy się zadania „dla dwóch kotwic i opcjonalnie długości oraz typu linkera zwróć linker".
   Pretraining nie zna PROTAC-ów: nie ma w nim ligazy E3 ani celu białkowego.
2. **Fine-tuning na bazach PROTAC** (PROTAC-DB, PROTACPEDIA, TPDDB, TACK). Każdy PROTAC rozkładamy na warhead, ligand E3 i
   linker, dodajemy tokeny sterujące i uczymy ten sam model na wejściu `warhead <SEP> E3`.

## Struktura projektu

```
Protac_Link/
├── README.md, config.yaml     opis i JEDYNE źródło parametrów (ścieżki, modele, hiperparametry)
├── run_pipeline.py            uruchamia etapy przygotowania danych jednym poleceniem
├── protac_link/               CAŁY KOD (pakiet Pythona; każdy podfolder ma własny README.md)
│   ├── common/                config, RDKit, format wejścia i reguły tokenów
│   ├── data/                  bazy PROTAC i ChEMBL -> dane do pretrainingu i fine-tuningu
│   ├── tokenization/          budowa tokenizera BPE i jego diagnostyka
│   ├── training/              model, pretraining, fine-tuning, generacja i ocena
│   ├── inference/             inferencja modeli po fine-tuningu (warhead, E3, tokeny) + raport HTML z cząsteczkami
│   ├── visualization/         wykresy kolejnych etapów pipeline'u i rysowanie cząsteczek (kolory ról)
│   └── analysis/              ablacja, uczciwa ewaluacja (honest_eval), wykresy ablacji, porównanie rozkładów, benchmark kroku
├── DATASETS/                  dane (surowe bazy, unified/, pliki pretrainingu i fine-tuningu; stats/ = statystyki i wykresy)
├── tokenizer_bpe/             zapisany tokenizer (UWAGA: modele są z nim związane)
├── pretrained_models/         modele po pretreningu: <model>_bpe_pretrained/
├── finetuned_models_target/   modele i wyniki fine-tuningu dla splitu `target` (summary.md, results/)
├── ablation_runs_target[_TAG]/ wyniki ablacji (results/*.json, per_example/*.npz); TAG z `RUN_TAG` w ablation.py
├── inference_runs/            wyniki inferencji: <nazwa>/results.json, report.html, cases/*.png
├── docs/ideas/                luźne notatki z pomysłami na rozwój
└── EXPLORE/                   osobny, wcześniejszy eksperyment (własny kod, dane i README); nie jest częścią pipeline'u
```

## Jak uruchomić

Wszystkie polecenia z **korzenia projektu**. Środowisko: Python z RDKit, PyTorch, transformers, datasets, pandas, pyyaml,
tqdm, openpyxl, pyarrow (u autora: WSL + conda `protac_link`). Konwersja baz (`convert_databases`) wymaga Linuxa/WSL.

```powershell
python run_pipeline.py                                  # dane: bazy -> unified/, tokenizer, diagnostyka (bez cięcia ChEMBL)
python -m protac_link.data.data_prep                    # cięcie ChEMBL -> pretraining_dataset.csv (ok. 20 min), raz; domyślnie bez PROTAC-ów z baz (config: data.exclude; flaga --exclude none wyłącza)
python -m protac_link.data.prepare_finetune_data        # łączenie baz, tokeny, split train/val/test (strategia z config.yaml), raport przecieków
python -m protac_link.tokenization.build_tokenizers     # tokenizer BPE (po data_prep i prepare_finetune_data)
python -m protac_link.training.pretrain                 # pełny pretraining modelu z training.models
python -m protac_link.training.finetune                 # fine-tuning + ocena generacji + summary.md
python -m protac_link.analysis.ablation                 # ablacja (co daje pretraining, tokeny, dropout)
python -m protac_link.analysis.ablation_plots           # wykresy z wyników ablacji

# statystyki, wykresy i inferencja
python -m protac_link.data.dataset_stats                # statystyki datasetów -> DATASETS/stats/stats_report.md + CSV
python -m protac_link.data.protac_w_pretrainingu        # ile PROTAC-ów z fine-tuningu jest w ChEMBL/pretreningu (kontrola wycieku)
python -m protac_link.data.linker_stats                 # rozkład typów i długości linkerów (diagnostyka reguł tokenów)
python -m protac_link.tokenization.check_tokens         # diagnostyka tokenizera (pokrycie, <unk>, długości w tokenach)
python -m protac_link.analysis.compare_distributions    # pretraining vs PROTAC: długość i typ linkera (odległość TV)
python -m protac_link.analysis.benchmark_step           # diagnostyka wolnego treningu (GPU, dataloader, krok modelu)
python -m protac_link.visualization.make_all            # wszystkie wykresy etapów (dane, tokenizer, trening, ablacja)
python -m protac_link.inference.infer                   # inferencja modelu po fine-tuningu + raport HTML (opcje: --help)
```

W PyCharm skrypty z sekcją `USTAWIENIA` (`pretrain`, `finetune`, `ablation`, `ablation_plots`) uruchamiasz przyciskiem Run;
USTAWIENIA tylko sterują uruchomieniem (tryb, filtry, zapis); wszystkie parametry uczenia (LR, epoki, batch, patience) i danych są w `config.yaml`. Skrypty znajdują pliki względem korzenia projektu, więc katalog roboczy nie ma znaczenia.

Kolejność zależności: `convert_databases` → `data_prep` (potrzebuje `unified/`) → `prepare_finetune_data` →
`build_tokenizers` (potrzebuje pretrainingu i train) → `pretrain` → `finetune` → `ablation`.

## Statystyki, wizualizacje i inferencja

- **Statystyki datasetów** (`data/dataset_stats.py`): liczby rekordów i pokrycie baz, nakładanie się baz, rozmiary i skład splitów,
  przecieki między train, val i test, kategorie tokenów, rozkład długości i typów linkera oraz porównanie z pretrainingiem
  (odległość TV). Wynik: `DATASETS/stats/stats_report.md` i CSV.
- **Wykresy etapów** (`visualization/`): `dataset_plots` (dane), `tokenizer_plots` (tokenizacja), `training_plots` (fine-tuning),
  a ablację rysuje `analysis/ablation_plots`. `make_all` odpala je wszystkie; brak danych jednego etapu nie
  przerywa reszty. Wykresy trafiają do podfolderów `figures/` przy danych, które opisują.
- **Inferencja** (`inference/infer.py`): dla wybranych przypadków testowych (warhead + E3, różne cele) generuje linkery w
  scenariuszach tokenów (`auto`, tylko długość, długość + typ, pełne, inny typ, długość ±N, inna klasa celu lub E3). Wynik:
  `inference_runs/<nazwa>/` z `results.json`/`results.csv` oraz `report.html`: wejście i wyjście jako cząsteczki z podpisami
  **warhead / linker / ligand E3** (kolory: niebieski / pomarańczowy / zielony), znaczniki ✓/✗ zgodności z długością, typem
  i możliwością złożenia PROTAC-a. Rysowanie (`inference/render.py`) działa osobno, bez modelu, na zapisanym `results.json`.

## Format danych i tokeny

```
pretraining:  [L_9] [LINK_PEG] [SPAN_6] kotwica1* <SEP> kotwica2*                      ->  *linker*
fine-tuning:  [L_9] [LINK_PEG] [SPAN_6] warhead* <SEP> E3*                              ->  *linker*
opcjonalnie:  [L_9] [LINK_PEG] [SPAN_6] [E3_CRBN] [TGT_KINASE] warhead* <SEP> E3*      (config: data.finetune_conditioning.use_e3_token / use_target_token)
```

| Token | Znaczenie | Gdzie |
|---|---|---|
| `[L_n]`, `[L_AUTO]` | liczba ciężkich atomów linkera bez `*` (4–30); AUTO = dowolna | pretraining i fine-tuning |
| `[LINK_x]` | typ linkera: `PEG`, `ALKYL`, `CYCLIC`, `LINEAR` (AUTO = dowolny) | pretraining i fine-tuning |
| `[SPAN_n]`, `[SPAN_AUTO]` | rozpiętość = liczba wiązań między dwoma punktami przyłączenia `*` (efektywna długość: pierścień skraca drogę, więc linker o tej samej liczbie atomów może mieć inną rozpiętość; maks. 32) | pretraining i fine-tuning |
| `[E3_x]` | klasa ligazy: `CRBN`, `VHL`, `IAP`, `MDM2`, `OTHER`, `ANY` | tylko fine-tuning; domyślnie wyłączony |
| `[TGT_x]` | klasa celu: `KINASE`, `NUCLEAR`, `EPIGENETIC`, `BCL2`, `RAS_TF`, `OTHER`, `ANY` | tylko fine-tuning; domyślnie wyłączony |
| `[POTENCY_x]` | potencja degradacji (kubełek DC50 z baz): `HIGH` (≤ 10 nM), `MED` (10-100 nM), `LOW` (> 100 nM), `UNK` (brak pomiaru albo token neutralny); pomiar ma ok. 17% PROTAC-ów | tylko fine-tuning (`data.finetune_conditioning.use_potency_token`, domyślnie włączony); token był zarezerwowany w tokenizerze, więc bez nowego tokenizera i pretreningu; w ocenie AUTO neutralny |
| `[DIST_n]` | odległość między końcami linkera w Å (mediana po konformerach SAMEGO linkera, przedziały co 2 Å: `[DIST_8]` = 8-10 Å) | tylko fine-tuning (`use_dist_token`, domyślnie wyłączony); dopisany na końcu słownika, bez nowego pretreningu; podpowiedź ze złotego linkera, w ocenie AUTO neutralny |
| `[ANG_x]` | kąt między kierunkami wyjścia z linkera, `1` (zawinięty) ... `4` (końce patrzą od siebie), kwartyle rozkładu linkerów | jak wyżej (`use_angle_token`) |
| `[SHAPE_x]` | wydłużenie linkera z NPR1: `ROD` / `MID` / `COMPACT` | jak wyżej (`use_shape_token`) |

**Dropout tokenów** (zbiór train; val i test mają pełne tokeny): w `data.token_dropout_all` (0,25) przykładów WSZYSTKIE tokeny sterujące są neutralne
naraz (`[L_AUTO] [LINK_AUTO] [SPAN_AUTO]`), a w pozostałych każdy token jest zastępowany osobno z `data.token_dropout` (0,1). Pierwszy mechanizm uczy trybu
bez żadnej wskazówki (AUTO, główny wynik oceny), drugi wejść z częścią wskazówek. Wcześniej było tylko niezależne losowanie 10%, więc wejście bez wskazówek
trafiało się w ok. 0,1% przykładów i tryb AUTO był dla modelu nowością (to był błąd, a nie dowód, że dropout szkodzi).
Zgodność z `[SPAN_n]` mierzy metryka `span_ok` (wchodzi do `all_ok`); ablacja ma wariant `no_span` (ile daje ten token).

**Dwa zabiegi przeciw przeuczeniu i niedopasowaniu pretrainingu do zadania:**
- *Augmentacja SMILES w fine-tuningu* (`training.finetune.augment_smiles`, domyślnie `false`, bo ablacja nie wykazała efektu): w każdej epoce warhead i ligand E3 w wejściu
  mają inną, losową notację SMILES (jak w Link-INVENT); target i walidacja/test zostają kanoniczne. Wariant `augment` w ablacji porównuje ją z bazą bez augmentacji.
- *Wagi typów linkera w pretreningu* (`data.linker_type_weights`, domyślnie PEG 6, ALKYL 2, CYCLIC 0,8, LINEAR 0,3): ChEMBL ma za dużo
  linkerów liniowych i za mało PEG względem PROTAC-ów (odległość TV typów ok. 0,28-0,32). Waga < 1 zostawia tyle cięć, waga > 1 dodaje (waga - 1) zapisów SMILES
  tego samego cięcia (to nie jest dokładny mnożnik: PEG 6 daje ok. 3,5x wierszy). Szacunek TV po ważeniu: ok. 0,09. Efekt sprawdzisz w `compare_distributions`.

**Jakość chemiczna linkerów** (obok poprawności): średnia SA score (niżej = łatwiejsza synteza), odsetek PAINS, udział wiązań rotowalnych,
liczba donorów wodoru; dla każdej metryki jest też wartość referencyjna `ref_*` z linkerów z bazy (`test_sa_mean` vs `test_ref_sa_mean` itd.).
Reguły typu linkera (kolejność ma znaczenie): `PEG` – jednostka `CH2-CH2-O-C` poza pierścieniem; `ALKYL` – co najmniej trzy
kolejne nieobręczowe `CH2`; `CYCLIC` – dowolny pierścień; `LINEAR` – reszta. Wszystko jest w
[protac_link/common/protac_format.py](protac_link/common/protac_format.py).

## Ewaluacja: trzy tryby i uczciwe miary

Samo „exact z podpowiedziami" jest zawyżone: tokeny `[L_n] [LINK_x] [SPAN_n]` pochodzą ze **złotego linkera**, więc model odtwarza linker o znanych
wymiarach, czego w prawdziwym użyciu nie wiesz. Dlatego ablacja (`analysis/ablation.py`, `analysis/honest_eval.py`) oraz główny trening (`training/finetune.py` przez `training/honest_generation.py`) raportują trzy tryby, od najuczciwszego:

| Tryb | Co dostaje model | Rola |
|---|---|---|
| **AUTO** | tokeny neutralne, bez żadnej wskazówki | **główny wynik** (`AUTO exact`, `AUTO top5`, `AUTO exact na nowych`) |
| **PRED** | podpowiedzi przewidziane z warheadu i E3 (las losowy uczony na train) | realistyczne użycie |
| **ORACLE** | podpowiedzi ze złotego linkera | górna granica, nie wynik generatora |

Dodatkowe miary i punkty odniesienia:
- **exact na nowych linkerach** (spoza train, ok. 17% testu): jedyna miara, czy model coś generuje, a nie wybiera ze znanej biblioteki (ok. 83% linkerów testu jest w train);
- **baseline'y bez podpowiedzi:** `baseline_nn` (linker najbardziej podobnej pary warhead+E3 z train) i `baseline_freq_auto` (najczęstszy linker); `baseline_freq` ma podpowiedzi (oracle);
- **przeciek test → train po podobieństwie warheadów** (Tanimoto), raportowany przez `prepare_finetune_data` i na początku `summary.md` ablacji. Split `target`
  nie ma wspólnych celów, ale zmierzono, że ok. 15% testu ma warhead z Tanimoto >= 0,7 w train (analogi tej samej serii), a ok. 31% >= 0,5; identyczny warhead 6%.

Klasyfikator podpowiedzi jest na razie słaby (długość ±1: ok. 29%, typ: 52%, rozpiętość ±1: 31%). Zmierzone: PRED (exact 2,3%) wyszedł gorzej niż AUTO (3,7%),
bo błędne podpowiedzi zawężają model do złej długości; przy takiej trafności lepiej nie podawać podpowiedzi wcale.

**Exact jest miarą surową**, bo ten sam warhead i E3 mają w danych często kilka linkerów (sufit exact ok. 48%). Dlatego w trybie AUTO raportujemy też:
- **top-k** (k = 3, 5, 10, beam search): czy złoty linker jest wśród propozycji, oraz **top-k_any**: czy któraś propozycja to którykolwiek znany linker dla tej pary;
- **podobieństwo Tanimoto do złotego linkera** (odcisk Morgana r=2, ×100): propozycja nr 1 i najlepsza z k propozycji (częściowy kredyt za linker bliski wzorcowi), odsetek „prawie trafień"
  (inny niż wzorzec, ale Tanimoto ≥ 0,7) oraz podobieństwo do najbliższego linkera z train (blisko 100 = model kopiuje bibliotekę zamiast generować nowe linkery);
- **wiarygodność:** linker jest „sensowny", gdy jest poprawny (SMILES z dwoma `*`), składalny między warhead i E3, ma długość w zakresie linkerów z train (percentyle 1-99)
  i SA nie gorsze niż percentyl 99 z train. Raportujemy % sensownych wyników zachłannych, % sensownych wśród propozycji beam search i liczbę **różnych** sensownych propozycji na zapytanie;
- **zgodność rozkładów:** odległość (total variation, 0% = identyczne) rozkładu długości i typu wygenerowanych linkerów od rozkładu linkerów testu, z odniesieniem
  (`ref_*_tv`: tyle różni się rozkład linkerów train od testu).

Te miary nie poprawiają modelu, tylko uczciwiej go oceniają: filtr „sensowny" odrzuca oczywiste śmieci, ale **nie dowodzi działania biologicznego** (brak dockingu i oceny kompleksu trójskładnikowego).
Liczą je `finetune.py` (`summary.md`, sekcje 1a i 1b) i ablacja (tabela 1b); kod w `training/honest_generation.py`.

## Modele i stan

**Trenujemy tylko BART** (`training.models` w `config.yaml`; kod T5 i screening LR usunięto jako nieużywane, LR pretrainingu 3e-4 wybrano wcześniej screeningiem).

**Uwaga: liczby poniżej pochodzą ze starego przebiegu (7.12.2026) i są NIEAKTUALNE.** Od tamtej pory poprawiono: split `target` (grupowanie białek
i wybór układu grup), klasę `BCL2` (BCL6 był w niej błędnie), próbki val/test do generacji (losowe zamiast pierwszych N wierszy), zbiór eval
w pretrainingu (bloki cząsteczek rozłączne z train), harmonogram LR przy early stoppingu, metryki `exact_any`/`exact_ceiling`/`top5_any`
i automatyczny wybór LR w ablacji (z wyników `finetune`), nowy token `[SPAN_n]`, augmentację SMILES, wagi typów linkera i metryki jakości chemicznej. Uprościliśmy też config: jedno `data.exclude` (none/exact/like), jeden `data.token_dropout`,
parametry uczenia tylko w `training.finetune`/`training.pretraining`. Żeby mieć porównywalne i czyste wyniki, powtórz: `data_prep` → `prepare_finetune_data` → `build_tokenizers`
→ `pretrain` → `finetune` → `ablation` (stare katalogi wyników przenieś najpierw w inne miejsce).

- **BART** (6+6 warstw, d_model 512, ok. 47 mln parametrów), trenowany od zera, bf16,
  efektywny batch 512, batchowanie po długości. Przykłady dłuższe niż limit są odrzucane, nie obcinane.
- Zrobione (stary przebieg): bazy rozłożone na warhead/E3/linker, dane i tokenizer gotowe, screening LR (wybrane 3e-4),
  pretraining BART i T5, fine-tuning ze splitem `target` (nowe białka docelowe), ablacja BART (3 ziarna).
- Wynik STAREGO fine-tuningu (split `target` sprzed poprawki, [finetuned_models_target/summary.md](finetuned_models_target/summary.md)): najlepszy
  `bart_bpe_ft_lr1e-05`, val loss 1,03, na teście 100% poprawnych linkerów, 95,8% poprawnych i zgodnych z `[L_n]`,
  `[LINK_x]` (bez `[SPAN_n]`, którego wtedy nie było) oraz możliwych do wstawienia między warhead i E3; dokładne odtworzenie linkera z bazy 28,6% (top-5: 54%).
  (W starym przebiegu T5 był gorszy: `all_ok` 90,4%; ten kod usunięto.)
- **Ablacja `full`** (split `target`, 3 ziarna, [ablation_runs_target_full/summary.md](ablation_runs_target_full/summary.md); wyniki ORACLE, czyli z podpowiedziami):
  pretraining daje exact 33,0% wobec 22,1% bez niego (udział nowych linkerów 14,8% wobec 4,7%), a przy 10% danych fine-tuningu `all_ok` jest takie samo (89,2% wobec 89,4%);
  usunięcie `[L_n]`+`[LINK_x]` obniża exact o 19 pp, a `[SPAN_n]` o 9 pp; `[E3_x]` i `[TGT_x]` nie zmieniają exact (33,3-33,5% wobec 33,0%, przedziały obejmują 0);
  augmentacja bez efektu. **Bez podpowiedzi (AUTO) exact to tylko 0,9-3,8%**, czyli poziom najprostszego baseline'u; dropout tokenów nie działał z powodu błędu opisanego wyżej.
  Na tej podstawie: tokeny E3/TGT i augmentacja wyłączone, dropout naprawiony, ewaluacja rozszerzona o tryby AUTO/PRED/ORACLE. **Nowa ablacja po tych zmianach jeszcze się nie odbyła**
  (wymaga `prepare_finetune_data` i nowego `RUN_TAG`); kod sprawdzono testem dymnym (baseline'y i krótki trening jednego modelu).

## Dlaczego tak (zasady projektu)

1. **Pretraining prosty i ogólny** – tylko długość i typ linkera, bez wiedzy o PROTAC-ach; model uczy się chemii łączenia
   dwóch kotwic, a nie zapamiętuje baz.
2. **Specyfika PROTAC wyłącznie w fine-tuningu** – tokeny E3 i celu pojawiają się dopiero tam.
3. **Jeden tokenizer dla wszystkich** – pretraining i fine-tuning muszą mieć ten sam słownik. Tokenizer uczy się tylko na
   train fine-tuningu (val i test go nie widzą), a każde „słowo” z fine-tuningu wchodzi do korpusu raz.
4. **Kontrola wycieków** – deduplikacja po PROTAC-u, split chemiczny lub biologiczny i raport przecieków. Split `pair`
   jest łatwy (linker z testu jest w train w ok. 93% przypadków, a cel w 99%); do oceny uogólniania służą `target`,
   `linker` i `warhead_scaffold`. W `target` grupą jest składowa połączona białek (wpisy z kilkoma białkami łączą grupy), a duże
   cele zostają w train (`max_group_fraction`). Wcześniejsza wersja grupowała po całym polu UniProt i ok. 39% testu miało białko
   z train; to naprawiono, więc wyniki sprzed poprawki (`finetuned_models_target`, `ablation_runs_target` z 7.12.2026) są nieporównywalne.
   Dodatkowo `search_trials` losuje układy grup i wybiera ten, w którym val i test mają skład klas celu, ligaz i typów linkera najbliższy całości
   (`balance_columns`), żeby test nie był np. w 65% jedną klasą. `exact` ma sufit poniżej 100% (`exact_ceiling`, bo ta sama para warhead+E3 bywa
   z kilkoma linkerami), więc porównuj go z sufitem (wynika on z duplikatów par, a nie z obecności linkera w train). Główną miarą jest wynik BEZ podpowiedzi (AUTO),
   a nie `all_ok` ani exact z podpowiedziami (zob. „Ewaluacja”). Pomiar splitu `target`: cele z testu nie występują w train, ale 6% warheadów jest identycznych,
   ok. 15% ma analog (Tanimoto >= 0,7), a 83% linkerów testu występuje w train.
5. **Opcje AUTO** – model działa zarówno z pełnymi wskazówkami, jak i bez nich.

## Znane ograniczenia i otwarte sprawy

- **Wykluczanie PROTAC-ów z pretrainingu jest dostępne i domyślnie włączone** (`data.exclude: like` w config.yaml, `data_prep --exclude none` wyłącza, `exact` usuwa tylko identyczne;
  tryb `like` usuwa też cząsteczki z motywem ligandu E3 i >= 40 atomów, ok. 0,15% ChEMBL spoza baz; zmierzone: ok. 21% PROTAC-ów z fine-tuningu jest w ChEMBL,
  test 26%; skrypt `data/protac_w_pretrainingu.py` podaje listę i ID; lista cząsteczek usuniętych z pretrainingu jest w `DATASETS/stats/pretrain_wykluczone_protaci.txt`). Pretraining z 7.12.2026 powstał BEZ wykluczania, więc zawiera
  cząsteczki z val/test. Czysty wynik wymaga: `data_prep` (z wykluczaniem), `prepare_finetune_data`, `build_tokenizers`, potem powtórzenia
  pretrainingu, fine-tuningu i ablacji. Pomiar na tamtych wynikach nie wykazał zawyżenia metryk przez ten wyciek.
- **Rozjazd typów linkera między pretrainingiem a PROTAC-ami** (odległość TV 0,32): PEG 2,2% i ALKYL 11,7% w pretreningu
  wobec 19,4% i 26,4% w bazach, LINEAR 19,4% wobec 3,3%. Długości pasują dobrze (TV 0,15). Można nadpróbkować PEG i ALKYL.
- **Klasa `OTHER` celów** to ok. 19% danych (tau, METTL3/14, SOS1, PTPN1/2, PARP1, PD-L1...); słowa kluczowe dopisuje się do
  `TARGET_KEYWORDS`. **`CYCLIC` jest szeroką klasą** (51%, m.in. piperydyna i piperazyna) – możliwy późniejszy podział.
- **Odzyskanie danych z TPDDB:** 502 „linkery spoza biblioteki” i 1762 „brak ligandu E3” można próbować odzyskać drugim
  przejściem dekompozycji (pokrycie TPDDB 89%, pozostałe bazy 97%).
- **Statystyki** (`dataset_stats`, ze starego splitu `target`) pokazywały, że zbiór testowy to w ok. 52% klasa `OTHER`, a linkery z testu
  występują w train w ok. 87-89% (wysoki przeciek linkerów), więc `exact` jest optymistyczne. Po zmianach splitu i klasy `BCL2` przelicz je ponownie.
- **Filtr biblioteki linkerów w `decompose.py`** liczy `GetNumHeavyAtoms() - 2`, mimo że RDKit nie liczy `*` jako ciężkich
  atomów, więc efektywnie dopuszcza linkery 4–32 atomy zamiast 2–30. Zachowane bez zmian, żeby zgadzało się z istniejącym
  `DATASETS/unified/`; ewentualna poprawka wymaga ponownej konwersji i całego pipeline'u.
- **Ostatnie poprawki nie były sprawdzone pełnym treningiem.** Zmiany z 7.12.2026 (split, `BCL2`, eval pretrainingu, metryki, uproszczony config) sprawdzono
  kompilacją i testami dymnymi na małych próbkach (fine-tuning i ablacja przechodzą). Pełny przebieg na GPU jeszcze się nie odbył.
- **Pretraining**: zbiór eval (loss) to bloki cząsteczek rozłączne z train (`split_by_molecule`), więc loss jest uczciwszy niż w starym przebiegu;
  pretraining można wznowić po przerwaniu (`RESUME`, `SKIP_FINISHED` w `pretrain.py`).
- **Ablacja** (`analysis/ablation.py`): epoki i `patience` z `training.finetune` (jedna wartość dla `finetune` i ablacji), `STOP_RULE` (`val_loss` = early stopping po walidacji, `fixed` = dokładnie
  `MAX_EPOCHS` epok bez wyboru epoki, ostatni model) i `RUN_TAG` (dopisek do katalogu wyników, np. `ablation_runs_target_v2`).
  Dla `baseline_freq` werdykt opiera się na `exact`, bo `len_ok`/`type_ok` spełnia z konstrukcji. Przedziały ufności nie
  uwzględniają zmienności między ziarnami. Wersja z `STOP_RULE="fixed"` nie była jeszcze uruchomiona na pełnych danych. Reguły `val_loss` i `fixed`
  różnią się też harmonogramem LR (stały z rozgrzewką vs cosine). LR wariantów z pretreningiem ablacja bierze sama z wyników `finetune`.
- **Patenty (`DATASETS/PROTAC_PATENTDB`, ok. 63 tys. wierszy, bez aktywności) trafiają tylko do train fine-tuningu** (`data.patents` w `config.yaml`). Nie ma ich w pretreningu:
  analogi testowych warheadów razem z ich prawdziwymi linkerami podałyby odpowiedź (przeciek). Split val/test jest ustalany na samych bazach, więc val i test są takie same
  jak bez patentów (sprawdzone na plikach); patenty dopisuje się potem do train i odpadają te, które mogłyby je zanieczyścić (cel z grupy val/test, warhead z Tanimoto >= 0,7
  do warheadu z val/test, duplikat, brak celu dopasowanego do UniProt, limit 10 wierszy na parę warhead+E3). Rozkład musi używać biblioteki linkerów PROTAC-DB, więc patenty
  dodają nowe pary warhead+E3 i cele (oraz ok. 260 linkerów z biblioteki, których nie było w train z samych baz). Szczegóły i liczby: `protac_link/data/README.md`.
  **Domyślnie patenty są WYŁĄCZONE (`data.patents.enabled: false`).** Porównanie z patentami i bez (te same val i test, 2 ziarna, sparowany bootstrap) pokazało, że patenty
  pogarszają wynik główny AUTO (exact -1,4 pp, top-5 -2,2 pp, udział nowych linkerów w propozycjach 3,7% zamiast 7,6%), a poprawiają tylko ORACLE (exact +3,9 pp).
- **Linkery dominujące w train** (propyl, piperydyna itd.) zawyżają exact i uczą powtarzania; rozważ ograniczenie liczby wystąpień jednego linkera lub ważenie próbek.
- **Podpowiedzi przewidywane (PRED) są słabe** (zob. „Ewaluacja”); poprawa klasyfikatora podpowiedzi albo retrieval (podanie modelowi linkerów z podobnych warheadów z train) to kolejne kroki.
- Przebudowanie tokenizera (`build_tokenizers`) zmienia identyfikatory tokenów i unieważnia pretrenowane modele.

## Co usunięto przy porządkach

Wszystkie wersje `*_old.py`, `dataset_analyzer.py` (wskazywał nieistniejące pliki), kod i modele GPT, tokenizery `char` i
`atom` (nieużywane w pipeline), martwe opcje z `config.yaml`, funkcję `reconstruct_from_protac` (bazy `unified/` zawsze mają
punkty `*`), nieużywane dane (`PROTAC-8K`, `all_report.xlsx`) i checkpointy pośrednie (`tmp/`, `*_checkpoints/`). Kopię starego
kodu zachowano poza projektem w `../Protac_Link_backup_code/`.
