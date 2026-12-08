# inference: sprawdzanie modeli po fine-tuningu

Generuje linkery dla wybranych warheadów i ligandów E3 w różnych **scenariuszach tokenów sterujących** i zapisuje wynik wraz
z raportem HTML, w którym wejście i wyjście są narysowane jako cząsteczki z podpisem, co jest **warheadem**, **linkerem** i
**ligandem E3**. Nie wymaga danych treningowych poza zapisanym modelem i (dla przypadków testowych) plikiem testowym.

| Plik | Rola |
|---|---|
| `infer.py` | wybór modelu i przypadków, scenariusze tokenów, generacja (beam + próbkowanie), ocena zgodności, zapis `results.json` / `results.csv`, na końcu wywołuje `render` |
| `render.py` | rysowanie wyników: `report.html`, `cases/*.png`, `scenario_summary.png/.csv`; działa osobno na zapisanym katalogu wyniku |

## Uruchomienie (z korzenia projektu)

```powershell
python -m protac_link.inference.infer                                   # domyślnie: najlepszy model wg summary.csv, po jednym przypadku na klasę celu
python -m protac_link.inference.infer --model bart_bpe_ft_lr1e-05 --n-cases 12 --scenarios auto dlugosc pelne
python -m protac_link.inference.infer --target-class KINASE --scenarios typy dlugosci
python -m protac_link.inference.infer --warhead "<SMILES z *>" --e3 "<SMILES z *>" --e3-class CRBN --length 9 --link-type PEG --name moj_przypadek
python -m protac_link.inference.render                                  # przerysuj ostatni wynik (bez modelu)
```

Ustawienia domyślne są też na górze `infer.py` (`MODEL`, `N_CASES`, `SCENARIOS`, `SAMPLES` = ile wyników pokazać (1 zachłanny + (SAMPLES-1) próbkowanych), `CANDIDATES` = pula do rankingu, `SA_MAX`, `RANK_TOP`, `TEMPERATURE`, `TOP_P`, `SEED`...),
a parametry wywołania nadpisują je (`--help` pokazuje wszystkie).

## Scenariusze

| Nazwa | Tokeny na wejściu |
|---|---|
| `auto` | `[L_AUTO] [LINK_AUTO] [SPAN_AUTO]`: model sam wybiera długość, typ i rozpiętość |
| `rozpietosc`, `rozpietosc+N` / `rozpietosc-N` | tylko `[SPAN_n]` (prawdziwa rozpiętość albo przesunięta o N wiązań); grupa `rozpietosci` = ±2; własny przypadek: `--span` |
| `dlugosc` | tylko `[L_n]` z przypadku |
| `dlugosc_typ` / `pelne` | `[L_n]` + `[LINK_x]` (`pelne` dodatkowo klasa E3 i celu) |
| `typ_<X>` | wymuszony typ linkera `PEG`/`ALKYL`/`CYCLIC`/`LINEAR` |
| `dlugosc+N`, `dlugosc-N` | długość z przypadku zmieniona o N atomów |
| `cel_<X>`, `e3_<X>` | podmieniona klasa celu lub ligazy (test, czy model reaguje na te tokeny) |
| grupy `typy` (cztery typy), `dlugosci` (±3), `cele`, `e3` | zestaw scenariuszy naraz; zamiana na klasę, którą przypadek już ma, jest pomijana |

Domyślnie: `auto`, `dlugosc_typ`, `rozpietosc`, `pelne`, `typy`, `dlugosci`. Scenariusze podajesz po spacji (`--scenarios auto pelne typy`). Brakujące wartości przypadku (np. nieznana klasa celu) zastępują tokeny neutralne.

## Co jest w raporcie

- Dla każdego przypadku: wejście (warhead, E3, wzorcowy linker z bazy, jeśli jest) i karty z wygenerowanymi liniowymi
  PROTAC-ami, kolorowanymi rolami (warhead niebieski, linker pomarańczowy, ligand E3 zielony).
- Znaczniki zgodności: ✓ / ✗ / – dla poprawności, długości `[L_n]`, typu `[LINK_x]`, rozpiętości `[SPAN_n]` i możliwości złożenia PROTAC-a.
- Zbiorcze porównanie scenariuszy (`scenario_summary.png`): jak często model spełnia zadane warunki.
- **Ranking po filtrze jakości** pod kartami każdego scenariusza (pole `ranked` w `results.json`, wiersze `kind = ranked` w `results.csv`).

## Filtr i ranking kandydatów

Model generuje różne linkery przy każdym losowaniu, a nie każdy nadaje się do użycia. Dla każdego scenariusza losujemy pulę `CANDIDATES`
(domyślnie 32: 1 zachłanny + próbkowane) i zostawiamy tylko te linkery, które:

1. spełniają warunki z tokenów (`all_ok`: poprawny SMILES, da się wstawić między warhead i E3, zgodność z `[L_n]`, `[LINK_x]`, `[SPAN_n]` tam, gdzie podano),
2. **nie mają wzorca PAINS dotykającego atomów linkera** (`props.pains_touches`; PAINS leżący w samym warheadzie lub ligandzie E3 nie jest winą linkera, więc nie dyskwalifikuje),
3. mają SA score ≤ `SA_MAX` (domyślnie 4.0; typowe linkery PROTAC mają ok. 2) — odcina skrajnie trudne do syntezy.

Unikalne linkery sortujemy: najpierw wg częstości w puli (to, co model powtarza, jest dla niego pewniejsze), potem wg rosnącego SA; pokazujemy `RANK_TOP` (5) najlepszych.
Filtr niczego nie zmienia w modelu i nie poprawia statystyk w sekcji „Podsumowanie” (to nadal wyniki greedy i próbek) — wybiera z puli to, co warto pokazać.
Gdy dla scenariusza nic nie przechodzi (np. sprzeczne warunki), ranking jest pusty, a raport to mówi. Kolumny `pula_po_filtrze` i `ranking_niepusty`
w `scenario_summary.csv` mówią, jak często filtr coś zostawia. Ustawienia z CLI: `--candidates N` (1 = bez rankingu), `--sa-max X`, `--rank-top K`.

Raport jest samodzielnym plikiem HTML (obrazy wbudowane), więc można go przesłać dalej. Przy dużej liczbie przypadków
plik rośnie (kilka MB dla kilkunastu przypadków).
