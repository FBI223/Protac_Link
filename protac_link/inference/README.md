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

Ustawienia domyślne są też na górze `infer.py` (`MODEL`, `N_CASES`, `SCENARIOS`, `SAMPLES` = 1 zachłanny + (SAMPLES-1) próbkowanych, `TEMPERATURE`, `TOP_P`, `SEED`...),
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

Raport jest samodzielnym plikiem HTML (obrazy wbudowane), więc można go przesłać dalej. Przy dużej liczbie przypadków
plik rośnie (kilka MB dla kilkunastu przypadków).
