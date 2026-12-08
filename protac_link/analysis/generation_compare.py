"""
Porównanie sposobów generowania linkerów BEZ podpowiedzi (tryb AUTO) na zapisanym modelu z finetune.py. Uruchamiasz przyciskiem Run w PyCharm
albo `python -m protac_link.analysis.generation_compare` (z korzenia projektu). Niczego nie trenuje.

Pytanie: czy zamiast jednego zachłannego wyniku lepiej generować wiele propozycji, odrzucać niesensowne i pokazać ranking?
Strategie (każda daje uporządkowaną listę do 10 linkerów na zapytanie):
  greedy               jeden wynik zachłanny
  beam10               beam search, 10 propozycji w kolejności modelu
  sample50_T1.0        50 losowych próbek (temperatura 1.0, top-p 0.95), ranking wg częstości w próbkach, BEZ filtra
  sample50_T1.0+filtr  to samo, ale lista tylko z linkerów sensownych (poprawny, składalny, długość i SA jak w train)
  sample50_T0.7(+filtr) niższa temperatura: mniej różnorodnie, ale mniej śmieci
  nn                   baseline bez uczenia: linkery najbardziej podobnych par z train
Miary (test, podzbiór N_TEST przykładów): top-k i top-k_any (k = 1, 3, 5, 10), top-10 na linkerach NOWYCH (spoza train), % sensownych na liście,
liczba różnych linkerów na liście, odległość rozkładu długości i typu (total variation, % - niżej = lepiej) dla top-1 i dla całej listy.
Wynik: tabela w konsoli i w <katalog finetune>/generation_compare.md.
"""
import os
from collections import Counter

import numpy as np
import pandas as pd
import torch

from protac_link.analysis.honest_eval import NeighbourBaseline, pairs_from_inputs
from protac_link.common.chem import canon
from protac_link.training import finetune as ft
from protac_link.training.generation import build_prompts, check_sample, generate, pair_key, random_subset, reference_sets
from protac_link.training.honest_generation import Plausibility, _lengths_types, neutralize, novel_target_mask, tv_distance
from protac_link.training.models import MODEL_CLASSES
from protac_link.training.train_utils import df_to_md, length_limits, load_tokenizer, make_preprocess

# ----------------------------------------------------------------------
# USTAWIENIA
# ----------------------------------------------------------------------
RUN_NAME = None            # nazwa katalogu modelu w finetuned_models_<split> (None = pierwszy model i LR z config.yaml)
N_TEST = 1000              # ile przykładów testu (losowych, stałe ziarno); None = wszystkie (wolniej)
LIST_SIZE = 10             # długość listy propozycji na zapytanie
N_SAMPLES = 50             # liczba próbek w strategiach sample*
TEMPERATURES = (1.0, 0.7)
SAMPLE_BATCH = 32          # zapytań na batch przy próbkowaniu (każde daje N_SAMPLES sekwencji; zmniejsz przy braku pamięci GPU)
KS = (1, 3, 5, 10)
SEED = 0


def ranked_by_frequency(samples):
    """Unikalne kanoniczne linkery z próbek, od najczęstszego (remis: kolejność pierwszego pojawienia się)."""
    return [c for c, _ in Counter(c for c in map(canon, samples) if c is not None).most_common()]


def main():
    run_cfg = ft.TRAIN_CFG["models"][0]
    run_name = RUN_NAME or f"{run_cfg['type']}_{run_cfg['tokenizer']}_ft_lr{ft.FT_LRS[0]:g}"
    model_dir = os.path.join(ft.OUT_DIR, run_name)
    if not os.path.isdir(model_dir):
        raise SystemExit(f"Brak zapisanego modelu {model_dir}. Uruchom finetune.py (SAVE_MODEL = True) albo ustaw RUN_NAME.")
    tr, te = pd.read_csv(ft.DATA.train), pd.read_csv(ft.DATA.test)
    keep_idx = random_subset(len(te), N_TEST, SEED)
    rows = [(te["input"][i], te["target"][i]) for i in keep_idx]
    train_linkers = {canon(t) for t in tr["target"]} - {None}
    plaus = Plausibility(tr["target"])
    print(f"Model: {model_dir} | przykładów testu: {len(rows)} | sensowny linker: {plaus.describe()}")

    tokenizer = load_tokenizer(run_cfg["tokenizer"])
    max_in, max_tgt = length_limits(ft.PT, run_cfg)
    add_eos, _ = make_preprocess(tokenizer, max_in, max_tgt)
    model = MODEL_CLASSES[run_cfg["type"]].from_pretrained(model_dir).to("cuda" if torch.cuda.is_available() else "cpu")
    auto_rows = [(neutralize(i), t) for i, t in rows]
    prompts, keep = build_prompts(tokenizer, auto_rows, add_eos, max_in)
    n = len(rows)
    gold = [canon(t) for _, t in rows]
    novel = novel_target_mask(rows, train_linkers)
    pair_refs, _ = reference_sets(rows)
    cache = {}

    def sensible(i, c):
        if (i, c) not in cache:
            cache[(i, c)] = plaus.ok(check_sample(rows[i][0], c, train_linkers))
        return cache[(i, c)]

    lists = {}      # strategia -> {indeks przykładu: lista kanonicznych linkerów}
    kw = dict(batch_size=ft.GEN_KW["batch_size"], max_new=ft.GEN_KW["max_new"])

    lists["greedy"] = {i: [c] for i, p in zip(keep, generate(model, tokenizer, prompts, **ft.GEN_KW)) if (c := canon(p[0]))}
    beams = generate(model, tokenizer, prompts, num_beams=LIST_SIZE, num_return=LIST_SIZE, **ft.GEN_KW)
    lists["beam10"] = {i: list(dict.fromkeys(c for c in map(canon, b) if c)) for i, b in zip(keep, beams)}
    for temp in TEMPERATURES:
        pool = {}
        order = np.argsort([len(p) for p in prompts])
        for s in range(0, len(order), SAMPLE_BATCH):
            idx = order[s:s + SAMPLE_BATCH]
            out = generate(model, tokenizer, [prompts[j] for j in idx], num_return=N_SAMPLES, sample=True, temperature=temp,
                           top_p=0.95, **kw)
            for j, smp in zip(idx, out):
                pool[keep[j]] = ranked_by_frequency(smp)
        lists[f"sample{N_SAMPLES}_T{temp}"] = {i: c[:LIST_SIZE] for i, c in pool.items()}
        lists[f"sample{N_SAMPLES}_T{temp}+filtr"] = {i: [c for c in cs if sensible(i, c)][:LIST_SIZE] for i, cs in pool.items()}
        print(f"  próbkowanie T={temp}: gotowe")
    nb = NeighbourBaseline(tr["input"], tr["target"])
    pairs = list(zip(*pairs_from_inputs([i for i, _ in rows])))
    lists["nn"] = {i: nb.top(w, e, LIST_SIZE) for i, (w, e) in enumerate(pairs)}

    gold_len, gold_type = _lengths_types(gold)
    table = []
    for name, lst in lists.items():
        row = {"strategia": name}
        for k in KS:
            row[f"top{k} %"] = 100.0 * np.mean([gold[i] is not None and gold[i] in lst.get(i, [])[:k] for i in range(n)])
        for k in KS[1:]:
            row[f"top{k}_any %"] = 100.0 * np.mean([bool(set(lst.get(i, [])[:k]) & pair_refs.get(pair_key(rows[i][0]), set())) for i in range(n)])
        row["top10 na nowych %"] = 100.0 * float(np.mean([gold[i] in lst.get(i, []) for i in range(n) if novel[i]] or [0.0]))
        row["sensowne na liście %"] = 100.0 * float(np.mean([np.mean([sensible(i, c) for c in cs]) for i, cs in lst.items() if cs] or [0.0]))
        row["różne na liście"] = float(np.mean([len(lst.get(i, [])) for i in range(n)]))
        t1 = [lst[i][0] for i in lst if lst[i]]
        allc = [c for cs in lst.values() for c in cs]
        row["długość TV top1 %"] = tv_distance(_lengths_types(t1)[0], gold_len)
        row["typ TV top1 %"] = tv_distance(_lengths_types(t1)[1], gold_type)
        row["długość TV lista %"] = tv_distance(_lengths_types(allc)[0], gold_len)
        table.append(row)
    df = pd.DataFrame(table)
    text = [f"# Porównanie sposobów generowania (AUTO, bez podpowiedzi), model {run_name}, test n={n}", "",
            "Każda strategia daje uporządkowaną listę do 10 linkerów. `top-k`: złoty linker w pierwszych k; `top-k_any`: którykolwiek znany linker tej pary; "
            "`na nowych`: top-10 tylko na przykładach z linkerem spoza train; `sensowne na liście`: poprawne, składalne, długość i SA jak w train; "
            "`TV`: odległość rozkładu długości / typu od linkerów testu (0 = identyczne; niżej = lepiej). Strategie `sample` rankują linkery wg częstości w "
            f"{N_SAMPLES} próbkach; `+filtr` zostawia tylko sensowne.", "", df_to_md(df), ""]
    out = os.path.join(ft.OUT_DIR, "generation_compare.md")
    with open(out, "w", encoding="utf-8") as f:
        f.write("\n".join(text))
    print("\n".join(text))
    print(f"Zapisano: {out}")


if __name__ == "__main__":
    main()
