"""
Diagnostyka tokenizerów: czy dane fine-tuningu są dobrze pokryte przez pretraining (brak <unk>, długości, tokeny
niewidziane w pretreningu, zakres tokenów [L_n]).

Uruchomienie (z korzenia projektu):  python -m protac_link.tokenization.check_tokens [ułamek_próbki_pretrainingu=0.005]
Wymaga: tokenizera, DATASETS/pretraining_dataset.csv i DATASETS/finetune_dataset_1d.csv.
Tokeny [E3_x] i [TGT_x] nieobecne w pretreningu to norma - pojawiają się dopiero w fine-tuningu.
"""
import random
import sys

import numpy as np
import pandas as pd
from transformers import PreTrainedTokenizerFast

from protac_link.common.config import abspath, load_config, tokenizer_dir


def encode(tok, texts):
    """Teksty -> listy id tokenów (bez tokenów specjalnych)."""
    return tok(list(texts), add_special_tokens=False)["input_ids"]


def token_counts(ids_lists, vocab):
    """Ile razy każdy token słownika wystąpił w podanych sekwencjach (tablica o długości słownika)."""
    flat = np.fromiter((i for ids in ids_lists for i in ids), dtype=np.int64)
    return np.bincount(flat, minlength=vocab)


def main():
    frac = float(sys.argv[1]) if len(sys.argv) > 1 else 0.005     # jaki ułamek wierszy pretrainingu losujemy do analizy (plik jest ogromny)
    cfg = load_config()
    max_len = cfg["training"].get("pretraining", {}).get("max_input_tokens", 127) + 1   # limit jak w pretrain.py
    rnd = random.Random(0)                                          # stałe ziarno: ta sama próbka przy każdym uruchomieniu
    pre = pd.read_csv(abspath(cfg["data"]["pretrain_data"]), skiprows=lambda i: i > 0 and rnd.random() > frac)
    ft = pd.read_csv(abspath(cfg["data"]["output_file"]))
    print(f"pretrain (próbka): {len(pre):,} wierszy | fine-tune: {len(ft):,} wierszy\n")

    for name in sorted({m["tokenizer"] for m in cfg["training"]["models"]}):
        tok = PreTrainedTokenizerFast.from_pretrained(tokenizer_dir(name))
        vocab, unk = len(tok), tok.unk_token_id
        print("=" * 70 + f"\nTOKENIZER {name}: słownik = {vocab}")

        # dla obu zbiorów: ile przykładów ma <unk>, jak długie są sekwencje i ile przekracza limit modelu
        enc = {}
        for label, df in (("pretrain", pre), ("finetune", ft)):
            inp, tgt = encode(tok, df["input"]), encode(tok, df["target"])
            enc[label] = inp + tgt
            n_unk = sum(1 for ids in inp + tgt if unk in ids)
            li, lt = np.array([len(x) for x in inp]), np.array([len(x) for x in tgt])
            print(f"[{label}] przykłady z <unk>: {n_unk} ({100 * n_unk / len(df):.3f}%)")
            print(f"[{label}] długość wejścia p50/p99/max: {np.percentile(li, 50):.0f}/{np.percentile(li, 99):.0f}/{li.max()}"
                  f" | ucięte przy {max_len}: {100 * (li > max_len).mean():.2f}%")
            print(f"[{label}] długość target p99/max: {np.percentile(lt, 99):.0f}/{lt.max()}")

        # które tokeny fine-tuningu model widział w pretreningu: niewidziane i rzadkie tokeny uczą się dopiero w fine-tuningu
        c_pre, c_ft = token_counts(enc["pretrain"], vocab), token_counts(enc["finetune"], vocab)
        unseen, rare = (c_ft > 0) & (c_pre == 0), (c_ft > 0) & (c_pre < 100)
        print(f"słownik użyty w pretrain: {(c_pre > 0).sum()}/{vocab} | w fine-tune: {(c_ft > 0).sum()}/{vocab}")
        print(f"tokeny z fine-tune, których NIE MA w pretrainingu: {unseen.sum()}"
              f" (= {100 * c_ft[unseen].sum() / c_ft.sum():.3f}% wystąpień)")
        print(f"tokeny z fine-tune widziane <100 razy w pretrainingu: {rare.sum()}"
              f" (= {100 * c_ft[rare].sum() / c_ft.sum():.3f}% wystąpień)")
        if unseen.sum():
            print("  przykłady nieobecnych:", tok.convert_ids_to_tokens(np.where(unseen)[0][:20].tolist()))

        # czy wszystkie długości linkera z fine-tuningu mają swój token [L_n] i czy pretraining je widział
        ln_ft = ft["input"].str.extract(r"^\[L_(\d+)\]")[0].dropna().astype(int)
        ln_pre = pre["input"].str.extract(r"^\[L_(\d+)\]")[0].dropna().astype(int)
        missing = [int(n) for n in sorted(ln_ft.unique()) if tok.convert_tokens_to_ids(f"[L_{n}]") in (None, unk)]
        print(f"długości linkera w fine-tune: {ln_ft.min()}..{ln_ft.max()} | brak w słowniku: {missing or 'brak'}")
        print(f"długości linkera z fine-tune nieobecne w pretrainingu: "
              f"{sorted(int(n) for n in set(ln_ft.unique()) - set(ln_pre.unique())) or 'brak'}")
    print("\nGotowe.")


if __name__ == "__main__":
    main()
