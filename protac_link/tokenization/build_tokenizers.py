"""
Budowa tokenizera BPE (jeden wspólny dla pretrainingu i fine-tuningu, zapis: <ROOT>/tokenizer_bpe/).

BPE działa na całych SMILES (pre-tokenizacja tylko po spacjach, więc łączenia mogą obejmować wiązania i rozgałęzienia).
Korpus: LOSOWA próbka pretrainingu + UNIKALNE "słowa" (SMILES kotwicy/linkera, token) ze zbioru TRAIN fine-tuningu
oraz pełny alfabet SMILES (żeby nic nie wpadało w <unk>). Val i test nie wpływają na słownik. Każde słowo z fine-tuningu
wchodzi do korpusu RAZ - inaczej BPE zlepiłby ligandy E3 i najczęstsze linkery w pojedyncze tokeny, których pretraining
nigdy nie widział.

Parametry w config.yaml -> `tokenizer`: sample_rows, bpe_vocab_size, seed.
Uruchomienie (z korzenia projektu):  python -m protac_link.tokenization.build_tokenizers

UWAGA: przebudowanie tokenizera zmienia identyfikatory tokenów i UNIEWAŻNIA już pretrenowane modele (trzeba powtórzyć pretraining).
"""
import os
import random

import pandas as pd
from tokenizers import Tokenizer, pre_tokenizers, trainers
from tokenizers.models import BPE
from transformers import PreTrainedTokenizerFast

from protac_link.common.config import abspath, load_config, tokenizer_dir

# Pełny zestaw znaków SMILES - gwarantuje brak <unk> dla rzadkich symboli
CHAR_ALPHABET = list("BCFHIKLNOPSTabcdefghilmnoprstuvz0123456789()[]=#@+-\\/.%*:$>~?")

# Tokeny specjalne w STAŁEJ kolejności: id tokenu = pozycja na liście, więc zmiana kolejności (albo usunięcie) zmienia id i psuje modele.
# <s>/</s> początek i koniec sekwencji, <pad> dopełnienie, <unk> nieznany znak, <mask> maskowanie (BART), <SEP> rozdziela warhead i E3.
BASE_SPECIAL = ["<s>", "<pad>", "</s>", "<unk>", "<mask>", "<SEP>"]
# [L_n] = długość linkera w ciężkich atomach (bez '*'), [L_AUTO] = bez wskazania
LENGTH_TOKENS = ["[L_AUTO]"] + [f"[L_{i}]" for i in range(1, 31)]
# [LINK_x] = typ linkera (reguły w common/protac_format.py), [LINK_AUTO] = bez wskazania
LINK_TOKENS = ["[LINK_CYCLIC]", "[LINK_LINEAR]", "[LINK_AUTO]", "[LINK_PEG]", "[LINK_ALKYL]"]
# [SPAN_n] = liczba wiązań między punktami przyłączenia linkera (common/protac_format.py: linker_span), [SPAN_AUTO] = bez wskazania
SPAN_TOKENS = ["[SPAN_AUTO]"] + [f"[SPAN_{i}]" for i in range(1, 33)]
# tokeny biologiczne używane tylko w fine-tuningu: klasa ligazy E3 i klasa celu białkowego (ANY = bez wskazania)
BIO_TOKENS = ["[E3_CRBN]", "[E3_VHL]", "[E3_IAP]", "[E3_MDM2]", "[E3_OTHER]", "[E3_ANY]",
              "[TGT_KINASE]", "[TGT_NUCLEAR]", "[TGT_EPIGENETIC]", "[TGT_BCL2]", "[TGT_RAS_TF]", "[TGT_OTHER]", "[TGT_ANY]"]
# Zarezerwowane - zostają w słowniku, bo usunięcie przesunęłoby identyfikatory wszystkich tokenów i unieważniło wytrenowane modele.
# [POTENCY_*] są od teraz używane w fine-tuningu (kubełek DC50: common/protac_format.py, data.finetune_conditioning.use_potency_token);
# [MW_*] i [LOGP_*] nadal nieużywane. NIE zmieniaj kolejności ani nie dopisuj tokenów w środku listy.
RESERVED_TOKENS = ["[POTENCY_HIGH]", "[POTENCY_MED]", "[POTENCY_LOW]", "[POTENCY_UNK]",
                   "[MW_LOW]", "[MW_HIGH]", "[MW_UNK]", "[LOGP_LOW]", "[LOGP_HIGH]", "[LOGP_UNK]"]
# Tokeny geometrii linkera ([DIST_n], [ANG_x], [SHAPE_x]) NIE są na tej liście celowo: tokenizer i pretraining zostają bez zmian. Dopisuje je na końcu słownika
# train_utils.load_tokenizer, a fine-tuning rozszerza o nie embeddingi (load_pretrained).
ALL_SPECIAL = BASE_SPECIAL + LENGTH_TOKENS + LINK_TOKENS + SPAN_TOKENS + BIO_TOKENS + RESERVED_TOKENS


def sample_pretrain_corpus(csv_path, n_rows, seed):
    """Losowa próbka wierszy (a nie pierwsze n_rows, które pochodzą z początku pliku)."""
    # Plik jest ogromny, więc nie wczytujemy go w całości: z rozmiaru pliku i średniej długości wiersza szacujemy liczbę wierszy,
    # a potem czytamy każdy wiersz z prawdopodobieństwem p (skiprows), co daje losową próbkę zamiast samego początku pliku.
    size = os.path.getsize(csv_path)
    with open(csv_path) as f:
        head = [f.readline() for _ in range(1001)][1:]
    approx_rows = max(1, int(size / max(1, sum(len(x) for x in head) / len(head))))
    p = min(1.0, n_rows / approx_rows)
    rnd = random.Random(seed)
    df = pd.read_csv(csv_path, skiprows=lambda i: i > 0 and rnd.random() > p)
    return df["input"].tolist() + df["target"].tolist()


def finetune_train_words(ft_path):
    """Unikalne 'słowa' ze zbioru train fine-tuningu (val/test nie mogą wpływać na tokenizer)."""
    ft = pd.read_csv(ft_path)
    if "split" in ft.columns:
        ft = ft[ft["split"] == "train"]
    words = set()
    for txt in ft["input"].tolist() + ft["target"].tolist():
        words.update(txt.split())
    return sorted(words)


def main():
    cfg = load_config()
    tk = cfg.get("tokenizer", {})                                 # parametry: config.yaml -> tokenizer (sample_rows, bpe_vocab_size, seed)
    csv_path = abspath(cfg["data"]["pretrain_data"])
    ft_path = abspath(cfg["data"]["output_file"])
    seed = int(tk.get("seed", 42))

    print("Wczytywanie korpusu do treningu tokenizera...")
    corpus = sample_pretrain_corpus(csv_path, int(tk.get("sample_rows", 1_000_000)), seed)
    n_pre = len(corpus)
    if os.path.exists(ft_path):
        words = finetune_train_words(ft_path)
        corpus += words
        print(f"Korpus: {n_pre:,} napisów z pretrainingu + {len(words):,} unikalnych słów z fine-tuningu (tylko train)")
    else:
        print(f"Korpus: {n_pre:,} napisów z pretrainingu (brak pliku fine-tune: {ft_path})")

    # BPE trenowany od zera; pre-tokenizacja tylko po spacjach, więc łączenia mogą obejmować wiązania i nawiasy SMILES
    bpe = Tokenizer(BPE(unk_token="<unk>"))
    bpe.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    # do korpusu dokładamy pełny alfabet SMILES, żeby żaden rzadki znak nie wpadł w <unk>
    bpe.train_from_iterator(
        corpus + [" ".join(CHAR_ALPHABET)],
        trainers.BpeTrainer(vocab_size=int(tk.get("bpe_vocab_size", 5000)), special_tokens=ALL_SPECIAL,
                            initial_alphabet=CHAR_ALPHABET, show_progress=True))

    # opakowanie w tokenizer HuggingFace: nazwane tokeny specjalne (bos/eos/pad/...) potrzebne modelom; reszta jako additional_special_tokens
    hf = PreTrainedTokenizerFast(tokenizer_object=bpe)
    hf.add_special_tokens({
        "bos_token": "<s>", "eos_token": "</s>", "unk_token": "<unk>", "pad_token": "<pad>", "mask_token": "<mask>",
        "additional_special_tokens": [t for t in ALL_SPECIAL if t not in ("<s>", "</s>", "<unk>", "<pad>", "<mask>")],
    })
    out_dir = tokenizer_dir("bpe")
    hf.save_pretrained(out_dir)
    report(out_dir, corpus, ft_path)


def report(out_dir, corpus, ft_path):
    """Krótka kontrola jakości zapisanego tokenizera."""
    tok = PreTrainedTokenizerFast.from_pretrained(out_dir)
    lens = [len(x) for x in tok(corpus[:20000], add_special_tokens=False)["input_ids"]]
    msg = f"[bpe] słownik: {len(tok)} | śr. tokenów na napis: {sum(lens) / len(lens):.1f}"
    if os.path.exists(ft_path):
        ft = pd.read_csv(ft_path)
        ids = tok(ft["input"].tolist() + ft["target"].tolist(), add_special_tokens=False)["input_ids"]
        msg += f" | <unk> w danych fine-tune: {sum(1 for x in ids if tok.unk_token_id in x)}/{len(ids)}"
    # tokeny sterujące i <SEP> muszą być pojedynczymi tokenami (inaczej BPE pocięłoby je na kawałki)
    one_token = lambda t: len(tok(t, add_special_tokens=False)["input_ids"]) == 1
    msg += f" | <SEP> jeden token: {'tak' if one_token('<SEP>') else 'NIE'} | [L_12] i [SPAN_8] jeden token: {'tak' if one_token('[L_12]') and one_token('[SPAN_8]') else 'NIE'}"
    print(msg)
    print(f"        zapisano w: {out_dir}")


if __name__ == "__main__":
    main()
