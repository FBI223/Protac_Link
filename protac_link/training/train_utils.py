"""
Wspólne narzędzia treningu (pretrain.py, finetune.py, analysis/ablation.py):
 - batch_plan, resolve_count: podział batcha na kartę + akumulację, wybór liczby/ułamka danych,
 - BucketSampler / LengthBucketTrainer: batche z przykładów o podobnej długości (mniej paddingu = mniej pamięci i czasu),
 - load_tokenizer, make_preprocess, tokenize_dataset: tokenizacja par (input, target) bez obcinania,
 - AugmentedDataset, build_train_dataset: zbiór treningowy z losową notacją SMILES warheadu i E3 w każdej epoce,
 - make_collator, make_training_args: wspólne ustawienia Trainera,
 - md_table, df_to_md: tabele Markdown do raportów (zdefiniowane w common/markdown.py).
"""
import gc
import math
import os

import numpy as np
import torch
from datasets import Features, Sequence, Value
from torch.utils.data import Dataset, Sampler
from transformers import DataCollatorForSeq2Seq, PreTrainedTokenizerFast, Trainer, TrainingArguments

from protac_link.common.chem import random_smiles
from protac_link.common.config import tokenizer_dir
from protac_link.common.protac_format import GEOMETRY_TOKENS, split_input
from protac_link.common.markdown import df_to_md, md_table  # noqa: F401  (re-eksport: importują stąd finetune/ablation)

USE_CUDA = torch.cuda.is_available()


# ----------------------------------------------------------------------
# Ustawienia
# ----------------------------------------------------------------------
def batch_plan(effective_batch, per_device_batch):
    """Zwraca (batch na kartę, akumulacja, faktyczny efektywny batch)."""
    # Efektywny batch = batch na kartę * liczba kroków akumulacji gradientu; przy braku pamięci zmniejszamy pierwszy, zwiększamy drugi
    pdb = max(1, min(int(per_device_batch), int(effective_batch)))
    accum = max(1, round(effective_batch / pdb))
    return pdb, accum, pdb * accum


def resolve_count(value, total):
    """Liczba przykładów: liczba (int), ułamek zbioru (float w (0,1]) albo None / 0 / 'all' = wszystko."""
    if value is None or value == "all" or value == 0:
        return total
    if isinstance(value, float) and 0 < value <= 1:
        return int(total * value)
    return min(int(value), total)


def molecule_margin(config):
    """Maksymalna liczba kolejnych wierszy pliku pretrainingu pochodzących z jednej cząsteczki (data_prep: cięcia x warianty)."""
    d = config["data"]
    extra = max([0] + [math.ceil(float(w)) - 1 for w in (d.get("linker_type_weights") or {}).values()])   # dodatkowe warianty cięcia (ważenie typów)
    return int(d.get("max_combos_per_molecule", 10)) * (1 + int(d.get("num_augmentations", 1)) + extra)


def split_by_molecule(n, n_eval, n_train, seed, margin, block=1000):
    """Podział wierszy pretrainingu na train i eval BEZ wspólnych cząsteczek (indeksy posortowane).

    Plik pretrainingu jest uporządkowany cząsteczkami: wiersze jednej cząsteczki (różne cięcia i warianty SMILES) leżą obok siebie.
    Losowanie pojedynczych wierszy dałoby więc w eval te same cząsteczki co w train (loss za niski). Dlatego eval to losowe
    SPÓJNE bloki wierszy, a z train usuwamy pas `margin` wierszy wokół każdego bloku (cząsteczka na brzegu bloku nie trafi do train).
    """
    n_eval = min(n_eval, n // 4)
    rng = np.random.default_rng(seed)
    block = max(2 * margin, min(block, n_eval))
    starts = rng.permutation(np.arange(0, n, block))[: -(-n_eval // block)]        # losowe bloki w liczbie wystarczającej na n_eval
    eval_mask, banned = np.zeros(n, bool), np.zeros(n, bool)
    for s in starts:
        eval_mask[s:min(s + block, n)] = True
        banned[max(0, s - margin):min(n, s + block + margin)] = True
    eval_idx = np.flatnonzero(eval_mask)[:n_eval]
    free = np.flatnonzero(~banned)
    train_idx = np.sort(rng.choice(free, size=min(n_train, len(free)), replace=False))
    return train_idx, eval_idx


def length_limits(pretraining_cfg, run):
    """(max_input_tokens, max_target_tokens): globalnie z config.yaml (training.pretraining), z możliwością nadpisania w `run`."""
    return (int(run.get("max_input_tokens", pretraining_cfg.get("max_input_tokens", 127))),
            int(run.get("max_target_tokens", pretraining_cfg.get("max_target_tokens", 127))))


def make_training_args(output_dir, *, lr, scheduler, warmup_steps, per_device_batch, accum, eval_batch,
                       weight_decay, epochs, workers, seed, **extra):
    """TrainingArguments ze wspólnymi ustawieniami (bf16 + TF32 + fused AdamW na GPU); reszta w `extra`."""
    return TrainingArguments(
        output_dir=output_dir, learning_rate=lr, lr_scheduler_type=scheduler, warmup_steps=warmup_steps,
        per_device_train_batch_size=per_device_batch, gradient_accumulation_steps=accum,
        per_device_eval_batch_size=eval_batch, weight_decay=weight_decay, num_train_epochs=epochs,
        optim="adamw_torch_fused" if USE_CUDA else "adamw_torch",
        bf16=USE_CUDA, tf32=True if USE_CUDA else None, use_cpu=not USE_CUDA,
        dataloader_pin_memory=USE_CUDA, dataloader_num_workers=workers,
        dataloader_persistent_workers=workers > 0, dataloader_prefetch_factor=4 if workers > 0 else None,
        seed=seed, report_to="none", **extra)


def make_collator(tokenizer, model):
    """Collator dopełniający batch paddingiem (do wielokrotności 8: szybsze jądra na GPU) i budujący decoder_input_ids."""
    return DataCollatorForSeq2Seq(tokenizer, model=model, pad_to_multiple_of=8)


def free_memory():
    """Zwalnia pamięć RAM i GPU między kolejnymi przebiegami (ablacja uczy wiele modeli w jednym procesie)."""
    gc.collect()
    if USE_CUDA:
        torch.cuda.empty_cache()


# ----------------------------------------------------------------------
# Batchowanie po długości
# ----------------------------------------------------------------------
def get_lengths(ds, column="length"):
    """Kolumna z długościami jako tablica numpy (szybka ścieżka przez arrow; AugmentedDataset ma je gotowe)."""
    if hasattr(ds, "lengths"):
        return ds.lengths
    if getattr(ds, "_indices", None) is None:
        return ds.data.column(column).to_numpy().astype(np.int32)
    return np.asarray(ds[column], dtype=np.int32)


class BucketSampler(Sampler):
    """
    Losowa permutacja podzielona na duże porcje (batch * chunk_mult); w obrębie porcji sortujemy po długości
    i tniemy na batche, a kolejność batchy jest losowa. Każdy batch ma więc podobne długości, ale epoka
    pozostaje wymieszana. Niepełny batch (jeśli jest) trafia na koniec, żeby nie przesuwać granic batchy.
    """

    def __init__(self, lengths, batch_size, chunk_mult=50, seed=0):
        # chunk_mult: ile batchy mieści jedna porcja sortowana po długości (większa = mniej paddingu, mniej losowości)
        self.lengths = np.asarray(lengths)
        self.batch_size = int(batch_size)
        self.chunk = self.batch_size * int(chunk_mult)
        self.seed = int(seed)
        self.epoch = 0

    def __len__(self):
        return len(self.lengths)

    def __iter__(self):
        rng = np.random.default_rng(self.seed + self.epoch)      # inna kolejność w każdej epoce, ale powtarzalna dla danego seeda
        self.epoch += 1
        perm = rng.permutation(len(self.lengths))
        full, partial = [], None
        for s in range(0, len(perm), self.chunk):
            idx = perm[s:s + self.chunk]
            idx = idx[np.argsort(self.lengths[idx], kind="stable")]
            for b in range(0, len(idx), self.batch_size):
                batch = idx[b:b + self.batch_size]
                if len(batch) == self.batch_size:
                    full.append(batch)
                else:
                    partial = batch
        for i in rng.permutation(len(full)):
            yield from full[i].tolist()
        if partial is not None:
            yield from partial.tolist()


class LengthBucketTrainer(Trainer):
    """Trainer z samplerem grupującym po długości; bez `train_lengths` zachowuje się jak zwykły Trainer."""

    def __init__(self, *args, train_lengths=None, **kwargs):
        super().__init__(*args, **kwargs)
        self._train_lengths = train_lengths

    def _get_train_sampler(self, *args, **kwargs):
        # Podmieniamy domyślny losowy sampler Trainera na BucketSampler (sygnatura różni się między wersjami transformers: *args)
        if self._train_lengths is None:
            return super()._get_train_sampler(*args, **kwargs)
        return BucketSampler(self._train_lengths, self.args.train_batch_size, seed=self.args.seed)


# ----------------------------------------------------------------------
# Tokenizacja
# ----------------------------------------------------------------------
def load_tokenizer(name, geometry=True):
    """
    Wczytuje tokenizer BPE z katalogu tokenizer_<name>/; brak tokenu pad zastępujemy eos (wymagane przy paddingu).
    geometry=False (pretrain.py): bez tokenów geometrii linkera, żeby słownik pretrenowanego modelu zostął taki, jaki zapisał tokenizer.
    """
    tok = PreTrainedTokenizerFast.from_pretrained(tokenizer_dir(name))
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    # Tokeny geometrii linkera ([DIST_n], [ANG_x], [SHAPE_x]) nie były zarezerwowane w słowniku: dopisujemy je NA KOŃCU (stałe ids, bo kolejność jest
    # częścią formatu), więc pretrenowane modele i ich tokenizer zostają ważne; model dostaje dla nich nowe embeddingi w load_pretrained().
    missing = [t for t in GEOMETRY_TOKENS if tok.convert_tokens_to_ids(t) in (None, tok.unk_token_id)] if geometry else []
    if missing:
        tok.add_tokens(missing, special_tokens=True)
    return tok


def load_pretrained(model_cls, path, tokenizer):
    """
    Wczytuje pretrenowany model i dopasowuje embeddingi do tokenizera: tokeny dopisane na końcu słownika (geometria linkera) dostają nowe, losowo
    zainicjowane wiersze, które uczą się w fine-tuningu (tak jak [E3_x] / [TGT_x] / [POTENCY_x], których pretraining też nie widział).
    Błąd, gdy słowniki różnią się inaczej (np. po przebudowie tokenizera): wtedy trzeba powtórzyć pretraining.
    """
    model = model_cls.from_pretrained(path)
    n_model, n_tok = model.get_input_embeddings().num_embeddings, len(tokenizer)
    if not 0 <= n_tok - n_model <= len(GEOMETRY_TOKENS):
        raise ValueError(f"Rozmiar słownika modelu ({n_model}) różni się od tokenizera ({n_tok}): fine-tuning musi używać TEGO SAMEGO tokenizera co "
                         f"pretraining. Jeśli przebudowałeś tokenizer po pretreningu, powtórz pretraining.")
    if n_tok > n_model:
        print(f"[tokenizer] słownik modelu {n_model} -> {n_tok}: {n_tok - n_model} nowych tokenów (geometria linkera) na końcu, nowe embeddingi.")
        model.resize_token_embeddings(n_tok)
    return model


def make_preprocess(tokenizer, max_in=127, max_tgt=127, keep_text=False):
    """
    Zwraca (add_eos, funkcja_map). Przykłady dłuższe niż limity NIE są obcinane (obcięta kotwica psuje parę
    wejście-target), tylko oznaczane length = -1 i odrzucane przez tokenize_dataset().
    Limity: wejście (bez eos) max_in, target (bez eos) max_tgt.
    keep_text=True: w wyniku zostają też kolumny `input` i `target` (tekst) - potrzebuje ich AugmentedDataset.
    """
    eos_id = tokenizer.eos_token_id

    def add_eos(ids_list):
        # Bez </s> na końcu targetu model nie nauczy się kończyć generacji
        return [ids if ids and ids[-1] == eos_id else list(ids) + [eos_id] for ids in ids_list]

    def seq2seq(examples):
        in_ids = add_eos(tokenizer(examples["input"])["input_ids"])
        lab_ids = add_eos(tokenizer(text_target=examples["target"])["input_ids"])
        bad = [len(a) > max_in + 1 or len(b) > max_tgt + 1 for a, b in zip(in_ids, lab_ids)]
        in_ids = [[eos_id] if x else a for a, x in zip(in_ids, bad)]
        lab_ids = [[eos_id] if x else b for b, x in zip(lab_ids, bad)]
        out = {
            "input_ids": in_ids,
            "attention_mask": [[1] * len(a) for a in in_ids],
            "labels": lab_ids,
            "length": [-1 if x else len(a) + len(b) for a, b, x in zip(in_ids, lab_ids, bad)],
        }
        if keep_text:
            out.update(input=list(examples["input"]), target=list(examples["target"]))
        return out

    return add_eos, seq2seq


# Zwarte typy (int32/int8 zamiast int64) -> ~3x mniejszy plik arrow, więc cały zbiór lepiej mieści się w RAM
_FEATURES = Features({"input_ids": Sequence(Value("int32")), "attention_mask": Sequence(Value("int8")),
                      "labels": Sequence(Value("int32")), "length": Value("int32")})


_FEATURES_TEXT = Features({**_FEATURES, "input": Value("string"), "target": Value("string")})


def tokenize_dataset(raw, process_fn, num_proc, name, keep_text=False):
    """Tokenizacja zbioru z kolumnami input/target + odrzucenie zbyt długich przykładów (z raportem).
    keep_text musi się zgadzać z make_preprocess(keep_text=...)."""
    ds = raw.map(process_fn, batched=True, remove_columns=raw.column_names,
                 features=_FEATURES_TEXT if keep_text else _FEATURES,
                 num_proc=num_proc if len(raw) > 5000 else 1, desc=f"Tokenizacja {name}")
    lengths = get_lengths(ds)          # length == -1 oznacza przykład ponad limit (patrz make_preprocess)
    bad = int((lengths < 0).sum())
    if bad:
        ds = ds.filter(lambda l: l >= 0, input_columns="length", desc=f"Odrzucanie za długich ({name})")
    print(f"[{name}] odrzucono za długich: {bad:,} z {len(lengths):,} ({100 * bad / max(len(lengths), 1):.2f}%) "
          f"- zamiast obcinać; limity ustawiasz w config.yaml (max_input_tokens itd.)")
    return ds


# ----------------------------------------------------------------------
# Augmentacja SMILES w treningu (fine-tuning)
# ----------------------------------------------------------------------
class AugmentedDataset(Dataset):
    """
    Zbiór treningowy, w którym warhead i ligand E3 w WEJŚCIU dostają w każdym pobraniu przykładu losową notację SMILES
    (ta sama cząsteczka, inna kolejność atomów); target (linker) i tokeny sterujące zostają bez zmian. Model w każdej epoce widzi
    więc te same pary w innej postaci i mniej zapamiętuje konkretny zapis (to samo robi Link-INVENT). Walidacja i test zostają
    kanoniczne. Zbyt długi wariant (ponad limit tokenów) jest zastępowany kanonicznym.
    `ds` pochodzi z tokenize_dataset(..., keep_text=True); `.lengths` (kanoniczne) służą do grupowania batchy po długości.
    """

    def __init__(self, ds, tokenizer, max_in, seed=0):
        self.tok, self.max_in, self.seed = tokenizer, int(max_in), int(seed)
        self.eos = tokenizer.eos_token_id
        self.inputs, self.in_ids, self.labels = ds["input"], ds["input_ids"], ds["labels"]
        self.lengths = get_lengths(ds)
        self._rng = self._rng_pid = None

    def __len__(self):
        return len(self.inputs)

    def _generator(self):
        # własny generator na proces: workery dataloadera są kopiami procesu głównego, więc pid odróżnia ich strumienie losowe
        if self._rng_pid != os.getpid():
            self._rng, self._rng_pid = np.random.default_rng([self.seed, os.getpid()]), os.getpid()
        return self._rng

    def randomize(self, inp):
        """Wejście modelu z losowymi zapisami SMILES warheadu i E3 (inne tokeny bez zmian); bez <SEP> zwraca wejście."""
        cond, warhead, e3 = split_input(inp)
        if warhead is None:
            return inp
        rng = self._generator()
        return " ".join(cond + [random_smiles(warhead, rng)]) + f" <SEP> {random_smiles(e3, rng)}"

    def __getitem__(self, i):
        ids = self.tok(self.randomize(self.inputs[i]))["input_ids"]
        if not ids or ids[-1] != self.eos:
            ids = list(ids) + [self.eos]
        if len(ids) > self.max_in + 1:                      # wariant za długi: wracamy do kanonicznego
            ids = self.in_ids[i]
        return {"input_ids": ids, "attention_mask": [1] * len(ids), "labels": self.labels[i]}


def build_train_dataset(raw, tokenizer, max_in, max_tgt, num_proc, name, augment, seed=0):
    """Zbiór treningowy z kolumnami input/target: z augmentacją SMILES (AugmentedDataset) albo zwykły, tokenizowany jednorazowo."""
    _, process_fn = make_preprocess(tokenizer, max_in, max_tgt, keep_text=augment)
    ds = tokenize_dataset(raw, process_fn, num_proc, name, keep_text=augment)
    return AugmentedDataset(ds, tokenizer, max_in, seed) if augment else ds


def check_position_limits(model, model_type, max_in, max_tgt):
    """Czytelny błąd, gdy limity długości przekraczają liczbę pozycji BART-a (models.py)."""
    if model_type == "bart":
        limit, need = model.config.max_position_embeddings, max(max_in, max_tgt) + 1
        if need > limit:
            raise ValueError(f"Limity długości ({need} tokenów) przekraczają liczbę pozycji modelu bart ({limit}). "
                             f"Zmniejsz max_*_tokens w config.yaml albo zwiększ pozycje w models.py.")
