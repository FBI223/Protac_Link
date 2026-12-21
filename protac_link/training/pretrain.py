"""
Pełny pretraining modeli (z training.models w config.yaml) na DATASETS/pretraining_dataset.csv (ogólna chemia ChEMBL).

Wejście:  DATASETS/pretraining_dataset.csv (data/data_prep.py), tokenizer_<nazwa>/ (tokenization/build_tokenizers.py)
Wyjście:  pretrained_models/<model>_<tokenizer>_pretrained/   (model końcowy; używa go finetune.py)
          pretrained_models/<model>_<tokenizer>_checkpoints/  (checkpointy pośrednie, można kasować po treningu)
Parametry: config.yaml -> training.pretraining (batch, limity długości, epoki, LR, liczba danych...), a learning rate
uczenia (w tym LR: training.pretraining.learning_rate).

Uruchomienie: przyciskiem Run w PyCharm (ustawienia poniżej) albo z korzenia projektu:  python -m protac_link.training.pretrain
Przerwany trening można wznowić: ponowne uruchomienie pomija modele z gotowym wynikiem (SKIP_FINISHED) i kontynuuje
przerwany model od ostatniego checkpointu (RESUME).
"""
import math
import os

from datasets import load_dataset
from transformers.trainer_utils import get_last_checkpoint

# ----------------------------------------------------------------------
# USTAWIENIA (reszta parametrów w config.yaml -> training.pretraining i training.models)
# ----------------------------------------------------------------------
ONLY = []              # które modele trenować (podciągi nazw, np. ["bart"]); [] = wszystkie z config.yaml
SKIP_FINISHED = True   # True = pomiń model, który ma już gotowy katalog <model>_pretrained/ (False = trenuj od nowa)
RESUME = True          # True = wznów przerwany trening od ostatniego checkpointu z <model>_checkpoints/ (jeśli jest)
EVAL_STEPS = 2000      # co ile kroków liczyć eval loss i zapisywać checkpoint
LOGGING_STEPS = 100    # co ile kroków logować train loss

from protac_link.common.config import abspath, load_config, pretrain_path
from protac_link.training.models import get_model
from protac_link.training.train_utils import (LengthBucketTrainer, batch_plan, check_position_limits, free_memory,
                                              get_lengths, length_limits, load_tokenizer, make_collator,
                                              make_preprocess, make_training_args, molecule_margin, resolve_count,
                                              split_by_molecule, tokenize_dataset)


def split_raw(raw, pt, margin):
    """Zbiór train i mały zbiór eval do lossu; eval to bloki całych cząsteczek, których nie ma w train (split_by_molecule)."""
    n_eval = resolve_count(pt.get("eval_samples", 20_000), len(raw))
    n_train = resolve_count(pt.get("max_train_samples"), len(raw) - n_eval)
    train_idx, eval_idx = split_by_molecule(len(raw), n_eval, n_train, pt.get("seed", 42), margin)
    return raw.select(train_idx), raw.select(eval_idx)


def main():
    config = load_config()                                       # wszystkie parametry z config.yaml (training.pretraining i training.models)
    train_cfg = config["training"]
    pt = train_cfg["pretraining"]
    seed, epochs = pt.get("seed", 42), pt.get("epochs", 1)
    output_dir = abspath(train_cfg.get("pretrained_dir", "pretrained_models"))
    os.makedirs(output_dir, exist_ok=True)

    # plik pretrainingu wczytujemy raz (datasets mapuje go na dysk, więc nie zajmuje całej pamięci); wspólny dla wszystkich modeli
    raw = load_dataset("csv", data_files=pretrain_path(config), split="train")      # z tokenami geometrii, gdy data.pretrain_geometry.enabled
    print(f"Surowy dataset: {len(raw):,} przykładów")
    raw_train, raw_eval = split_raw(raw, pt, molecule_margin(config))
    print(f"Używam: train={len(raw_train):,}, eval={len(raw_eval):,}")

    for run in train_cfg["models"]:                              # po kolei każdy model z configu
        model_type, tok_type = run["type"], run["tokenizer"]
        run_name = f"{model_type}_{tok_type}"
        final_dir = os.path.join(output_dir, f"{run_name}_pretrained")
        if ONLY and not any(o in run_name for o in ONLY):
            continue
        if SKIP_FINISHED and os.path.exists(os.path.join(final_dir, "model.safetensors")):
            print(f"[{run_name}] pretraining już gotowy ({final_dir}) - pomijam (SKIP_FINISHED = False wymusza trening od nowa)")
            continue
        print(f"\n{'=' * 60}\nRozpoczynam pre-training: {run_name}\n{'=' * 60}")

        # tokenizacja BEZ obcinania: przykłady dłuższe niż limity są odrzucane (obcięta kotwica psułaby parę wejście-cel)
        # domyślnie pretraining NIE zna tokenów geometrii linkera (słownik 5000; dopisze je dopiero fine-tuning, load_pretrained); tylko przy
        # data.pretrain_geometry.enabled słownik jest rozszerzony o nie na końcu (model ze słownikiem o 25 większym)
        tokenizer = load_tokenizer(tok_type, geometry=bool((config["data"].get("pretrain_geometry") or {}).get("enabled", False)))
        max_in, max_tgt = length_limits(pt, run)
        _, process_fn = make_preprocess(tokenizer, max_in, max_tgt)
        num_proc = pt.get("num_proc", 16)
        train_ds = tokenize_dataset(raw_train, process_fn, num_proc, f"train {run_name}")
        eval_ds = tokenize_dataset(raw_eval, process_fn, num_proc, f"eval {run_name}")

        # model inicjalizowany od zera (losowe wagi); rozmiar słownika i id tokenów specjalnych z tokenizera
        model = get_model(model_type, len(tokenizer), tokenizer.pad_token_id, tokenizer.bos_token_id, tokenizer.eos_token_id)
        check_position_limits(model, model_type, max_in, max_tgt)

        # efektywny batch = batch na kartę x akumulacja gradientu; przy braku pamięci zmniejsz per_device_batch_size w configu
        pdb, accum, eff_bs = batch_plan(pt.get("batch_size", 512), run.get("per_device_batch_size", pt.get("per_device_batch_size", 256)))
        total_steps = math.ceil(len(train_ds) / eff_bs) * epochs
        warmup_steps = max(1, int(float(pt.get("warmup_ratio", 0.03)) * total_steps))   # nowe transformers nie mają warmup_ratio
        print(f"[{run_name}] batch: {pdb} na kartę x akumulacja {accum} = efektywny {eff_bs} | "
              f"kroków łącznie: {total_steps:,}, warmup: {warmup_steps:,}")

        # ustawienia Trainera: ewaluacja i zapis co EVAL_STEPS kroków
        args = make_training_args(
            os.path.join(output_dir, f"{run_name}_checkpoints"),
            lr=float(pt.get("learning_rate", 3e-4)),
            scheduler=pt.get("lr_scheduler", "cosine"), warmup_steps=warmup_steps, per_device_batch=pdb, accum=accum,
            eval_batch=pt.get("eval_batch_size", 256), weight_decay=float(pt.get("weight_decay", 0.01)), epochs=epochs,
            workers=pt.get("dataloader_num_workers", 6), seed=seed,
            eval_strategy="steps", eval_steps=EVAL_STEPS, save_steps=EVAL_STEPS,
            logging_steps=LOGGING_STEPS, save_total_limit=2)
        # Trainer z batchami o podobnej długości (mniej paddingu = szybszy trening i mniej pamięci)
        trainer = LengthBucketTrainer(
            train_lengths=get_lengths(train_ds) if pt.get("length_bucketing", True) else None,
            model=model, args=args, train_dataset=train_ds, eval_dataset=eval_ds,
            processing_class=tokenizer, data_collator=make_collator(tokenizer, model))
        # wznowienie: ostatni zapisany checkpoint (model, optymalizator, scheduler i licznik kroków); brak = trening od początku
        last = get_last_checkpoint(args.output_dir) if RESUME and os.path.isdir(args.output_dir) else None
        print(f"[{run_name}] {'wznawiam z ' + last if last else 'start od początku'}")
        trainer.train(resume_from_checkpoint=last)
        trainer.save_model(final_dir)
        print(f"[{run_name}] Trening zakończony. Model zapisano w: {final_dir}")

        # zwalniamy pamięć GPU i RAM przed kolejnym modelem
        del trainer, model, train_ds, eval_ds
        free_memory()


if __name__ == "__main__":
    main()
