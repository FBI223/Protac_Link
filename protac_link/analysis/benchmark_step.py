"""
Diagnostyka wolnego treningu: mierzy osobno (1) środowisko GPU/PyTorch, (2) czystą prędkość GPU na macierzach,
(3) dataloader na prawdziwych danych, (4) krok treningowy modelu na prawdziwym batchu. Wniosek: czy wąskim gardłem jest GPU, czy dane.

Uruchomienie z korzenia projektu (kilkadziesiąt sekund):
    python -m protac_link.analysis.benchmark_step                      # bart, batch 512
    python -m protac_link.analysis.benchmark_step --batch 256
"""
import argparse
import time

import pandas as pd
import torch
from datasets import Dataset
from torch.utils.data import DataLoader

from protac_link.common.config import abspath, load_config
from protac_link.training.models import get_model
from protac_link.training.train_utils import USE_CUDA, load_tokenizer, make_collator, make_preprocess

# --- argumenty wiersza poleceń (wszystkie opcjonalne) ---
ap = argparse.ArgumentParser()
ap.add_argument("--model", default="bart", choices=["bart"])
ap.add_argument("--tokenizer", default="bpe")
ap.add_argument("--batch", type=int, default=512)
ap.add_argument("--steps", type=int, default=8)
ap.add_argument("--rows", type=int, default=50000)
ap.add_argument("--workers", type=int, default=None)
args = ap.parse_args()

cfg = load_config()
# liczba procesów dataloadera: z linii poleceń albo z config.yaml (training.pretraining.dataloader_num_workers)
workers = args.workers if args.workers is not None else cfg["training"]["pretraining"].get("dataloader_num_workers", 6)
dev = torch.device("cuda" if USE_CUDA else "cpu")
# GPU działa asynchronicznie: przed odczytem czasu trzeba poczekać na zakończenie obliczeń (na CPU nic nie robimy)
sync = torch.cuda.synchronize if USE_CUDA else (lambda: None)

print("=" * 60, "\n1. ŚRODOWISKO")
print(f"torch {torch.__version__} | CUDA (build): {torch.version.cuda} | CUDA dostępna: {USE_CUDA}")
if USE_CUDA:
    cap, arch = torch.cuda.get_device_capability(), torch.cuda.get_arch_list()
    print(f"GPU: {torch.cuda.get_device_name()} | capability: sm_{cap[0]}{cap[1]} | pamięć: "
          f"{torch.cuda.get_device_properties(0).total_memory / 2 ** 30:.1f} GB")
    print(f"architektury skompilowane w tej wersji torch: {arch}")
    if f"sm_{cap[0]}{cap[1]}" not in arch:
        print(f"!!! UWAGA: brak sm_{cap[0]}{cap[1]} w torch - to najpewniej zbyt stara wersja PyTorch dla tej karty "
              f"(RTX 50xx wymaga wersji z CUDA 12.8+). Kernele mogą działać bardzo wolno albo przez PTX.")
else:
    print("!!! UWAGA: PyTorch nie widzi GPU - trening idzie na CPU.")

if USE_CUDA:
    print("=" * 60, "\n2. MACIERZE (czysta moc GPU)")
    n = 4096                                            # mnożenie dwóch macierzy 4096x4096; liczymy TFLOPS = bilion operacji/s
    for name, dtype, tf32 in [("bf16", torch.bfloat16, False), ("fp32+tf32", torch.float32, True)]:
        torch.backends.cuda.matmul.allow_tf32 = tf32
        a, b = (torch.randn(n, n, device=dev, dtype=dtype) for _ in range(2))
        for _ in range(3):                              # rozgrzewka (kompilacja kerneli, alokacje)
            a @ b
        sync()
        t = time.time()
        for _ in range(20):
            a @ b
        sync()
        print(f"{name:10s}: {2 * n ** 3 / ((time.time() - t) / 20) / 1e12:6.1f} TFLOPS")

print("=" * 60, "\n3. DATALOADER (prawdziwe dane, prawdziwy kolator)")
# prawdziwa ścieżka danych: wczytanie, tokenizacja, kolator i dataloader, tak jak w treningu
tok = load_tokenizer(args.tokenizer)
df = pd.read_csv(abspath(cfg["data"]["pretrain_data"]), nrows=args.rows)
_, process_fn = make_preprocess(tok)
ds = Dataset.from_dict({"input": df["input"].tolist(), "target": df["target"].tolist()})
ds = ds.map(process_fn, batched=True, remove_columns=["input", "target", ], desc="Tokenizacja")
ds = ds.filter(lambda l: l >= 0, input_columns="length").remove_columns("length")
model = get_model(args.model, len(tok), tok.pad_token_id, tok.bos_token_id, tok.eos_token_id)
dl = DataLoader(ds, batch_size=args.batch, shuffle=True, collate_fn=make_collator(tok, model), num_workers=workers,
                persistent_workers=workers > 0, prefetch_factor=4 if workers > 0 else None, pin_memory=USE_CUDA)
it = iter(dl)
t = time.time()
first = next(it)                                      # pierwszy batch trwa dłużej (start workerów) - mierzymy osobno
t_first = time.time() - t
times, shapes = [], []
for _ in range(min(args.steps, len(dl) - 1)):
    t = time.time()
    batch = next(it)
    times.append(time.time() - t)
    shapes.append((batch["input_ids"].shape[1], batch["labels"].shape[1]))
data_s = sum(times) / max(len(times), 1)
print(f"workery: {workers} | pierwszy batch: {t_first:.2f} s | kolejne: {data_s:.3f} s/batch")
print(f"kształt batcha (długość wejścia, długość etykiet): {shapes[:4]}")

print("=" * 60, f"\n4. KROK TRENINGOWY ({args.model}, batch {args.batch}, kształt jak wyżej)")
model = model.to(dev)
# krok treningowy na jednym, już gotowym batchu: wyłącznie GPU, bez udziału dataloadera
opt = torch.optim.AdamW(model.parameters(), lr=1e-4, fused=USE_CUDA)
batch = {k: v.to(dev) for k, v in first.items()}
if USE_CUDA:
    torch.cuda.reset_peak_memory_stats()


def step():
    with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=USE_CUDA):
        loss = model(**batch).loss
    loss.backward()
    opt.step()
    opt.zero_grad(set_to_none=True)


for _ in range(2):   # rozgrzewka
    step()
sync()
t = time.time()
n_steps = 5 if USE_CUDA else 2
for _ in range(n_steps):
    step()
sync()
step_s = (time.time() - t) / n_steps
mem = torch.cuda.max_memory_allocated() / 2 ** 30 if USE_CUDA else 0
print(f"czas kroku (sam GPU, bez dataloadera): {step_s:.3f} s | szczytowa pamięć: {mem:.1f} GB")

print("=" * 60, "\nWNIOSKI")
# porównanie: co wolniejsze - krok GPU czy przygotowanie batcha? To jest wąskie gardło treningu
print(f"GPU: {step_s:.3f} s/krok | dane: {data_s:.3f} s/batch  -> wąskie gardło: "
      f"{'DATALOADER (dane)' if data_s > step_s * 1.2 else 'GPU / PyTorch'}")
print(f"Szacunek 1 mln próbek: {1_000_000 / args.batch * max(step_s, data_s) / 60:.0f} min")
