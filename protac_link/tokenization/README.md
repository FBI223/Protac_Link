# tokenization: tokenizer BPE

Jeden tokenizer BPE (słownik 5000) wspólny dla pretrainingu i fine-tuningu, zapisany w `tokenizer_bpe/`.

| Skrypt (`python -m protac_link.tokenization.<nazwa>`) | Rola |
|---|---|
| `build_tokenizers` | buduje tokenizer: losowa próbka pretrainingu + unikalne „słowa” z **train** fine-tuningu + pełny alfabet SMILES. Parametry: `config.yaml → tokenizer` (`sample_rows`, `bpe_vocab_size`, `seed`) |
| `check_tokens [ułamek]` | diagnostyka: pokrycie fine-tuningu przez pretraining, brak `<unk>`, długości w tokenach, tokeny niewidziane w pretreningu, zakres `[L_n]` |

Tokeny specjalne (pad/bos/eos/unk/`<SEP>`, `[L_n]`, `[LINK_x]`, `[SPAN_n]`, `[E3_x]`, `[TGT_x]`) powstają przy budowie i mają stałą kolejność;
dodatkowe zarezerwowane tokeny (POTENCY/MW/LOGP) zostały zachowane, żeby identyfikatory zgadzały się z istniejącymi modelami.

**Uwaga:** przebudowanie tokenizera zmienia identyfikatory i **unieważnia** pretrenowane modele. Nie uruchamiaj
`build_tokenizers` bez powtórzenia pretrainingu. Val i test nie wpływają na słownik.
