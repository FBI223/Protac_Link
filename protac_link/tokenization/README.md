# tokenization: tokenizer BPE

Jeden tokenizer BPE (słownik 5000) wspólny dla pretrainingu i fine-tuningu, zapisany w `tokenizer_bpe/`.

| Skrypt (`python -m protac_link.tokenization.<nazwa>`) | Rola |
|---|---|
| `build_tokenizers` | buduje tokenizer: losowa próbka pretrainingu + unikalne „słowa” z **train** fine-tuningu + pełny alfabet SMILES. Parametry: `config.yaml → tokenizer` (`sample_rows`, `bpe_vocab_size`, `seed`) |
| `check_tokens [ułamek]` | diagnostyka: pokrycie fine-tuningu przez pretraining, brak `<unk>`, długości w tokenach, tokeny niewidziane w pretreningu, zakres `[L_n]` |

Tokeny specjalne (pad/bos/eos/unk/`<SEP>`, `[L_n]`, `[LINK_x]`, `[SPAN_n]`, `[E3_x]`, `[TGT_x]`) powstają przy budowie i mają stałą kolejność;
zarezerwowane tokeny zostały zachowane, żeby identyfikatory zgadzały się z istniejącymi modelami. `[POTENCY_HIGH/MED/LOW/UNK]` (ids 88-91) są teraz używane
(kubełek DC50, tylko fine-tuning; `data.finetune_conditioning.use_potency_token`), więc dodanie tokenu potencji nie wymagało przebudowy tokenizera ani nowego pretreningu;
`[MW_*]` i `[LOGP_*]` nadal są nieużywane.

Tokeny geometrii linkera (`[DIST_n]`, `[ANG_x]`, `[SHAPE_x]`, 25 sztuk, lista `GEOMETRY_TOKENS` w `common/protac_format.py`) NIE mają zarezerwowanych miejsc i **nie ma ich w `ALL_SPECIAL`**:
tokenizer i pretraining zostają bez zmian. Zamiast przebudowywać tokenizer (zmieniłoby to identyfikatory i unieważniło pretrenowane modele), `train_utils.load_tokenizer` dopisuje je
**na końcu** słownika (ids 5000-5024, stała kolejność), a `load_pretrained` rozszerza o nie embeddingi modelu (nowe wiersze uczą się w fine-tuningu, jak `[E3_x]`, `[TGT_x]`
i `[POTENCY_x]`, których pretraining też nie widział). `pretrain.py` ładuje tokenizer bez nich, więc pretrenowane modele zostają ze słownikiem 5000. Wyjątek (opcja na przyszłość,
domyślnie wyłączona): przy `data.pretrain_geometry.enabled: true` pretraining uczy się na pliku z tokenami geometrii i dostaje słownik 5025.

**Uwaga:** przebudowanie tokenizera zmienia identyfikatory i **unieważnia** pretrenowane modele. Nie uruchamiaj
`build_tokenizers` bez powtórzenia pretrainingu. Val i test nie wpływają na słownik.
