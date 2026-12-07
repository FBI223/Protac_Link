"""Definicja modelu (inicjalizowany od zera, bez wag pre-trenowanych): BART, 6 + 6 warstw, ok. 47 mln parametrów."""
from transformers import BartConfig, BartForConditionalGeneration

# Klasy do wczytywania zapisanych modeli (from_pretrained).
MODEL_CLASSES = {"bart": BartForConditionalGeneration}


def get_model(model_type, vocab_size, pad_id, bos_id, eos_id):
    """Nowy (nietrenowany) model seq2seq o rozmiarze słownika tokenizera i jego tokenach specjalnych (pad/bos/eos)."""
    if model_type != "bart":
        raise ValueError(f"Nieznany typ modelu: {model_type}. Obsługiwany jest tylko 'bart'.")
    config = BartConfig(
        vocab_size=vocab_size,
        max_position_embeddings=256,                   # BART ma pozycje bezwzględne: dłuższe sekwencje nie zmieszczą się (limity w config.yaml)
        # po 6 warstw kodera i dekodera, 8 głowic uwagi, warstwa ukryta 2048: razem ok. 47 mln parametrów
        encoder_layers=6, encoder_ffn_dim=2048, encoder_attention_heads=8,
        decoder_layers=6, decoder_ffn_dim=2048, decoder_attention_heads=8,
        d_model=512,
        pad_token_id=pad_id, bos_token_id=bos_id, eos_token_id=eos_id,
        # Domyślnie HF zakłada id=2 dla obu; przy własnym tokenizerze to może być zupełnie inny token
        decoder_start_token_id=eos_id,
        forced_eos_token_id=eos_id,
    )
    return BartForConditionalGeneration(config)
