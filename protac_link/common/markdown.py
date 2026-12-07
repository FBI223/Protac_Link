"""Tabele Markdown do raportów. Osobny moduł bez ciężkich zależności (torch/transformers), żeby używały go też skrypty statystyk."""


def md_table(header, rows):
    """Nagłówek (lista nazw) i wiersze (listy komórek) -> tabela Markdown jako tekst."""
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    lines += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(lines)


def df_to_md(df):
    """DataFrame -> tabela Markdown (liczby zaokrąglone, kolumna `lr` w notacji naukowej)."""
    def cell(col, v):
        if col == "lr":
            return f"{v:g}"
        if isinstance(v, float):
            return f"{v:.3f}" if abs(v) < 10 else f"{v:.1f}"
        return str(v)
    return md_table(list(df.columns), [[cell(c, r[c]) for c in df.columns] for _, r in df.iterrows()])
