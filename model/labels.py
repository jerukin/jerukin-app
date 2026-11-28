"""Konversi caption teks dataset -> label kelas.

Dataset berisi caption bebas (45+ variasi), bukan label kelas. Di sini caption
dipetakan ke 3 kelas dengan aturan keyword. Prioritas: rotten > unripe > ripe.
Jika satu foto berisi banyak jeruk dan ada yang busuk, dianggap 'rotten'.
"""
import re

CLASSES = ["unripe", "ripe", "rotten"]

ROTTEN_KW = ("rot", "damaged", "fungus", "bad ", "overripe")


def is_orange(text: str) -> bool:
    """Foto non-jeruk (mis. pisang di test set) dibuang."""
    return "orange" in text.lower()


def caption_to_label(text: str) -> str:
    t = text.lower().strip() + " "
    if any(k in t for k in ROTTEN_KW):
        return "rotten"
    if re.search(r"\bunripe\b", t):
        return "unripe"
    return "ripe"  # 'ripe', 'good orange', atau jeruk matang dengan bercak ringan
