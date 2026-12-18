"""Script-level language tag per block, from Unicode letter counts (no model, no lexicon).

bn = Bengali script >= 80 % of letters; en = Latin script >= 80 % (romanized Bengali is NOT told apart from English in v1:
no detector with a measured gain exists yet); bn+en = both scripts >= 20 %; und = fewer than 3 letters or another script.
"""

from __future__ import annotations

import unicodedata


def _script(ch: str) -> str | None:
    o = ord(ch)
    if 0x0980 <= o <= 0x09FF:
        return "Beng" if unicodedata.category(ch)[0] in "LM" else None
    if ch.isalpha():
        if o < 0x0250 or 0x1E00 <= o <= 0x1EFF:
            return "Latn"
        return "Other"
    return None


def tag(text: str) -> str:
    n = {"Beng": 0, "Latn": 0, "Other": 0}
    for ch in text:
        s = _script(ch)
        if s:
            n[s] += 1
    tot = sum(n.values())
    if tot < 3:
        return "und"
    b, l = n["Beng"] / tot, n["Latn"] / tot
    if b >= 0.8:
        return "bn"
    if l >= 0.8:
        return "en"
    if b >= 0.2 and l >= 0.2:
        return "bn+en"
    return "und"
