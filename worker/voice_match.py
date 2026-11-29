"""Porovnání otisků mluvčích (pyannote embeddingy) s profily hlasů. Jen stdlib (běží pod systémovým Pythonem)."""
import math

MATCH_MIN = 0.70      # minimální cosine nejlepší osoby
MATCH_MARGIN = 0.10   # minimální náskok před druhou osobou / druhým mluvčím
MIN_SPEECH_S = 8.0    # min. řeči mluvčího pro pokus o rozpoznání
MIN_SAMPLE_S = 20.0   # min. řeči pro uložení vzorku do profilu
UNLIKE_MAX = 0.50     # strop podobnosti s jinou osobou při ukládání vzorku


def cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0


def valid_emb(e) -> bool:
    """Neprázdný seznam konečných čísel s nenulovou normou."""
    if not isinstance(e, (list, tuple)) or not e:
        return False
    try:
        if not all(isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) for x in e):
            return False
    except TypeError:
        return False
    return any(x != 0 for x in e)


def score_table(cands: dict[str, list[float]], profiles: dict[str, list[dict]]) -> dict[str, dict[str, float]]:
    """spk → {jméno: max cosine přes vzorky}; neplatné/rozměrově odlišné vzorky se ignorují."""
    table: dict[str, dict[str, float]] = {}
    for spk, emb in cands.items():
        row: dict[str, float] = {}
        if not valid_emb(emb):
            table[spk] = row
            continue
        for name, samples in profiles.items():
            scores = [cosine(emb, s["emb"]) for s in samples
                      if isinstance(s, dict) and valid_emb(s.get("emb")) and len(s["emb"]) == len(emb)]
            if scores:
                row[name] = max(scores)
        table[spk] = row
    return table


def match_speakers(table: dict[str, dict[str, float]], min_score: float = MATCH_MIN,
                   margin: float = MATCH_MARGIN) -> dict[str, tuple[str, float]]:
    """spk → (jméno, skóre) jen pro rozpoznané. Řádková pravidla, pak řešení konfliktů ve sloupci."""
    groups: dict[str, list[tuple[str, float]]] = {}
    for spk, row in table.items():
        ranked = sorted(row.items(), key=lambda kv: kv[1], reverse=True)
        if not ranked:
            continue
        best = ranked[0][1]
        second = ranked[1][1] if len(ranked) > 1 else 0.0
        if best < min_score or best - second < margin:
            continue
        groups.setdefault(ranked[0][0], []).append((spk, best))
    out: dict[str, tuple[str, float]] = {}
    for name, members in groups.items():
        members.sort(key=lambda m: m[1], reverse=True)
        if len(members) == 1 or members[0][1] - members[1][1] >= margin:
            out[members[0][0]] = (name, members[0][1])
    return out


def add_sample(profiles: dict, name: str, sample: dict) -> bool:
    """Přidá vzorek osobě; False, když (rid, spk) už u jména je."""
    lst = profiles.setdefault(name, [])
    key = (sample.get("rid"), sample.get("spk"))
    if any((s.get("rid"), s.get("spk")) == key for s in lst):
        return False
    lst.append(sample)
    return True
