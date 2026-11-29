"""Voice Inbox – ruční správa hlasových profilů (krok 2). Spouští Claude na pokyn autora; jen stdlib (C:\\Python313).

  voices.py assign <rid> <jméno> (--label "<návěstí>" | --at m:ss) [--force]   tento mluvčí je <jméno>
  voices.py forget <jméno> <rid>                                                odebere vzorek z profilu
  voices.py list                                                                osoby, vzorky, matice skóre
  voices.py rescan [--dry-run]                                                  nerozpoznané mluvčí znovu proti profilům

Společné volby (před příkazem): --state-dir --vault --voices (výchozí hodnoty jako worker).
Výstup: řádky `VOICES_WARN …`, poslední řádek `VOICES_OK …` (exit 0) nebo `VOICES_FAIL <důvod>` (exit 1).
Zápisy `assign` v tomto pořadí, každý idempotentní (opakované `assign` po pádu dokončí zbytek):
voices.json → embeddings/<rid>.json → transkript → poznámka. Zápisy jsou pod mutexem workeru.
`rescan` po pádu dokončí `assign --label` (rescan už přejmenované mluvčí znovu nevidí).
"""
from __future__ import annotations

import argparse
import ctypes
import datetime as dt
import json
import re
import sys
import time
from collections import Counter
from pathlib import Path

import voice_inbox_worker as w
import voice_match as vm

REPLICA_RE = re.compile(r"^\*\*(.+?)\*\* \(((?:\d+:)?\d+:\d\d)\):", re.M)
COVER_MIN = 0.8      # podíl replik návěstí, které musí začínat v úseku téhož mluvčího
TIME_TOL_S = 1.0     # časy replik jsou zaokrouhlené na sekundy
RID_RE = re.compile(r"^\d{8}-\d{6}(-[a-z0-9]{1,8})?$")


class Fail(Exception):
    """Důvod selhání = text za `VOICES_FAIL `."""


def warn(msg: str) -> None:
    print("VOICES_WARN " + msg, flush=True)


def parse_time(s: str) -> float:
    """`m:ss` nebo `h:mm:ss` → sekundy."""
    parts = [int(p) for p in s.strip().split(":")]
    if not 2 <= len(parts) <= 3 or any(p < 0 for p in parts):
        raise ValueError(s)
    sec = 0
    for p in parts:
        sec = sec * 60 + p
    return float(sec)


def speaker_at(turns: list[dict], t: float, tol: float = 0.0) -> str | None:
    """Mluvčí, jehož úsek pokrývá čas t; s tol i nejbližší úsek do tol sekund."""
    for u in turns:
        if u["start"] <= t <= u["end"]:
            return u["speaker"]
    if tol:
        gap, spk = min(((max(u["start"] - t, t - u["end"]), u["speaker"]) for u in turns), default=(None, None))
        if gap is not None and gap <= tol:
            return spk
    return None


def replica_starts(transcript: str) -> dict[str, list[float]]:
    """návěstí → časy začátků jeho replik (prázdné u prostého přepisu)."""
    out: dict[str, list[float]] = {}
    for m in REPLICA_RE.finditer(transcript):
        out.setdefault(m.group(1), []).append(parse_time(m.group(2)))
    return out


def map_labels_by_times(transcript: str, turns: list[dict]) -> dict[str, str]:
    """návěstí → spk; jen když ≥ 80 % replik návěstí začíná v úseku téhož mluvčího (mapování podle času, ne pořadí)."""
    out: dict[str, str] = {}
    for label, starts in replica_starts(transcript).items():
        votes = Counter(s for s in (speaker_at(turns, t, TIME_TOL_S) for t in starts) if s)
        if votes:
            spk, n = votes.most_common(1)[0]
            if n / len(starts) >= COVER_MIN:
                out[label] = spk
    return out


def _try_mutex():
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.CreateMutexW.restype = ctypes.c_void_p
    k32.CloseHandle.argtypes = [ctypes.c_void_p]
    h = k32.CreateMutexW(None, False, "Local\\voice_inbox_worker")
    if not h:
        return None
    if ctypes.get_last_error() == 183:  # ERROR_ALREADY_EXISTS: handle zavřít, jinak by mutex nikdy nezanikl
        k32.CloseHandle(h)
        return None
    return h


def wait_mutex(timeout_s: float = 600, poll_s: float = 5):
    """Počká na mutex workeru (max. timeout_s); handle se drží do konce procesu. Jinak Fail("busy")."""
    deadline = time.monotonic() + timeout_s
    while True:
        h = _try_mutex()
        if h:
            return h
        if time.monotonic() >= deadline:
            raise Fail("busy")
        time.sleep(poll_s)


def read_text(path: Path) -> str:
    return path.read_bytes().decode("utf-8")  # bez převodu CRLF


def write_json(path: Path, data) -> None:
    w.atomic_write(path, json.dumps(data, ensure_ascii=False, indent=1))


def load_emb(sd: Path, rid: str) -> dict | None:
    p = sd / "embeddings" / f"{rid}.json"
    if not p.exists():
        return None
    try:
        data = json.loads(p.read_text("utf-8"))
        if isinstance(data.get("speakers"), dict) and isinstance(data.get("turns"), list):
            return data
    except (OSError, ValueError, AttributeError):
        pass
    raise Fail("embeddings: poškozený soubor")


def load_profiles(path: Path) -> dict:
    try:
        return w.load_profiles(path)
    except (OSError, ValueError) as e:
        raise Fail(f"voices-json: {e}") from e


def rediarize(it: dict, transcript: str) -> dict:
    """Nahrávka před krokem 2: znovu diarizovat archivované audio; návěstí transkriptu → mluvčí podle časů."""
    archive = Path(it["archive"]) if it.get("archive") else None
    if not archive or not archive.exists():
        raise Fail("no-audio")
    diar = w.diarize(archive, it.get("duration") or 0)
    if diar is None:
        raise Fail("diarize")
    turns, embs = diar["turns"], diar.get("embeddings") or {}
    claims = Counter(map_labels_by_times(transcript, turns).values())
    label_of = {spk: label for label, spk in map_labels_by_times(transcript, turns).items() if claims[spk] == 1}
    sec = w.speech_seconds(turns)
    speakers = {}
    for spk in sorted({t["speaker"] for t in turns} | set(embs)):
        mine = [t["start"] for t in turns if t["speaker"] == spk]
        label = label_of.get(spk)
        speakers[spk] = {"emb": embs[spk] if vm.valid_emb(embs.get(spk)) else None,
                         "speech_s": round(sec.get(spk, 0.0), 1), "label": label, "orig_label": label,
                         "score": None, "manual": False, "first_s": min(mine) if mine else 0.0}
    return {"turns": turns, "speakers": speakers}


def resolve_speaker(data: dict, a: argparse.Namespace, name: str, transcript: str, fresh: bool) -> str:
    speakers = data["speakers"]
    has_text = bool(replica_starts(transcript))
    if a.at is not None:
        try:
            spk = speaker_at(data["turns"], parse_time(a.at))
        except ValueError as e:
            raise Fail(f"bad-time: {a.at}") from e
        if spk is None or spk not in speakers:
            raise Fail("no-speaker-at")
        if speakers[spk].get("label") is None and (has_text or any(r.get("orig_label") for r in speakers.values())):
            raise Fail("no-text")  # mluvčí bez replik v přepisu (duch)
        return spk
    by_pos = sorted(speakers, key=lambda k: speakers[k].get("first_s", 0))
    hit = [k for k in by_pos if speakers[k].get("label") == a.label]
    if not hit:  # opakované spuštění: návěstí už bylo přejmenováno na <jméno> → původní návěstí
        hit = [k for k in by_pos if speakers[k].get("orig_label") == a.label and speakers[k].get("label") == name]
    if hit:
        return hit[0]
    if fresh and not has_text:
        raise Fail("needs-at")
    if fresh and a.label in replica_starts(transcript):
        raise Fail("ambiguous")
    labels = [r["label"] for r in speakers.values() if r.get("label")]
    warn("labels: " + (", ".join(labels) or "(žádná)"))
    raise Fail("unknown-label")


def rewrite_texts(sd: Path, vault: Path, rid: str, it: dict, rename_from: str | None, name: str) -> bool:
    """Kroky 3–4 přejmenování: transkript, pak poznámka (+ `voices:`). False = poznámka nenalezena."""
    tx_path = sd / "transcripts" / f"{rid}.txt"
    transcript = read_text(tx_path) if tx_path.exists() else ""
    if rename_from and transcript:
        new_t, _ = vm.relabel_note(transcript, rename_from, name)
        if new_t != transcript:
            w.atomic_write(tx_path, new_t)
    note = Path(it["note"]) if it.get("note") and Path(it["note"]).exists() else w.find_note(vault, rid)
    if note is None:
        return False
    text = read_text(note)
    new_n, checks = vm.relabel_note(text, rename_from, name) if rename_from else (text, [])
    new_n = vm.set_voices_frontmatter(new_n, w.load_voices(sd, rid))
    if new_n != text:
        w.atomic_write(note, new_n)
    for line in checks:
        warn("check: " + line)
    return True


def cmd_assign(a: argparse.Namespace) -> str:
    sd, name = Path(a.state_dir), a.name.strip()
    if not RID_RE.match(a.rid):
        raise Fail("unknown-rid")
    if not name or not (a.label or a.at):
        raise Fail("usage")
    wait_mutex()
    st = w.State(sd / "state.json")
    it = st.items.get(a.rid)
    if not it:
        raise Fail("unknown-rid")
    tx_path = sd / "transcripts" / f"{a.rid}.txt"
    transcript = read_text(tx_path) if tx_path.exists() else ""
    data = load_emb(sd, a.rid)
    fresh = data is None
    if fresh:
        data = rediarize(it, transcript)
    spk = resolve_speaker(data, a, name, transcript, fresh)
    rec = data["speakers"][spk]
    old = rec.get("label")
    if any(r.get("label") == name for k, r in data["speakers"].items() if k != spk):
        raise Fail("name-taken")
    rename_from = old if old != name else rec.get("orig_label")  # už přiřazeno → přejmenovat z původního návěstí
    if rename_from == name:
        rename_from = None
    if rename_from and any(r.get("label") == rename_from for k, r in data["speakers"].items() if k != spk):
        rename_from = None  # původní návěstí už legitimně nese jiný mluvčí (po záměně) → cizí repliky nepřepisovat

    voices_path = Path(a.voices)
    profiles = load_profiles(voices_path)
    emb = rec.get("emb")
    key = (a.rid, spk)
    known = any((s.get("rid"), s.get("spk")) == key for s in profiles.get(name, []))
    sample_ok = vm.valid_emb(emb) and (rec.get("speech_s") or 0) >= vm.MIN_SAMPLE_S
    if not sample_ok:
        warn("sample-too-short")
    elif not known and profiles.get(name) and not a.force:
        row = vm.score_table({spk: emb}, {name: profiles[name]})[spk]
        if row and row[name] < vm.UNLIKE_MAX:
            raise Fail("unlike-profile")

    # 1) voices.json – vzorek (rid, spk) patří jen jedné osobě (oprava záměny nenechá vzorek u staré)
    changed = False
    for other in [n for n in profiles if n != name]:
        kept = [s for s in profiles[other] if (s.get("rid"), s.get("spk")) != key]
        if len(kept) != len(profiles[other]):
            changed = True
            warn(f"removed-sample {other}")
            if kept:
                profiles[other] = kept
            else:
                del profiles[other]
    if sample_ok and vm.add_sample(profiles, name, {"rid": a.rid, "spk": spk, "emb": emb, "speech_s": rec["speech_s"],
                                                      "added": dt.date.today().isoformat()}):
        changed = True
    if changed:
        write_json(voices_path, profiles)
    # 2) embeddings/<rid>.json
    rec.update(label=name, manual=True, score=None)
    write_json(sd / "embeddings" / f"{a.rid}.json", data)
    if not rewrite_texts(sd, Path(a.vault), a.rid, it, rename_from, name):
        raise Fail("note: missing")
    return f"assigned {name} ({spk}, vzorků {len(profiles.get(name, []))})"


def cmd_rescan(a: argparse.Namespace) -> str:
    """Nerozpoznaní mluvčí (`Mluvčí N`, nepotvrzení, s otiskem a dost řeči) proti aktuálním profilům; nepřidává vzorky."""
    sd = Path(a.state_dir)
    wait_mutex()
    profiles = load_profiles(Path(a.voices))
    st = w.State(sd / "state.json")
    done = 0
    for emb_path in sorted((sd / "embeddings").glob("*.json")):
        rid = emb_path.stem
        try:
            data = load_emb(sd, rid)
        except Fail:
            warn(f"skip {rid}: poškozený soubor")
            continue
        it = st.items.get(rid)
        if not data or not it:
            continue
        sp = data["speakers"]
        cands = {k: r["emb"] for k, r in sp.items()
                 if re.fullmatch(r"Mluvčí \d+", r.get("label") or "") and not r.get("manual")
                 and vm.valid_emb(r.get("emb")) and (r.get("speech_s") or 0) >= vm.MIN_SPEECH_S}
        if not cands:
            continue
        taken = {r.get("label") for r in sp.values() if r.get("label")}
        # náskok se počítá přes VŠECHNY profily (spec §3); obsazená jména se vyřadí až z výsledku
        hits = {k: v for k, v in vm.match_speakers(vm.score_table(cands, profiles)).items() if v[0] not in taken}
        if not hits:
            continue
        for spk, (name, score) in sorted(hits.items(), key=lambda kv: sp[kv[0]].get("first_s", 0)):
            old = sp[spk]["label"]
            if a.dry_run:
                print(f"{rid}: {old} → {name} {score:.2f}", flush=True)
                done += 1
                continue
            sp[spk].update(label=name, score=round(score, 2), manual=False)
            write_json(emb_path, data)  # embeddings → transkript → poznámka (jako assign), idempotentní
            if not rewrite_texts(sd, Path(a.vault), rid, it, old, name):
                warn(f"note-missing {rid}")
            done += 1
    return f"rescan {done} " + ("planned" if a.dry_run else "renamed")


def cmd_forget(a: argparse.Namespace) -> str:
    sd, name = Path(a.state_dir), a.name.strip()
    wait_mutex()
    voices_path = Path(a.voices)
    profiles = load_profiles(voices_path)
    samples = profiles.get(name, [])
    removed = [s for s in samples if s.get("rid") == a.rid]
    data = load_emb(sd, a.rid)
    spks = {s.get("spk") for s in removed}
    if data:  # po pádu mezi zápisy: mluvčí, který je pořád ručně potvrzený
        spks |= {k for k, r in data["speakers"].items() if r.get("label") == name and r.get("manual")}
    if not removed and not spks:
        raise Fail("no-sample")
    if removed:
        kept = [s for s in samples if s.get("rid") != a.rid]
        if kept:
            profiles[name] = kept
        else:
            del profiles[name]
        write_json(voices_path, profiles)
    if data:
        hit = [k for k in spks if k in data["speakers"] and data["speakers"][k].get("manual")]
        for k in hit:
            data["speakers"][k]["manual"] = False
        if hit:
            write_json(sd / "embeddings" / f"{a.rid}.json", data)
    return f"forgot {name} {a.rid} (vzorků {len(profiles.get(name, []))})"


def _plural(n: int) -> str:
    return f"{n} vzorek" if n == 1 else f"{n} vzorky" if 2 <= n <= 4 else f"{n} vzorků"


def cmd_list(a: argparse.Namespace) -> str:
    profiles = load_profiles(Path(a.voices))
    names = sorted(profiles)
    for n in names:
        print(f"{n}: {_plural(len(profiles[n]))}")
        for s in profiles[n]:
            print(f"  {s.get('rid')} {s.get('spk')}, {s.get('speech_s')} s, {s.get('added', '?')}")
    if len(names) > 1:
        print("matice (nejvyšší cosine mezi vzorky osob):")
        close = []
        for i, x in enumerate(names):
            row = []
            for j, y in enumerate(names):
                if i == j:
                    row.append("  -- ")
                    continue
                cands = {str(k): s["emb"] for k, s in enumerate(profiles[x]) if isinstance(s, dict)}
                best = max((v.get(y, 0.0) for v in vm.score_table(cands, {y: profiles[y]}).values()), default=0.0)
                row.append(f"{best:5.2f}")
                if i < j and best > vm.UNLIKE_MAX:
                    close.append(f"{x}~{y} {best:.2f}")
            print(f"  {x:<12}" + " ".join(row))
        for c in close:
            warn("close-profiles: " + c)
    return f"list {len(names)} osob"


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    for k in ("state_dir", "vault", "voices"):
        p.add_argument("--" + k.replace("_", "-"), default=w.DEFAULTS[k])
    sub = p.add_subparsers(dest="cmd", required=True)
    pa = sub.add_parser("assign")
    pa.add_argument("rid")
    pa.add_argument("name")
    g = pa.add_mutually_exclusive_group(required=True)
    g.add_argument("--label")
    g.add_argument("--at", metavar="m:ss")
    pa.add_argument("--force", action="store_true")
    pf = sub.add_parser("forget")
    pf.add_argument("name")
    pf.add_argument("rid")
    sub.add_parser("list")
    sub.add_parser("rescan").add_argument("--dry-run", action="store_true")
    a = p.parse_args(argv)
    try:
        msg = {"assign": cmd_assign, "forget": cmd_forget, "list": cmd_list, "rescan": cmd_rescan}[a.cmd](a)
    except Fail as e:
        print(f"VOICES_FAIL {e}", flush=True)
        return 1
    except Exception as e:  # noqa: BLE001
        print(f"VOICES_FAIL error: {type(e).__name__}: {e}", flush=True)
        return 1
    print(f"VOICES_OK {msg}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
