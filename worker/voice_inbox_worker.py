"""Voice Inbox – PC worker (F1 přepis + stavový automat, F2 shrnutí a zařazení přes claude -p).

Jeden běh = projde My Drive/voice_inbox/incoming, každou nahrávku:
  new → (kopie do temp + ffprobe) → transcribed → (claude -p) noted (poznámka ve vaultu) → archived
Shrnutí selže → poznámka v nezarazeno se status needs-summary; další běhy ji dosumarizují a přesunou
(6 pokusů s odstupem 10 min … 24 h; --retry-failed vynuluje).
Stav lokálně v %LOCALAPPDATA%\\voice_inbox\\state.json (atomic replace). Audio se nikdy nemaže.
Spouští Task Scheduler (pythonw, bez okna). Plán: ../voice_inbox_plan.md.

Testovací přepínače: --incoming/--processed/--vault/--wiki/--state-dir, env VOICE_INBOX_CRASH_AFTER=<stav>
(simulace pádu hned po zápisu daného stavu), VOICE_INBOX_FAKE_TRANSCRIPT=<text> (bez GPU),
VOICE_INBOX_FAKE_SUMMARY=<json>|FAIL (bez Clauda).
"""
from __future__ import annotations

import argparse
import ctypes
import datetime as dt
import glob
import json
import logging
import logging.handlers
import os
import re
import shutil
import site
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import voice_match as vm

LOCAL = Path(os.environ.get("LOCALAPPDATA", Path.home())) / "voice_inbox"
DEFAULTS = {
    "incoming": r"G:\My Drive\voice_inbox\incoming",
    "processed": r"G:\My Drive\voice_inbox\processed",
    "vault": r"G:\My Drive\Obsidian\Obsidian_Fanda\wiki\sources\voice",
    "wiki": r"G:\My Drive\Obsidian\Obsidian_Fanda\wiki",
    "state_dir": str(LOCAL),
    "voices": str(LOCAL / "voices.json"),
}
AUDIO_RE = re.compile(r"^(\d{8}-\d{6})(-[a-z0-9]{1,8})?\.(m4a|mp4|aac|wav|mp3|webm)$")
MIN_AGE_S = 20          # soubor musí být aspoň tak dlouho beze změny (dosync z Drive)
MAX_ATTEMPTS = 3
DIAR_MIN_S = 60         # diarizace mluvčích jen u nahrávek aspoň takhle dlouhých
DIAR_TIMEOUT_MAX_S = 1800
SUMMARY_BACKOFF_MIN = [10, 60, 360, 1440, 1440]   # čekání po n-tém neúspěšném shrnutí (výpadek, limit předplatného)
MAX_SUMMARY_ATTEMPTS = len(SUMMARY_BACKOFF_MIN) + 1
PENDING_MARK = "_Čeká na shrnutí._"   # dokud je v poznámce, worker ji smí přepsat/přesunout (Frank ji needitoval)
DOMAINS = {  # složka → hub stránka domény (None = hub neexistuje)
    "ae": "acoustic-empire",
    "zlin-city": "zlin-city-arch-moderna",
    "osobni": None,
    "nezarazeno": None,
}
SLUG_RE = re.compile(r"^[a-z0-9]+(-[a-z0-9]+)*$")
SUMMARY_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["domain", "title", "slug", "summary", "tasks", "tags", "related"],
    "properties": {
        "domain": {"type": "string", "enum": list(DOMAINS)},
        "title": {"type": "string", "maxLength": 90},
        "slug": {"type": "string", "maxLength": 50},
        "summary": {"type": "string"},
        "tasks": {"type": "array", "items": {"type": "string"}},
        "tags": {"type": "array", "items": {"type": "string"}, "maxItems": 5},
        "related": {"type": "array", "items": {"type": "string"}, "maxItems": 6},
    },
}
def _owner() -> str:
    """Jméno autora v 2. pádě (např. „Jana“) z %LOCALAPPDATA%\\voice_inbox\\config.json {"owner": …} – mimo repo."""
    try:
        return json.loads((LOCAL / "config.json").read_text("utf-8")).get("owner") or "autora"
    except (OSError, ValueError):
        return "autora"


SYSTEM_PROMPT = "Zpracováváš přepisy hlasových poznámek " + _owner() + """ do jeho Obsidian vaultu.
Přepis je automatický (Whisper), může obsahovat chyby v rozpoznání – vykládej ho podle smyslu, nic nevymýšlej.
Přepis může být rozdělený na repliky „**Jméno** (čas)“ nebo „**Mluvčí N** (čas)“. Repliky se jménem jsou rozpoznané podle hlasu – ve shrnutí ta jména používej; „Mluvčí N“ jsou nerozpoznaní, ty nepojmenovávej ani nehádej.

Domény (pole domain):
- ae – Acoustic Empire s.r.o. a další pracovní věci: akustické produkty (absorbéry, difuzory, BoomMount, Feel Fader),
  akustické poradenství a měření, zakázky, zákazníci, výroba, 3D tisk, Fusion 360, Max for Live, web, spoluzakladatel Ivan, SilentLab.
- zlin-city – herní projekt Zlín City: Arch Moderna (Unreal Engine 5): zvukový design, Sound Sety, MetaSounds, hudba do hry, tým hry.
- osobni – osobní život: rodina, zdraví, domácnost, chytrá domácnost (Home Assistant), vlastní hudba, koníčky, nápady mimo práci.
- nezarazeno – jen když z obsahu opravdu nejde rozhodnout.

Výstup:
- title: výstižný český název poznámky (bez data), max ~70 znaků.
- slug: krátký anglický nebo český kebab-case bez diakritiky, 2–5 slov (např. absorber-supplier-call).
- summary: 1–4 věty česky, věcně, co je podstatné.
- tasks: konkrétní úkoly/akce, které z poznámky plynou (česky, rozkazovací způsob); prázdné pole, když žádné nejsou.
- tags: 0–5 tagů v kebab-case (bez voice-note a bez názvu domény).
- related: 0–6 názvů stránek vaultu, které s obsahem přímo souvisí – POUZE přesné názvy ze seznamu, nic jiného."""
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
log = logging.getLogger("voice_inbox")


# ---------- infrastruktura ----------

def setup_logging(state_dir: Path) -> None:
    state_dir.mkdir(parents=True, exist_ok=True)
    h = logging.handlers.RotatingFileHandler(state_dir / "worker.log", maxBytes=1_000_000, backupCount=3, encoding="utf-8")
    h.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    log.addHandler(h)
    if sys.stderr is not None and sys.stderr.isatty():
        log.addHandler(logging.StreamHandler())
    log.setLevel(logging.INFO)


def acquire_mutex():
    """Named mutex – druhá instance hned skončí. Handle se drží do konce procesu."""
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.CreateMutexW.restype = ctypes.c_void_p
    h = k32.CreateMutexW(None, False, "Local\\voice_inbox_worker")
    if not h or ctypes.get_last_error() == 183:  # ERROR_ALREADY_EXISTS
        return None
    return h


def run(cmd: list[str], **kw) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, stdin=subprocess.DEVNULL, capture_output=True, creationflags=NO_WINDOW, **kw)


def atomic_write(path: Path, data: str | bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name("." + path.name + ".tmp")
    tmp.write_bytes(data.encode("utf-8") if isinstance(data, str) else data)
    os.replace(tmp, path)


class State:
    def __init__(self, path: Path):
        self.path = path
        self.items: dict[str, dict] = json.loads(path.read_text("utf-8")) if path.exists() else {}

    def get(self, rid: str) -> dict:
        return self.items.setdefault(rid, {"status": "new", "attempts": 0})

    def save(self) -> None:
        atomic_write(self.path, json.dumps(self.items, ensure_ascii=False, indent=1))

    def set(self, rid: str, **kw) -> None:
        it = self.get(rid)
        it.update(kw, updated=dt.datetime.now().isoformat(timespec="seconds"))
        self.save()
        crash = os.environ.get("VOICE_INBOX_CRASH_AFTER")
        if crash and kw.get("status") == crash:
            log.warning("%s: simulovaný pád po stavu %s", rid, crash)
            os._exit(3)


# ---------- kroky ----------

def probe(path: Path) -> float:
    """Vrátí délku v s; výjimka, pokud soubor není čitelné audio."""
    r = run(["ffprobe", "-v", "error", "-select_streams", "a:0", "-show_entries", "format=duration:stream=codec_name",
             "-of", "json", str(path)], timeout=60)
    if r.returncode != 0:
        raise RuntimeError("ffprobe: " + r.stderr.decode("utf-8", "replace").strip()[:300])
    info = json.loads(r.stdout or b"{}")
    if not info.get("streams"):
        raise RuntimeError("ffprobe: žádná audio stopa")
    dur = float(info.get("format", {}).get("duration") or 0)
    if dur <= 0:
        # webm z MediaRecorderu často nemá duration v hlavičce → dopočítat dekódováním
        r = run(["ffmpeg", "-nostdin", "-v", "error", "-i", str(path), "-f", "null", "-", "-stats"], timeout=600)
        m = re.findall(rb"time=(\d+):(\d+):(\d+\.\d+)", r.stderr)
        if r.returncode != 0 or not m:
            raise RuntimeError("ffmpeg: nelze dekódovat")
        h, mi, s = m[-1]
        dur = int(h) * 3600 + int(mi) * 60 + float(s)
    return dur


_model = None


def _cuda_dll_paths() -> None:
    roots = set(site.getsitepackages() + [site.getusersitepackages()])
    for root in roots:
        for b in glob.glob(os.path.join(root, "nvidia", "*", "bin")):
            os.add_dll_directory(b)
            os.environ["PATH"] = b + os.pathsep + os.environ["PATH"]


def transcribe(path: Path) -> list[tuple[float, float, str]]:
    """Segmenty přepisu (start s, konec s, text)."""
    fake = os.environ.get("VOICE_INBOX_FAKE_TRANSCRIPT")
    if fake is not None:
        return [(0.0, 0.0, fake)]
    fake = os.environ.get("VOICE_INBOX_FAKE_SEGMENTS")
    if fake is not None:
        return [(float(s), float(e), str(t)) for s, e, t in json.loads(fake)]
    global _model
    import numpy as np
    if _model is None:
        os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
        _cuda_dll_paths()
        from faster_whisper import WhisperModel
        t = time.time()
        _model = WhisperModel("large-v3", device="cuda", compute_type="float16")
        log.info("model large-v3 načten za %.1f s", time.time() - t)
    r = run(["ffmpeg", "-nostdin", "-v", "error", "-i", str(path), "-f", "s16le", "-ac", "1", "-ar", "16000", "-"],
            timeout=1800)
    if r.returncode != 0:
        raise RuntimeError("ffmpeg dekód: " + r.stderr.decode("utf-8", "replace").strip()[:300])
    audio = np.frombuffer(r.stdout, np.int16).astype(np.float32) / 32768.0
    segments, _ = _model.transcribe(audio, language="cs", vad_filter=True)
    return [(s.start, s.end, s.text) for s in segments]


def hf_token() -> str | None:
    """HF_TOKEN z prostředí; úloha Plánovače ho nemusí mít (přibyl po startu) → dočíst z HKCU\\Environment."""
    if os.environ.get("HF_TOKEN"):
        return os.environ["HF_TOKEN"]
    try:
        import winreg
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, "Environment") as k:
            return winreg.QueryValueEx(k, "HF_TOKEN")[0] or None
    except OSError:
        return None


def diar_timeout(duration: float) -> float:
    return min(DIAR_TIMEOUT_MAX_S, max(300, 0.5 * duration))


def diarize(path: Path, duration: float) -> dict | None:
    """{"turns": úseky, "embeddings": spk → vektor} z diarize.py v diar-venv. None = přeskočeno/selhalo → přepis bez mluvčích."""
    if duration < DIAR_MIN_S:
        return None
    fake = os.environ.get("VOICE_INBOX_FAKE_DIAR")
    try:
        if fake is not None:
            if fake == "FAIL":
                raise RuntimeError("simulované selhání")
            out = fake
        else:
            py = Path(os.environ.get("VOICE_INBOX_DIAR_PY") or LOCAL / "diar-venv" / "Scripts" / "python.exe")
            token = hf_token()
            if not py.exists() or not token:
                raise RuntimeError(f"chybí {'diar-venv' if not py.exists() else 'HF_TOKEN'}")
            r = subprocess.run([str(py), str(Path(__file__).with_name("diarize.py")), str(path)],
                               capture_output=True, timeout=diar_timeout(duration), creationflags=NO_WINDOW,
                               env=dict(os.environ, HF_TOKEN=token), stdin=subprocess.DEVNULL)
            if r.returncode != 0:
                raise RuntimeError(f"rc={r.returncode} " + r.stderr.decode("utf-8", "replace").strip()[-300:])
            out = r.stdout.decode("utf-8").strip().splitlines()[-1]
        data = json.loads(out)
        if isinstance(data, list):  # starý formát: holý seznam úseků
            data = {"turns": data}
        turns = [{"start": float(t["start"]), "end": float(t["end"]), "speaker": str(t["speaker"])} for t in data["turns"]]
        embs = {str(k): [float(x) for x in v] for k, v in (data.get("embeddings") or {}).items()}
        return {"turns": turns, "embeddings": embs}
    except Exception as e:  # noqa: BLE001 – diarizace nikdy neblokuje poznámku
        log.warning("diarizace selhala, přepis bez mluvčích: %s: %s", type(e).__name__, str(e)[:300])
        return None


def rid_time(rid: str) -> dt.datetime:
    return dt.datetime.strptime(rid[:15], "%Y%m%d-%H%M%S")


def fmt_dur(sec: float) -> str:
    sec = int(round(sec))
    return f"{sec // 3600}:{sec // 60 % 60:02d}:{sec % 60:02d}" if sec >= 3600 else f"{sec // 60}:{sec % 60:02d}"


def _speaker_of(start: float, end: float, turns: list[dict]) -> str:
    """Mluvčí s největším časovým překryvem; bez překryvu nejbližší úsek ke středu segmentu."""
    best = max(turns, key=lambda t: min(end, t["end"]) - max(start, t["start"]))
    if min(end, best["end"]) - max(start, best["start"]) > 0:
        return best["speaker"]
    mid = (start + end) / 2
    return min(turns, key=lambda t: max(t["start"] - mid, mid - t["end"], 0))["speaker"]


def speaker_order(segments: list[tuple[float, float, str]], turns: list[dict]) -> list[tuple[str, float]]:
    """Mluvčí, kteří mají text, v pořadí prvního segmentu: (spk, start prvního segmentu). Číslo mluvčího = pozice."""
    order: dict[str, float] = {}
    if turns:
        for s, e, t in sorted((s, e, t.strip()) for s, e, t in segments if t.strip()):
            order.setdefault(_speaker_of(s, e, turns), s)
    return list(order.items())


def speech_seconds(turns: list[dict]) -> dict[str, float]:
    """Součet délek všech úseků na mluvčího (i těch bez textu)."""
    sec: dict[str, float] = {}
    for t in turns:
        sec[t["speaker"]] = sec.get(t["speaker"], 0.0) + (t["end"] - t["start"])
    return sec


def assign_speakers(segments: list[tuple[float, float, str]], turns: list[dict],
                    names: dict[str, str] | None = None) -> str:
    """Segmenty whisperu + úseky diarizace → text přepisu; repliky `**Mluvčí N** (m:ss): …` jen při ≥ 2 mluvčích.
    names = spk → jméno (jinak `Mluvčí N`, N = pozice v speaker_order)."""
    segs = sorted((s, e, t.strip()) for s, e, t in segments if t.strip())
    if not turns:
        return "\n".join(t for _, _, t in segs)
    order = speaker_order(segments, turns)
    if len(order) < 2:
        return "\n".join(t for _, _, t in segs)
    names = names or {}
    label = {spk: names.get(spk) or f"Mluvčí {i}" for i, (spk, _) in enumerate(order, 1)}
    replicas: list[list] = []  # [start, návěstí, [texty]]
    for s, e, t in segs:
        lab = label[_speaker_of(s, e, turns)]
        if replicas and replicas[-1][1] == lab:
            replicas[-1][2].append(t)
        else:
            replicas.append([s, lab, [t]])
    return "\n\n".join(f"**{lab}** ({fmt_dur(s)}): {' '.join(ts)}" for s, lab, ts in replicas)


def speaker_text(rid: str, segments: list[tuple[float, float, str]], turns: list[dict] | None,
                 names: dict[str, str] | None = None) -> str:
    """assign_speakers, který nikdy neblokuje poznámku: při chybě prostý přepis + varování."""
    try:
        return assign_speakers(segments, turns or [], names)
    except Exception as e:  # noqa: BLE001
        log.warning("%s: přiřazení mluvčích selhalo, přepis bez mluvčích: %s: %s", rid, type(e).__name__, str(e)[:300])
        return assign_speakers(segments, [])


def count_speakers(transcript: str) -> int:
    return len(set(re.findall(r"^\*\*(.+?)\*\* \((?:\d+:)?\d+:\d\d\):", transcript, re.M)))


def load_profiles(path: Path) -> dict:
    """Hlasové profily {jméno: [vzorky]}; chybějící soubor = {}, neplatný obsah = výjimka (zachytí volající)."""
    if not path.exists():
        return {}
    data = json.loads(path.read_text("utf-8"))
    if not isinstance(data, dict):
        raise ValueError("voices.json není objekt")
    return data


def recognize(rid: str, segments: list[tuple[float, float, str]], diar: dict, profiles: dict) -> dict:
    """Obsah embeddings/<rid>.json: mluvčí s textem dostanou jméno (vm.match_speakers) nebo `Mluvčí N`; duchové label None."""
    turns, embs = diar["turns"], diar.get("embeddings") or {}
    order = speaker_order(segments, turns)
    sec = speech_seconds(turns)
    cands = {spk: embs[spk] for spk, _ in order
             if vm.valid_emb(embs.get(spk)) and sec.get(spk, 0.0) >= vm.MIN_SPEECH_S}
    table = vm.score_table(cands, profiles)
    matched = vm.match_speakers(table)
    speakers: dict[str, dict] = {}
    parts = []
    for i, (spk, first) in enumerate(order, 1):
        name, score = matched.get(spk, (None, None))
        label = name or f"Mluvčí {i}"
        emb = embs.get(spk)
        speakers[spk] = {"emb": emb if vm.valid_emb(emb) else None, "speech_s": round(sec.get(spk, 0.0), 1),
                         "label": label, "orig_label": label, "score": score, "manual": False, "first_s": first}
        others = sorted(((n, v) for n, v in table.get(spk, {}).items() if n != name), key=lambda kv: -kv[1])
        rest = ", ".join(f"{n} {v:.2f}" for n, v in others)
        parts.append(f"Mluvčí {i}→" + (f"{name} {score:.2f}" if name else "?") + (f" ({rest})" if rest else ""))
    for spk in sorted({t["speaker"] for t in turns} | set(embs)):
        if spk not in speakers:  # duch: bez textu v přepisu
            emb = embs.get(spk)
            speakers[spk] = {"emb": emb if vm.valid_emb(emb) else None, "speech_s": round(sec.get(spk, 0.0), 1),
                             "label": None, "orig_label": None, "score": None, "manual": False}
    log.info("%s: hlasy %s", rid, "; ".join(parts))
    return {"turns": turns, "speakers": speakers}


def load_voices(state_dir: Path, rid: str) -> list[str]:
    """Hodnoty `voices:` z embeddings/<rid>.json; chybějící/poškozený soubor = []."""
    try:
        data = json.loads((state_dir / "embeddings" / f"{rid}.json").read_text("utf-8"))
        return vm.voices_field(data["speakers"])
    except Exception:  # noqa: BLE001
        return []


def find_note(vault: Path, rid: str, exclude: Path | None = None) -> Path | None:
    """Poznámka k nahrávce se hledá podle recording_id ve frontmatteru (slug a složka nejsou předem známé)."""
    t = rid_time(rid)
    for p in vault.glob(f"*/{t:%Y-%m-%d-%H%M}*.md"):
        if exclude and p == exclude:
            continue
        head = p.read_text("utf-8", errors="replace")[:1500]
        if re.search(rf"^recording_id: {re.escape(rid)}\s*$", head, re.M):
            return p
    return None


def claude_exe() -> str:
    if os.environ.get("VOICE_INBOX_CLAUDE"):
        return os.environ["VOICE_INBOX_CLAUDE"]
    npm = Path(os.environ.get("APPDATA", "")) / "npm"
    return str(npm / "node_modules" / "@anthropic-ai" / "claude-code" / "bin" / "claude.exe")


def vault_pages(wiki: Path) -> list[str]:
    voice = wiki / "sources" / "voice"
    return sorted({p.stem for p in wiki.rglob("*.md") if voice not in p.parents and not p.name.startswith(".")})


def slugify(s: str) -> str:
    import unicodedata
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode().lower()
    return "-".join(re.findall(r"[a-z0-9]+", s)[:6])[:50].strip("-") or "voice-note"


def summarize(transcript: str, pages: list[str], cwd: Path) -> dict | None:
    """claude -p bez nástrojů, 1 dotaz, strukturovaný výstup. None = selhalo (poznámka zůstane needs-summary)."""
    fake = os.environ.get("VOICE_INBOX_FAKE_SUMMARY")
    if fake is not None:
        if fake == "FAIL":
            log.warning("summarize: simulované selhání")
            return None
        out = json.loads(fake)
    else:
        prompt = ("Existující stránky vaultu (pro pole related):\n" + ", ".join(pages) +
                  "\n\n=== PŘEPIS HLASOVÉ POZNÁMKY ===\n" + transcript)
        cmd = [claude_exe(), "-p", "--tools", "", "--strict-mcp-config", "--setting-sources", "project",
               "--no-session-persistence", "--model", "sonnet", "--output-format", "json",
               "--json-schema", json.dumps(SUMMARY_SCHEMA), "--system-prompt", SYSTEM_PROMPT]
        try:
            r = subprocess.run(cmd, input=prompt.encode("utf-8"), capture_output=True, timeout=300,
                               cwd=str(cwd), creationflags=NO_WINDOW)
            res = json.loads(r.stdout.decode("utf-8"))
            out = res.get("structured_output")
            if r.returncode != 0 or res.get("is_error") or not isinstance(out, dict):
                raise RuntimeError(f"rc={r.returncode} {str(res.get('result'))[:200]} {r.stderr[:200]!r}")
        except Exception as e:  # noqa: BLE001
            log.warning("summarize selhal: %s: %s", type(e).__name__, str(e)[:300])
            return None
    # validace – výstup modelu nebereme naslepo
    page_set = set(pages)
    dom = out.get("domain") if out.get("domain") in DOMAINS else "nezarazeno"
    slug = out.get("slug", "")
    slug = slug if SLUG_RE.match(slug) and len(slug) <= 50 else slugify(out.get("title") or "")
    rel = [p for p in dict.fromkeys(str(x).strip("[] ") for x in out.get("related", [])) if p in page_set]
    hub = DOMAINS[dom]
    if hub and hub in page_set and hub not in rel:
        rel.insert(0, hub)
    tags = [t for t in dict.fromkeys(slugify(str(x)) for x in out.get("tags", [])) if t not in ("voice-note", dom)][:5]
    return {
        "domain": dom, "slug": slug, "related": rel, "tags": tags,
        "title": (str(out.get("title") or "").strip().replace('"', "'") or "Hlasová poznámka")[:90],
        "summary": str(out.get("summary") or "").strip(),
        "tasks": [str(x).strip() for x in out.get("tasks", []) if str(x).strip()],
    }


def render_note(rid: str, transcript: str, duration: float, audio_rel: str, sm: dict | None, created: str,
                voices: list[str] | None = None) -> str:
    t = rid_time(rid)
    when = f"{t:%Y-%m-%d %H:%M}"
    body = transcript.strip() or "_(ticho – řeč nerozpoznána)_"
    if sm:
        title, dom, status = sm["title"], sm["domain"], "summarized"
        summary = sm["summary"] or "–"
        tasks = "\n".join(f"- [ ] {x}" for x in sm["tasks"])
        tags = ", ".join(["voice-note", dom] + sm["tags"])
        related = "\n".join(f"- [[{p}]]" for p in sm["related"])
    else:
        title, dom = f"Hlasová poznámka {when}", "nezarazeno"
        status = "needs-summary" if transcript.strip() else "no-speech"
        summary = PENDING_MARK if transcript.strip() else "_Bez řeči._"
        tasks, tags, related = "", "voice-note, nezarazeno", ""
    n_spk = count_speakers(transcript)
    speakers = f"\nspeakers: {n_spk}" if n_spk >= 2 else ""
    if voices:
        speakers += f"\nvoices: {json.dumps(voices, ensure_ascii=False)}"
    return f"""---
title: "{title}"
type: source
tags: [{tags}]
created: {created}
updated: {dt.date.today().isoformat()}
recording_id: {rid}
recorded: {t:%Y-%m-%dT%H:%M:%S}
duration: "{fmt_dur(duration)}"{speakers}
audio: "{audio_rel}"
status: {status}
---

# {title}

*Hlasová poznámka {when} · {fmt_dur(duration)}*

## Shrnutí

{summary}

## Úkoly

{tasks or "–"}

## Přepis

{body}

## Related

{related}
""".replace("\n\n\n", "\n\n")


def note_path(vault: Path, rid: str, sm: dict | None) -> Path:
    t = rid_time(rid)
    dom, slug = (sm["domain"], sm["slug"]) if sm else ("nezarazeno", "voice-note")
    path = vault / dom / f"{t:%Y-%m-%d-%H%M}-{slug}.md"
    if path.exists():  # dvě nahrávky ve stejné minutě se stejným slugem
        path = path.with_name(f"{t:%Y-%m-%d-%H%M%S}-{slug}.md")
    return path


def write_note(vault: Path, rid: str, transcript: str, duration: float, audio_rel: str, sm: dict | None,
               voices: list[str] | None = None) -> Path:
    existing = find_note(vault, rid)
    if existing:
        return existing
    path = note_path(vault, rid, sm)
    atomic_write(path, render_note(rid, transcript, duration, audio_rel, sm, dt.date.today().isoformat(), voices))
    return path


def summary_failed(st: State, rid: str, it: dict) -> None:
    n = it.get("summary_attempts", 0) + 1
    wait = SUMMARY_BACKOFF_MIN[min(n, len(SUMMARY_BACKOFF_MIN)) - 1]
    nxt = (dt.datetime.now() + dt.timedelta(minutes=wait)).isoformat(timespec="seconds")
    st.set(rid, summary_attempts=n, summary_next=nxt)
    log.info("%s: shrnutí pokus %d/%d nevyšel, další po %s", rid, n, MAX_SUMMARY_ATTEMPTS, nxt)


def summary_due(it: dict) -> bool:
    return (it.get("status") in ("noted", "archived") and it.get("note_status") == "needs-summary"
            and it.get("summary_attempts", 0) < MAX_SUMMARY_ATTEMPTS
            and dt.datetime.now().isoformat(timespec="seconds") >= (it.get("summary_next") or ""))


def resummarize(rid: str, it: dict, st: State, a: argparse.Namespace, pages: list[str]) -> None:
    """Poznámka ve stavu needs-summary → nový pokus o shrnutí; při úspěchu ji přesune do domény."""
    old = Path(it["note"])
    if not old.exists() or PENDING_MARK not in old.read_text("utf-8"):
        st.set(rid, note_status="manual")  # smazaná nebo ručně upravená – nesahat
        log.info("%s: poznámka needs-summary chybí/upravena ručně – přeskočeno", rid)
        return
    done = find_note(Path(a.vault), rid, exclude=old)
    if done:  # pád mezi zápisem nové poznámky a smazáním staré
        old.unlink()
        st.set(rid, note=str(done), note_status="summarized")
        log.info("%s: dokončen přesun → %s", rid, done)
        return
    text = (Path(a.state_dir) / "transcripts" / f"{rid}.txt").read_text("utf-8")
    sm = summarize(text, pages, Path(a.state_dir))
    if not sm:
        summary_failed(st, rid, it)
        return
    created = (re.search(r"^created: (\S+)", old.read_text("utf-8"), re.M) or [None, dt.date.today().isoformat()])[1]
    target = Path(it["archive"])
    rel = "voice_inbox/processed/" + target.parent.name + "/" + target.name
    new = note_path(Path(a.vault), rid, sm)
    atomic_write(new, render_note(rid, text, it["duration"], rel, sm, created, load_voices(Path(a.state_dir), rid)))
    old.unlink()
    st.set(rid, note=str(new), note_status="summarized", domain=sm["domain"])
    log.info("%s: dosumarizováno → %s", rid, new)


def archive_target(processed: Path, rid: str, name: str) -> Path:
    d = processed / rid_time(rid).strftime("%Y-%m")
    d.mkdir(parents=True, exist_ok=True)
    target, n = d / name, 1
    while target.exists():
        stem, ext = os.path.splitext(name)
        target, n = d / f"{stem}-dup{n}{ext}", n + 1
    return target


# ---------- hlavní smyčka ----------

def process(src: Path, rid: str, st: State, a: argparse.Namespace, tmpdir: Path, pages) -> None:
    it = st.get(rid)
    if it["status"] == "failed":
        return
    if it["status"] == "archived":
        # opakovaný upload téže nahrávky (appka po timeoutu poslala znovu) → jen archivovat vedle, nic nemazat
        target = archive_target(Path(a.processed), rid, src.name)
        shutil.move(str(src), str(target))
        log.warning("%s: znovu nahraný duplikát → %s (bez nové poznámky)", rid, target)
        return
    try:
        if it["status"] == "new":
            age = time.time() - src.stat().st_mtime
            if age < MIN_AGE_S:
                log.info("%s: čerstvý soubor (%.0f s), počkám na další běh", rid, age)
                return
            local = tmpdir / src.name
            shutil.copy2(src, local)
            dur = probe(local)
            log.info("%s: %s, %s, přepisuji…", rid, src.name, fmt_dur(dur))
            t = time.time()
            segs = transcribe(local)
            tr_s = round(time.time() - t, 1)
            log.info("%s: přepsáno (%d segmentů, %.1f s)", rid, len(segs), tr_s)
            t = time.time()
            (Path(a.state_dir) / "embeddings" / f"{rid}.json").unlink(missing_ok=True)  # žádný zastaralý otisk z dřívějšího běhu
            diar = diarize(local, dur) if any(s[2].strip() for s in segs) else None
            turns = diar["turns"] if diar is not None else None
            names: dict[str, str] = {}
            if diar is not None:  # chyba rozpoznání nikdy neblokuje poznámku → výstup kroku 1
                try:
                    rec = recognize(rid, segs, diar, load_profiles(Path(a.voices)))
                    atomic_write(Path(a.state_dir) / "embeddings" / f"{rid}.json", json.dumps(rec, ensure_ascii=False))
                    names = {spk: s["label"] for spk, s in rec["speakers"].items() if s["score"] is not None}
                except Exception as e:  # noqa: BLE001
                    log.warning("%s: rozpoznání hlasů selhalo, bez jmen: %s: %s", rid, type(e).__name__, str(e)[:300])
            text = speaker_text(rid, segs, turns, names)
            speakers = count_speakers(text)
            if turns is not None:
                log.info("%s: diarizace %d mluvčí (pyannote %d), %.1f s", rid, max(speakers, 1),
                         len({u["speaker"] for u in turns}), time.time() - t)
            atomic_write(Path(a.state_dir) / "transcripts" / f"{rid}.txt", text)
            st.set(rid, status="transcribed", src=src.name, duration=dur, chars=len(text), attempts=0,
                   transcribe_s=tr_s, speakers=speakers,
                   diarize_s=round(time.time() - t, 1) if turns is not None else None)
            it = st.get(rid)
        if it["status"] == "transcribed":
            target = Path(it["archive"]) if it.get("archive") else archive_target(Path(a.processed), rid, src.name)
            st.set(rid, archive=str(target))
            text = (Path(a.state_dir) / "transcripts" / f"{rid}.txt").read_text("utf-8")
            rel = "voice_inbox/processed/" + target.parent.name + "/" + target.name
            note = find_note(Path(a.vault), rid)
            sm = None
            if not note and text.strip():
                sm = summarize(text, pages(), Path(a.state_dir))
            note = note or write_note(Path(a.vault), rid, text, it["duration"], rel, sm, load_voices(Path(a.state_dir), rid))
            ns = "summarized" if sm else ("needs-summary" if PENDING_MARK in note.read_text("utf-8") else "done")
            st.set(rid, status="noted", note=str(note), note_status=ns, domain=sm["domain"] if sm else None)
            if ns == "needs-summary" and not it.get("summary_attempts"):
                summary_failed(st, rid, it)
            log.info("%s: poznámka %s (%s)", rid, note, ns)
            it = st.get(rid)
        if it["status"] == "noted":
            target = Path(it["archive"])
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(src), str(target))
            st.set(rid, status="archived")
            log.info("%s: audio → %s", rid, target)
    except Exception as e:  # noqa: BLE001 – každá chyba = pokus; po MAX_ATTEMPTS stav failed
        n = it.get("attempts", 0) + 1
        status = "failed" if n >= MAX_ATTEMPTS else it["status"]
        st.set(rid, attempts=n, error=f"{type(e).__name__}: {e}"[:500], status=status)
        log.error("%s: pokus %d/%d selhal ve stavu %s: %s", rid, n, MAX_ATTEMPTS, it["status"], e)


def main() -> int:
    p = argparse.ArgumentParser()
    for k, v in DEFAULTS.items():
        p.add_argument("--" + k.replace("_", "-"), default=v)
    p.add_argument("--retry-failed", action="store_true", help="vrátí failed položky do hry")
    a = p.parse_args()
    setup_logging(Path(a.state_dir))
    try:
        if not acquire_mutex():
            log.info("jiná instance běží – konec")
            return 0
        inc = Path(a.incoming)
        if not inc.is_dir():
            log.warning("incoming %s není dostupné (G: nepřipojený?) – konec", inc)
            return 0
        st = State(Path(a.state_dir) / "state.json")
        if a.retry_failed:
            for rid, it in st.items.items():
                if it["status"] == "failed":
                    it.update(status="transcribed" if (Path(a.state_dir) / "transcripts" / f"{rid}.txt").exists()
                              else "new", attempts=0)
                if it.get("note_status") == "needs-summary":
                    it.update(summary_attempts=0, summary_next=None)
            st.save()
        cache: list = []

        def pages() -> list[str]:  # seznam stránek vaultu jen když je co shrnovat
            if not cache:
                cache.append(vault_pages(Path(a.wiki)))
            return cache[0]

        files = sorted(f for f in inc.iterdir() if f.is_file() and AUDIO_RE.match(f.name))
        touched = set()  # co tento běh už zkusil shrnout, se v tomtéž běhu znovu nezkouší
        if files:
            with tempfile.TemporaryDirectory(prefix="vi_", dir=Path(a.state_dir)) as tmp:
                for f in files:
                    m = AUDIO_RE.match(f.name)
                    touched.add(m.group(1) + (m.group(2) or ""))
                    process(f, m.group(1) + (m.group(2) or ""), st, a, Path(tmp), pages)
        for rid, it in list(st.items.items()):
            if rid not in touched and summary_due(it):
                try:
                    resummarize(rid, it, st, a, pages())
                except Exception as e:  # noqa: BLE001
                    log.error("%s: dosumarizování selhalo: %s", rid, e)
                    summary_failed(st, rid, it)
        return 0
    except Exception:  # noqa: BLE001
        log.exception("neošetřená chyba")
        return 1


if __name__ == "__main__":
    sys.exit(main())
