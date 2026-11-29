"""Testy workera (F1 + F2) v izolovaných složkách v %TEMP%\\voice_inbox_test. Výstup: řádky PASS/FAIL + souhrn.
Potřebuje GPU whisper (testy 1, 5, 6, 9) a přihlášený claude CLI (test 14 – 3 krátká volání). Vault jen čte (seznam stránek).
Spuštění: python test_worker.py   (~1 min)"""
import json, os, shutil, subprocess, sys, tempfile, time, threading
from pathlib import Path

WORKER = str(Path(__file__).with_name("voice_inbox_worker.py"))
ROOT = Path(tempfile.gettempdir()) / "voice_inbox_test"
INC, PROC, VAULT, STATE = (ROOT / n for n in ("incoming", "processed", "vault", "state"))
OLD = time.time() - 3600
results = []


def check(name, cond, detail=""):
    results.append(bool(cond))
    print(("PASS " if cond else "FAIL ") + name + ("" if cond else f"  [{detail}]"), flush=True)


# ---------- 0) jednotkové testy čistých funkcí (bez GPU; `python test_worker.py unit` = jen tyto) ----------
sys.path.insert(0, str(Path(WORKER).parent))
import voice_inbox_worker as w  # noqa: E402

T = [{"start": 0.0, "end": 5.0, "speaker": "SPEAKER_01"}, {"start": 5.5, "end": 9.0, "speaker": "SPEAKER_00"},
     {"start": 9.5, "end": 70.0, "speaker": "SPEAKER_01"}]
out = w.assign_speakers([(0.2, 2.0, "Ahoj."), (2.1, 4.8, "Jak se máš?"), (5.6, 8.9, "Dobře."), (61.0, 65.0, "Tak čau.")], T)
check("0 diar: repliky + přečíslování", out == "**Mluvčí 1** (0:00): Ahoj. Jak se máš?\n\n**Mluvčí 2** (0:06): Dobře."
      "\n\n**Mluvčí 1** (1:01): Tak čau.", out)
o = w.assign_speakers([(0.0, 1.0, "A"), (5.2, 5.5, "B"), (6.0, 8.0, "C")], T)
check("0 diar: mezera → nejbližší mluvčí", o.startswith("**Mluvčí 1** (0:00): A\n\n**Mluvčí 2** (0:05): B C"), o)
o = w.assign_speakers([(4.0, 8.0, "X"), (0.0, 1.0, "A")], T)
check("0 diar: segment přes změnu → větší překryv", "**Mluvčí 2** (0:04): X" in o, o)
check("0 diar: 1 mluvčí → prostý text", w.assign_speakers([(0.0, 1.0, "A"), (2.0, 3.0, "B")], T[:1]) == "A\nB")
check("0 diar: bez úseků → prostý text", w.assign_speakers([(0.0, 1.0, "A"), (1.0, 2.0, "  ")], []) == "A")
check("0 diar: count_speakers", w.count_speakers(out) == 2 and w.count_speakers("A\nB") == 0)
check("0 diar: chyba přiřazení → prostý text",
      w.speaker_text("r", [(0.0, 1.0, "A"), (2.0, 3.0, "B")], [{"start": 0.0, "speaker": "S"}]) == "A\nB")
check("0 diar: timeout se stropem", w.diar_timeout(60) == 300 and w.diar_timeout(2000) == 1000
      and w.diar_timeout(7200) == 1800, [w.diar_timeout(d) for d in (60, 2000, 7200)])

import voice_match as vm  # noqa: E402
_A, _B = [1, 0, 0, 0], [0, 1, 0, 0]
_P = {"Osoba A": [{"emb": _A}], "Osoba B": [{"emb": _B}]}


def _m(cands, prof=_P):
    return vm.match_speakers(vm.score_table(cands, prof))


r = _m({"S0": [1, .2, 0, 0], "S1": [.2, 1, 0, 0]})
check("0 hlasy: jasná shoda", {k: v[0] for k, v in r.items()} == {"S0": "Osoba A", "S1": "Osoba B"}
      and all(round(v[1], 2) == 0.98 for v in r.values()), r)
r = _m({"S0": [1, 1, 1, 1]})
check("0 hlasy: pod prahem", r == {}, r)
r = _m({"S0": [1, .9, 0, 0]})
check("0 hlasy: malý náskok v řádku", r == {}, r)
r = _m({"S0": [1, .2, 0, 0]}, {"Osoba A": [{"emb": _A}]})
check("0 hlasy: jediný profil", list(r) == ["S0"] and r["S0"][0] == "Osoba A", r)
r = _m({"S0": [1, 0, .6, 0], "S1": [1, 0, .7, 0]})
check("0 hlasy: sloupcový konflikt", r == {}, r)
r = _m({"S0": [1, .05, 0, 0], "S1": [1, 0, .9, 0]})
check("0 hlasy: sloupec s jasným vítězem", list(r) == ["S0"] and r["S0"][0] == "Osoba A", r)
t = vm.score_table({"S0": [0, 0, 1, 0]}, {"Osoba A": [{"emb": _A}, {"emb": [0, 0, 1, 0]}]})
check("0 hlasy: max přes vzorky", abs(t["S0"]["Osoba A"] - 1.0) < 1e-9, t)
try:
    t = vm.score_table({"S0": _A}, {"Osoba A": [], "Osoba B": [{"emb": _B}]})
    ok = "Osoba A" not in t["S0"]
except Exception as e:  # noqa: BLE001
    ok, t = False, e
check("0 hlasy: prázdný profil a neplatný otisk", ok and vm.valid_emb([float("nan")] * 4) is False
      and vm.valid_emb([0, 0, 0, 0]) is False and vm.valid_emb([]) is False and vm.valid_emb(None) is False, t)
t = vm.score_table({"S0": _A}, {"Osoba A": [{"emb": [1, 0, 0]}], "Osoba B": [{"emb": _B}]})
check("0 hlasy: jiná dimenze", "Osoba A" not in t["S0"] and "Osoba B" in t["S0"], t)
try:
    r = _m({"S0": [float("nan")] * 4, "S1": [None, 0, 0, 0], "S2": [1, .2, 0, 0]})
except Exception as e:  # noqa: BLE001
    r = e
check("0 hlasy: neplatný kandidát", isinstance(r, dict) and list(r) == ["S2"] and r["S2"][0] == "Osoba A", r)
_pr = {}
s1 = vm.add_sample(_pr, "Osoba A", {"rid": "r1", "spk": "S0", "emb": _A, "speech_s": 30, "added": "x"})
s2 = vm.add_sample(_pr, "Osoba A", {"rid": "r1", "spk": "S0", "emb": _A, "speech_s": 30, "added": "x"})
check("0 hlasy: add_sample idempotentní", s1 is True and s2 is False and len(_pr["Osoba A"]) == 1, _pr)
_N = ('---\ntitle: "Mluvčí 2 a Osoba C"\nvoices: ["Mluvčí 1", "Mluvčí 2"]\n---\n\n## Shrnutí\n\n'
      'Mluvčí 2 navrhla cenu, s Mluvčím 2 souhlasí Mluvčí 20.\n\n## Úkoly\n\n- [ ] Zavolat Mluvčí 2\n\n'
      '## Přepis\n\n**Mluvčí 1** (0:00): Ahoj.\n\n**Mluvčí 2** (0:05): Čau.\n')
_nt, _nw = vm.relabel_note(_N, "Mluvčí 2", "Osoba B")
check("0 relabel: Mluvčí N", 'title: "Mluvčí 2 a Osoba C"' in _nt and "Osoba B navrhla cenu" in _nt
      and "Zavolat Osoba B" in _nt and "Mluvčí 20" in _nt and "**Osoba B** (0:05)" in _nt
      and any("s Mluvčím 2" in x for x in _nw), (_nt, _nw))
_jt = ('---\ntitle: "x"\n---\n\n## Shrnutí\n\nOsoba C říkal, že Osoba A pošle fakturu.\n\n## Přepis\n\n'
       '**Osoba A** (0:00): Ahoj.\n')
_nt, _nw = vm.relabel_note(_jt, "Osoba A", "Osoba C")
check("0 relabel: oprava jména", "**Osoba C** (0:00): Ahoj." in _nt and "**Osoba A**" not in _nt
      and "Osoba C říkal, že Osoba A pošle fakturu." in _nt
      and any("Osoba A pošle fakturu" in x for x in _nw), (_nt, _nw))
_nt, _nw = vm.relabel_note(_N.replace("\n", "\r\n"), "Mluvčí 2", "Osoba B")
check("0 relabel: CRLF", 'title: "Mluvčí 2 a Osoba C"' in _nt and "Osoba B navrhla cenu" in _nt
      and "**Osoba B** (0:05)" in _nt and "\r\n" in _nt and "\n" not in _nt.replace("\r\n", "")
      and any("s Mluvčím 2" in x for x in _nw), (_nt, _nw))
_nt, _nw = vm.relabel_note("**Mluvčí 1** (0:00): Ahoj.\n", "Mluvčí 1", "Osoba A")
check("0 relabel: bez frontmatteru", _nt == "**Osoba A** (0:00): Ahoj.\n" and _nw == [], (_nt, _nw))
_mt = ('---\ntitle: "x"\n---\n\n## Shrnutí\n\n**Osoba A** (spoluzakladatel) navrhla cenu.\n\n## Přepis\n\n'
       '**Osoba A** (0:00): Ahoj.\n\n**Osoba A** (1:02:05): Čau.\n')
_nt, _nw = vm.relabel_note(_mt, "Osoba A", "Osoba C")
check("0 relabel: hlavičky jen na začátku řádku s časem", "**Osoba A** (spoluzakladatel)" in _nt
      and "**Osoba C** (0:00): Ahoj." in _nt and "**Osoba C** (1:02:05): Čau." in _nt
      and _nt.count("**Osoba A**") == 1, (_nt, _nw))
_vt = vm.set_voices_frontmatter(_N, ["Osoba A 0.97", "Mluvčí 2"])
_bare = '---\ntitle: "x"\nspeakers: 2\nduration: 5\n---\n\nTělo\n'
_ins = vm.set_voices_frontmatter(_bare, ["Osoba A"])
_del = vm.set_voices_frontmatter(_N, [])
check("0 voices: frontmatter", 'voices: ["Osoba A 0.97", "Mluvčí 2"]\n---' in _vt and _vt.count("voices:") == 1
      and _ins == '---\ntitle: "x"\nspeakers: 2\nvoices: ["Osoba A"]\nduration: 5\n---\n\nTělo\n'
      and "voices:" not in _del and _del.endswith(_N.split("---\n", 2)[2]), (_vt, _ins, _del))
_sp = {"S1": {"emb": [1], "speech_s": 9, "label": "Osoba B", "score": 0.97, "manual": False, "first_s": 20.0},
       "S0": {"emb": [1], "speech_s": 9, "label": "Osoba A", "score": 0.5, "manual": True, "first_s": 5.0},
       "S2": {"emb": [1], "speech_s": 9, "label": None, "score": None, "manual": False},
       "S3": {"emb": [1], "speech_s": 9, "label": "Mluvčí 3", "score": None, "manual": False, "first_s": 30.0}}
check("0 voices: field", vm.voices_field(_sp) == ["Osoba A (potvrzeno)", "Osoba B 0.97", "Mluvčí 3"]
      and vm.voices_field({"S0": {"label": "Mluvčí 1", "score": None, "manual": False, "first_s": 0}}) == []
      and vm.voices_field({"S0": {"label": "Osoba A", "score": 0.95, "manual": False, "first_s": 0}}) == ["Osoba A 0.95"],
      vm.voices_field(_sp))
check("0 count_speakers: jména a hodiny",
      w.count_speakers("**Osoba A** (0:00): x\n\n**Mluvčí 2** (1:02:05): y") == 2)
_S = [(0.2, 2.0, "Ahoj."), (2.1, 4.8, "Jak se máš?"), (5.6, 8.9, "Dobře."), (61.0, 65.0, "Tak čau.")]
o = w.assign_speakers(_S, T, {"SPEAKER_00": "Osoba B"})
check("0 diar: jméno + číslo podle pořadí", o == "**Mluvčí 1** (0:00): Ahoj. Jak se máš?\n\n**Osoba B** (0:06): Dobře."
      "\n\n**Mluvčí 1** (1:01): Tak čau.", o)
_TG = T + [{"start": 70.0, "end": 80.0, "speaker": "SPEAKER_02"}]
check("0 diar: duch bez textu", w.speaker_order(_S, _TG) == [("SPEAKER_01", 0.2), ("SPEAKER_00", 5.6)]
      and w.assign_speakers(_S, _TG) == w.assign_speakers(_S, T), w.speaker_order(_S, _TG))
sp = w.speech_seconds(_TG)
check("0 diar: speech_seconds", set(sp) == {"SPEAKER_00", "SPEAKER_01", "SPEAKER_02"}
      and abs(sp["SPEAKER_01"] - 65.5) < 1e-9 and abs(sp["SPEAKER_00"] - 3.5) < 1e-9 and abs(sp["SPEAKER_02"] - 10.0) < 1e-9, sp)
check("0 diar: 1 mluvčí se jménem → prostý text",
      w.assign_speakers([(0.0, 1.0, "A"), (2.0, 3.0, "B")], T[:1], {"SPEAKER_01": "Osoba A"}) == "A\nB")
if sys.argv[1:] == ["unit"]:
    print(f"\nSOUHRN: {sum(results)}/{len(results)} PASS")
    sys.exit(0 if all(results) else 1)


WIKI = Path(r"G:\My Drive\Obsidian\Obsidian_Fanda\wiki")


def worker(*extra, env=None, incoming=None, voices=None):
    e = dict(os.environ, **{"VOICE_INBOX_FAKE_SUMMARY": "FAIL", **(env or {})})
    if e["VOICE_INBOX_FAKE_SUMMARY"] == "REAL":
        del e["VOICE_INBOX_FAKE_SUMMARY"]
    return subprocess.run([sys.executable, WORKER, "--incoming", str(incoming or INC), "--processed", str(PROC),
                           "--vault", str(VAULT), "--wiki", str(WIKI), "--state-dir", str(STATE),
                           "--voices", str(voices or ROOT / "voices_none.json"), *extra], env=e,
                          capture_output=True, text=True, stdin=subprocess.DEVNULL)


def state():
    p = STATE / "state.json"
    return json.loads(p.read_text("utf-8")) if p.exists() else {}


def notes():
    return sorted(VAULT.rglob("*.md"))


def put(src, name, old=True):
    dst = INC / name
    shutil.copy2(src, dst)
    t = OLD if old else time.time()
    os.utime(dst, (t, t))
    return dst


def edit_state(fn):
    st = state(); fn(st)
    (STATE / "state.json").write_text(json.dumps(st), "utf-8")


def make_due():  # přeskočit backoff shrnutí
    edit_state(lambda st: [it.update(summary_next=None) for it in st.values()])


def ff(*args):
    subprocess.run(["ffmpeg", "-nostdin", "-y", "-v", "error", *args], check=True)


# ---------- příprava ----------
shutil.rmtree(ROOT, ignore_errors=True)
for d in (INC, PROC, VAULT, STATE):
    d.mkdir(parents=True)
wav = ROOT / "speech.wav"
subprocess.run(["powershell", "-NoProfile", "-Command",
                "Add-Type -AssemblyName System.Speech; $s=New-Object System.Speech.Synthesis.SpeechSynthesizer; "
                f"$s.SetOutputToWaveFile('{wav}'); $s.Speak('Call the supplier tomorrow about the absorber panels. "
                "Then send the invoice to Ivan.'); $s.Dispose()"], check=True)
speech = ROOT / "speech.m4a"; ff("-i", str(wav), "-c:a", "aac", "-b:a", "64k", str(speech))
silence = ROOT / "silence.m4a"; ff("-f", "lavfi", "-i", "anullsrc=r=48000:cl=mono", "-t", "10", "-c:a", "aac", str(silence))
webm = ROOT / "speech.webm"; ff("-i", str(wav), "-c:a", "libopus", str(webm))
corrupt = ROOT / "corrupt.m4a"; corrupt.write_bytes(os.urandom(50_000))

# 1) normální průchod (skutečný whisper na GPU)
put(speech, "20261127-101500.m4a")
t = time.time(); r = worker(); el = time.time() - t
s = state().get("20261127-101500", {})
n = notes()
check("1 normal: archived", s.get("status") == "archived", (s, r.stderr[-500:]))
check("1 normal: audio v processed/2026-11", (PROC / "2026-11" / "20261127-101500.m4a").exists())
check("1 normal: incoming prázdné", not (INC / "20261127-101500.m4a").exists())
check("1 normal: 1 poznámka v nezarazeno", len(n) == 1 and n[0].parent.name == "nezarazeno", n)
txt = n[0].read_text("utf-8") if n else ""
check("1 normal: přepis neprázdný", s.get("chars", 0) > 10 and "status: needs-summary" in txt, txt[-300:])
print(f"     (běh {el:.1f} s, přepis {s.get('transcribe_s')} s)\n" + txt)

# 2) duplikát: opakovaný běh + znovu nahraný týž soubor
before = (STATE / "state.json").read_text("utf-8")
worker()
check("2 dup: opakovaný běh nic nezmění (backoff shrnutí)", (STATE / "state.json").read_text("utf-8") == before
      and len(notes()) == 1 and state()["20261127-101500"]["summary_attempts"] == 1)
put(speech, "20261127-101500.m4a"); worker()
check("2 dup: re-upload → processed/…-dup1, žádná nová poznámka",
      (PROC / "2026-11" / "20261127-101500-dup1.m4a").exists() and len(notes()) == 1 and not any(INC.iterdir()))

# 3) pád uprostřed (po transcribed, pak po noted)
fake = {"VOICE_INBOX_FAKE_TRANSCRIPT": "testovací přepis"}
put(speech, "20261127-110000.m4a")
r = worker(env=dict(fake, VOICE_INBOX_CRASH_AFTER="transcribed"))
check("3 crash@transcribed: exit 3, stav transcribed", r.returncode == 3 and state()["20261127-110000"]["status"] == "transcribed")
worker(env=fake)
check("3 crash@transcribed: doběhne, 1 poznámka", state()["20261127-110000"]["status"] == "archived"
      and len([p for p in notes() if "1100" in p.name]) == 1)
put(speech, "20261127-120000.m4a")
r = worker(env=dict(fake, VOICE_INBOX_CRASH_AFTER="noted"))
check("3 crash@noted: exit 3, poznámka už existuje", r.returncode == 3 and state()["20261127-120000"]["status"] == "noted")
worker(env=fake)
check("3 crash@noted: doběhne, pořád 1 poznámka", state()["20261127-120000"]["status"] == "archived"
      and len([p for p in notes() if "1200" in p.name]) == 1)
# pád mezi zápisem poznámky a uložením stavu = stav transcribed, poznámka existuje → nesmí vzniknout druhá
st = state(); st["20261127-120000"]["status"] = "transcribed"
(STATE / "state.json").write_text(json.dumps(st), "utf-8")
shutil.move(str(PROC / "2026-11" / "20261127-120000.m4a"), str(INC / "20261127-120000.m4a"))
worker(env=fake)
check("3 crash mezi note a stavem: bez duplikátu poznámky", len([p for p in notes() if "1200" in p.name]) == 1
      and state()["20261127-120000"]["status"] == "archived")

# 4) poškozené audio → 3 pokusy → failed, soubor zůstává
put(corrupt, "20261127-130000.m4a")
for _ in range(3):
    worker(env=fake)
s = state()["20261127-130000"]
check("4 corrupt: failed po 3 pokusech, soubor zůstal", s["status"] == "failed" and s["attempts"] == 3
      and (INC / "20261127-130000.m4a").exists(), s)
worker(env=fake)
check("4 corrupt: failed se dál nezkouší", state()["20261127-130000"]["attempts"] == 3)

# 5) ticho (skutečný whisper)
put(silence, "20261127-140000.m4a"); worker()
n5 = [p for p in notes() if "1400" in p.name]
check("5 ticho: poznámka s označením ticha", state()["20261127-140000"]["status"] == "archived" and n5
      and "ticho" in n5[0].read_text("utf-8"), state()["20261127-140000"])

# 6) webm z MediaRecorderu (Chrome/Android) – skutečný whisper
put(webm, "20261127-150000.webm"); worker()
check("6 webm: archived", state()["20261127-150000"]["status"] == "archived", state()["20261127-150000"])

# 7) G: nepřipojený
r = worker(incoming=ROOT / "neexistuje")
check("7 G: chybí: exit 0, varování v logu", r.returncode == 0 and "není dostupné" in (STATE / "worker.log").read_text("utf-8"))

# 8) čerstvý soubor (ještě se synchronizuje) se přeskočí
put(speech, "20261127-160000.m4a", old=False); worker(env=fake)
check("8 čerstvý: zatím nezpracován", "20261127-160000" not in state() and (INC / "20261127-160000.m4a").exists())

# 9) mutex: dva souběžné běhy
os.utime(INC / "20261127-160000.m4a", (OLD, OLD))
out = []
th = [threading.Thread(target=lambda: out.append(worker())) for _ in range(2)]  # skutečný whisper: načtení modelu trvá
th[0].start(); time.sleep(1.5); th[1].start()
for x in th: x.join()
logtxt = (STATE / "worker.log").read_text("utf-8")
check("9 mutex: druhý běh skončil, 1 poznámka", "jiná instance běží" in logtxt
      and len([p for p in notes() if "1600" in p.name]) == 1)


# ---------- F2 ----------
def note_of(rid):
    return Path(state()[rid]["note"])


check("10 F2 příprava: 101500 a 110000 needs-summary",
      all(state()[r].get("note_status") == "needs-summary" for r in ("20261127-101500", "20261127-110000")),
      {r: state()[r].get("note_status") for r in state()})
# 11) simulace pádu v resummarize: nová poznámka 110000 už v ae/ existuje, stará zůstala
old110 = note_of("20261127-110000")
pre = (VAULT / "ae" / "2026-11-27-1100-predchozi-beh.md")
pre.parent.mkdir(exist_ok=True)
pre.write_text(old110.read_text("utf-8").replace("_Čeká na shrnutí._", "shrnuto"), "utf-8")
# 12) 120000 ručně upravená poznámka (značka pryč) → nesahat
n120 = note_of("20261127-120000")
n120.write_text(n120.read_text("utf-8").replace("_Čeká na shrnutí._", "Moje ruční poznámka."), "utf-8")
n120_before = n120.read_text("utf-8")
fake_sm = json.dumps({"domain": "ae", "title": "Dodavatel absorbérů \"test\"", "slug": "Špatný Slug!",
                      "summary": "Zavolat dodavateli.", "tasks": ["Zavolat dodavateli"], "tags": ["Absorbéry", "voice-note", "ae"],
                      "related": ["neexistujici-stranka", "acoustic-empire", "[[boommount]]"]})
make_due()
worker(env={"VOICE_INBOX_FAKE_SUMMARY": fake_sm})
s = state()["20261127-101500"]
nn = Path(s["note"]); t = nn.read_text("utf-8") if nn.exists() else ""
check("10 resummary: přesun do ae/, stará smazána", s["note_status"] == "summarized" and nn.parent.name == "ae"
      and nn.exists() and len([p for p in notes() if "1015" in p.name]) == 1, (s, notes()))
check("10 resummary: slug ze title, jen existující related + hub, tagy", "dodavatel-absorberu-test" in nn.name
      and "[[neexistujici-stranka]]" not in t and "[[acoustic-empire]]" in t
      and "tags: [voice-note, ae, absorbery]" in t and "- [ ] Zavolat dodavateli" in t, t[:900])
print(t)
check("11 resummary po pádu: převezme existující, bez nové", note_of("20261127-110000") == pre
      and not old110.exists() and len([p for p in notes() if "1100" in p.name]) == 1, notes())
check("12 ručně upravená: nezměněna, manual", state()["20261127-120000"]["note_status"] == "manual"
      and n120.read_text("utf-8") == n120_before)
before = (STATE / "state.json").read_text("utf-8")
worker(env={"VOICE_INBOX_FAKE_SUMMARY": fake_sm})
check("10 resummary: další běh nic nemění", (STATE / "state.json").read_text("utf-8") == before)

# 13) strop pokusů o shrnutí
R = "20261127-170000"
put(speech, R + ".m4a")
worker(env=fake); worker(env=fake)
s = state()[R]
check("13 FAIL: 1 pokus, další až po backoffu (~10 min)", s["summary_attempts"] == 1 and s["summary_next"] > time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(time.time() + 540)), s)
edit_state(lambda st: st[R].update(summary_attempts=5, summary_next=None))
worker(env=fake); make_due(); worker(env=fake)
s = state()[R]
check("13 FAIL: strop 6 pokusů, poznámka needs-summary zůstává", s["summary_attempts"] == 6
      and s["note_status"] == "needs-summary" and note_of(R).exists(), s)

# 14) skutečný Claude: 3 domény
pages = {p.stem for p in WIKI.rglob("*.md")}
cases = {
    "20261128-080000": ("osobni", "Ráno nezapomenout objednat Aničku k zubaři na příští týden a v sobotu vyměnit "
                        "baterky v termostatu v obýváku, ten Home Assistant pořád hlásí slabou baterii."),
    "20261128-090000": ("zlin-city", "Nápad do Zlín City, pro Sound Set tramvaje udělat jemnější brzdění, "
                        "Plop Low je moc tvrdý. Napsat Slávimu, ať v MetaSoundu přidá random pitch."),
    "20261128-100000": ("ae", "Ivan říkal, že ten zákazník ze studia chce osm absorbérů a dva difuzory, "
                        "do pátku mu poslat kalkulaci a zjistit u dodavatele cenu tkaniny."),
}
for rid, (dom, text) in cases.items():
    put(speech, rid + ".m4a")
    t0 = time.time(); worker(env={"VOICE_INBOX_FAKE_TRANSCRIPT": text, "VOICE_INBOX_FAKE_SUMMARY": "REAL"})
    s = state()[rid]; nn = Path(s["note"]); t = nn.read_text("utf-8")
    links = __import__("re").findall(r"\[\[([^\]]+)\]\]", t)
    check(f"14 claude {dom}: složka a status", nn.parent.name == dom and s["note_status"] == "summarized", (s, nn))
    check(f"14 claude {dom}: všechny odkazy existují", links and all(l in pages for l in links) or dom == "osobni"
          and all(l in pages for l in links), links)
    print(f"     ({time.time() - t0:.1f} s) {nn.name}\n" + t.split("## Přepis")[0])

# 15) diarizace (fake segmenty + fake úseky; reálný pyannote se testuje ručně)
long = ROOT / "long.m4a"; ff("-f", "lavfi", "-i", "anullsrc=r=48000:cl=mono", "-t", "61", "-c:a", "aac", str(long))
segs = json.dumps([[0.5, 3, "Kdy dorazí panely?"], [4, 7, "Ve čtvrtek."]])
turns = json.dumps([{"start": 0, "end": 3.5, "speaker": "SPEAKER_00"}, {"start": 3.8, "end": 8, "speaker": "SPEAKER_01"}])
put(long, "20261129-090000.m4a"); worker(env={"VOICE_INBOX_FAKE_SEGMENTS": segs, "VOICE_INBOX_FAKE_DIAR": turns})
t = note_of("20261129-090000").read_text("utf-8")
check("15 diar: repliky v poznámce", "**Mluvčí 1** (0:00): Kdy dorazí panely?\n\n**Mluvčí 2** (0:04): Ve čtvrtek." in t, t)
check("15 diar: speakers ve frontmatteru", "\nspeakers: 2\n" in t and state()["20261129-090000"]["speakers"] == 2,
      (t[:400], state()["20261129-090000"]))
put(long, "20261129-090100.m4a"); worker(env={"VOICE_INBOX_FAKE_SEGMENTS": segs, "VOICE_INBOX_FAKE_DIAR": "FAIL"})
t = note_of("20261129-090100").read_text("utf-8")
check("15 diar FAIL: prostý přepis, poznámka vznikla", "Kdy dorazí panely?\nVe čtvrtek." in t and "speakers:" not in t, t)
put(speech, "20261129-090200.m4a"); worker(env={"VOICE_INBOX_FAKE_SEGMENTS": segs, "VOICE_INBOX_FAKE_DIAR": turns})
check("15 diar: krátká nahrávka bez diarizace", "Mluvčí" not in note_of("20261129-090200").read_text("utf-8"))
make_due(); worker(env={"VOICE_INBOX_FAKE_SUMMARY": fake_sm})  # fake_sm z testu 11
t = note_of("20261129-090000").read_text("utf-8")
check("15 diar: dosumarizace zachová repliky a speakers", state()["20261129-090000"]["note_status"] == "summarized"
      and "**Mluvčí 2** (0:04): Ve čtvrtek." in t and "\nspeakers: 2\n" in t, t)
def worker_log(voices=None, **env):  # spustí worker a vrátí, co během běhu přibylo do worker.log
    lg = STATE / "worker.log"; n = len(lg.read_text("utf-8")) if lg.exists() else 0
    worker(env=env, voices=voices); return lg.read_text("utf-8")[n:]


put(long, "20261129-090300.m4a")
lg = worker_log(VOICE_INBOX_FAKE_SEGMENTS=segs, VOICE_INBOX_DIAR_PY=str(ROOT / "neni" / "python.exe"))
check("15 diar bez venv: poznámka bez mluvčích + warning",
      state()["20261129-090300"]["status"] == "archived" and "speakers:" not in note_of("20261129-090300").read_text("utf-8")
      and "diarizace selhala" in lg and "chybí diar-venv" in lg, lg)
put(long, "20261129-090400.m4a")
lg = worker_log(VOICE_INBOX_FAKE_SEGMENTS=segs, VOICE_INBOX_DIAR_PY=sys.executable)  # python bez torch → rc≠0
check("15 diar rc≠0: poznámka bez mluvčích + warning s rc",
      state()["20261129-090400"]["status"] == "archived" and "speakers:" not in note_of("20261129-090400").read_text("utf-8")
      and "diarizace selhala" in lg and "rc=" in lg, lg)
put(long, "20261129-090500.m4a")  # ticho ≥ 60 s: bez textu se nediarizuje
lg = worker_log(VOICE_INBOX_FAKE_SEGMENTS="[]", VOICE_INBOX_FAKE_DIAR="FAIL")
check("15 diar: bez textu se nediarizuje", state()["20261129-090500"]["status"] == "archived"
      and "diarizace" not in lg and state()["20261129-090500"].get("diarize_s") is None, (lg, state()["20261129-090500"]))
turns3 = json.dumps(json.loads(turns) + [{"start": 50, "end": 55, "speaker": "SPEAKER_02"}])
put(long, "20261129-090600.m4a")
lg = worker_log(VOICE_INBOX_FAKE_SEGMENTS=segs, VOICE_INBOX_FAKE_DIAR=turns3)
check("15 diar: log s počtem z pyannote", "diarizace 2 mluvčí (pyannote 3)" in lg, lg)
DIAR_PY = Path(os.environ["LOCALAPPDATA"]) / "voice_inbox" / "diar-venv" / "Scripts" / "python.exe"
r = subprocess.run([str(DIAR_PY), "-c", "import sys; sys.path.insert(0, sys.argv[1]); import diarize; "
                    "from pyannote.audio.telemetry.metrics import is_metrics_enabled; import huggingface_hub.constants as c; "
                    "print(is_metrics_enabled(), c.HF_HUB_OFFLINE)", str(Path(w.__file__).parent)],
                   capture_output=True, text=True, env={k: v for k, v in os.environ.items()
                                                       if k not in ("PYANNOTE_METRICS_ENABLED", "HF_HUB_OFFLINE")})
check("15 diar: bez telemetrie pyannote a offline HF", r.stdout.strip().splitlines()[-1:] == ["False True"],
      (r.returncode, r.stdout[-200:], r.stderr[-500:]))
r = subprocess.run([str(DIAR_PY), str(Path(w.__file__).with_name("diarize.py")), str(ROOT / "neni.m4a")],
                   capture_output=True, text=True, env=dict(os.environ, CUDA_VISIBLE_DEVICES="-1"))
check("15 diar: bez CUDA hned exit≠0", r.returncode != 0 and "CUDA" in r.stderr, (r.returncode, r.stderr[-300:]))
saved = os.environ.pop("HF_TOKEN", None)
check("15 diar: token z registru", bool(w.hf_token()))
if saved is not None:
    os.environ["HF_TOKEN"] = saved

# 16) rozpoznání známých hlasů (fake otisky; jen „Osoba A/B“, profily v dočasném ROOT)
VOICES, VOICES_BAD = ROOT / "voices.json", ROOT / "voices_bad.json"
VOICES.write_text(json.dumps({
    "Osoba A": [{"rid": "x", "spk": "S", "emb": [1, 0, 0, 0], "speech_s": 30}],
    "Osoba B": [{"rid": "y", "spk": "S", "emb": [0, 1, 0, 0], "speech_s": 30}]}), "utf-8")
VOICES_BAD.write_text("{nejson", "utf-8")
segs2 = json.dumps([[0.5, 3, "Kdy dorazí panely?"], [31, 34, "Ve čtvrtek."]])
turns2 = [{"start": 0, "end": 30, "speaker": "SPEAKER_00"}, {"start": 30, "end": 61, "speaker": "SPEAKER_01"}]


def diar_env(embs, extra_turns=()):
    return {"VOICE_INBOX_FAKE_SEGMENTS": segs2,
            "VOICE_INBOX_FAKE_DIAR": json.dumps({"turns": turns2 + list(extra_turns), "embeddings": embs})}


def emb_of(rid):
    p = STATE / "embeddings" / f"{rid}.json"
    return json.loads(p.read_text("utf-8")) if p.exists() else None


put(long, "20261129-110000.m4a")
worker(env=diar_env({"SPEAKER_00": [1, .2, 0, 0], "SPEAKER_01": [.2, 1, 0, 0]}), voices=VOICES)
t = note_of("20261129-110000").read_text("utf-8"); e = emb_of("20261129-110000")
check("16 hlasy: oba rozpoznaní", "**Osoba A** (0:00): Kdy dorazí panely?\n\n**Osoba B** (0:31): Ve čtvrtek." in t
      and '\nspeakers: 2\nvoices: ["Osoba A 0.98", "Osoba B 0.98"]\n' in t
      and e and e["speakers"]["SPEAKER_00"]["label"] == "Osoba A" and e["speakers"]["SPEAKER_00"]["orig_label"] == "Osoba A"
      and e["speakers"]["SPEAKER_01"]["label"] == "Osoba B" and e["speakers"]["SPEAKER_00"]["manual"] is False
      and e["speakers"]["SPEAKER_00"]["first_s"] == 0.5 and e["turns"] == turns2, (t[:500], e))
put(long, "20261129-110100.m4a")
worker(env=diar_env({"SPEAKER_00": [1, .2, 0, 0], "SPEAKER_01": [0, 1, 0, 1.2]}), voices=VOICES)
t = note_of("20261129-110100").read_text("utf-8"); e = emb_of("20261129-110100")
check("16 hlasy: jeden nerozpoznaný", "**Osoba A** (0:00): Kdy dorazí panely?\n\n**Mluvčí 2** (0:31): Ve čtvrtek." in t
      and 'voices: ["Osoba A 0.98", "Mluvčí 2"]\n' in t and e["speakers"]["SPEAKER_01"]["label"] == "Mluvčí 2"
      and e["speakers"]["SPEAKER_01"]["score"] is None, (t[:500], e))
put(long, "20261129-110150.m4a")
lg = worker_log(voices=VOICES, **diar_env({"SPEAKER_00": [1, .2, 0, 0], "SPEAKER_01": [.2, 1, 0, 0]}))
check("16 hlasy: log se skóre", "hlasy Mluvčí 1→Osoba A 0.98" in lg and "Mluvčí 2→Osoba B 0.98" in lg, lg)
put(long, "20261129-110200.m4a")
worker(env=diar_env({"SPEAKER_00": [1, .2, 0, 0], "SPEAKER_01": [.2, 1, 0, 0], "SPEAKER_02": [0, 1, 0, 0]},
                    [{"start": 50, "end": 55, "speaker": "SPEAKER_02"}]), voices=VOICES)
t = note_of("20261129-110200").read_text("utf-8"); e = emb_of("20261129-110200")
sp = e["speakers"] if e else {}
check("16 hlasy: duch", 'voices: ["Osoba A 0.98", "Osoba B 0.98"]' in t and sp["SPEAKER_01"]["label"] == "Osoba B"
      and sp["SPEAKER_01"]["score"] is not None and sp["SPEAKER_02"]["label"] is None
      and sp["SPEAKER_02"]["orig_label"] is None and sp["SPEAKER_02"]["score"] is None
      and "Osoba B" not in [s["label"] for k, s in sp.items() if k != "SPEAKER_01"], (t[:500], e))
put(long, "20261129-110300.m4a")
worker(env={"VOICE_INBOX_FAKE_SEGMENTS": segs2, "VOICE_INBOX_FAKE_DIAR": json.dumps(
    {"turns": [{"start": 0, "end": 61, "speaker": "SPEAKER_00"}], "embeddings": {"SPEAKER_00": [1, .2, 0, 0]}})},
       voices=VOICES)
t = note_of("20261129-110300").read_text("utf-8")
check("16 hlasy: monolog", "**" not in t.split("## Přepis")[1] and "Kdy dorazí panely?\nVe čtvrtek." in t
      and 'voices: ["Osoba A 0.98"]' in t and "speakers:" not in t, t[:500])
put(long, "20261129-110400.m4a")
lg = worker_log(voices=VOICES_BAD, **diar_env({"SPEAKER_00": [1, .2, 0, 0], "SPEAKER_01": [.2, 1, 0, 0]}))
t = note_of("20261129-110400").read_text("utf-8")
check("16 hlasy: poškozený voices.json", "**Mluvčí 1** (0:00)" in t and "**Mluvčí 2** (0:31)" in t and "voices:" not in t
      and "rozpoznání hlasů selhalo" in lg and emb_of("20261129-110400") is None, (t[:500], lg))
put(long, "20261129-110500.m4a")
worker(env={"VOICE_INBOX_FAKE_SEGMENTS": segs2, "VOICE_INBOX_FAKE_DIAR": "FAIL"}, voices=VOICES)
t = note_of("20261129-110500").read_text("utf-8")
check("16 hlasy: diarizace selhala → bez rozpoznání", "voices:" not in t and "**" not in t.split("## Přepis")[1]
      and emb_of("20261129-110500") is None, t[:500])
make_due(); worker(env={"VOICE_INBOX_FAKE_SUMMARY": fake_sm}, voices=VOICES)
t = note_of("20261129-110100").read_text("utf-8")
check("16 hlasy: voices přežije dosumarizaci", state()["20261129-110100"]["note_status"] == "summarized"
      and 'voices: ["Osoba A 0.98", "Mluvčí 2"]' in t, t[:600])


# 17) voices.py: assign / forget / list (fake otisky; jen „Osoba A/B/C“)
import re  # noqa: E402
import voices as vcs  # noqa: E402

VOICES_PY = str(Path(WORKER).with_name("voices.py"))


def voices(*args, env=None):
    """Spustí voices.py (vždy s --voices z ROOT); vrací (proces, poslední řádek stdout)."""
    r = subprocess.run([sys.executable, VOICES_PY, "--state-dir", str(STATE), "--vault", str(VAULT),
                        "--voices", str(VOICES), *args], env=dict(os.environ, **(env or {})),
                       capture_output=True, text=True, encoding="utf-8", stdin=subprocess.DEVNULL)
    lines = r.stdout.strip().splitlines()
    return r, (lines[-1] if lines else "")


def prof(name):
    return json.loads(VOICES.read_text("utf-8")).get(name, [])


check("17 pomocné: map_labels_by_times a speaker_at",
      vcs.map_labels_by_times("**Mluvčí 1** (0:00): a\n\n**Mluvčí 2** (0:04): b\n\n**Mluvčí 1** (0:06): c",
                              [{"start": 0, "end": 3.5, "speaker": "S0"}, {"start": 3.8, "end": 8, "speaker": "S1"}])
      == {"Mluvčí 2": "S1"}  # Mluvčí 1: jen 1 z 2 replik v úseku S0 (0:06 patří S1) → pod 80 %
      and vcs.speaker_at([{"start": 1, "end": 2, "speaker": "S0"}], 1.5) == "S0"
      and vcs.speaker_at([{"start": 1, "end": 2, "speaker": "S0"}], 2.5) is None
      and vcs.parse_time("1:02:05") == 3725 and vcs.parse_time("0:30") == 30)

segs3 = json.dumps([[0.5, 3, "Kdy dorazí panely?"], [52, 55, "Ve čtvrtek."]])
put(long, "20261129-120000.m4a")
worker(env=diar_env({"SPEAKER_00": [1, .2, 0, 0], "SPEAKER_01": [0, 0, 1, 0]}), voices=VOICES)
put(long, "20261129-120100.m4a")
worker(env={"VOICE_INBOX_FAKE_SEGMENTS": segs3, "VOICE_INBOX_FAKE_DIAR": json.dumps(
    {"turns": [{"start": 0, "end": 51, "speaker": "SPEAKER_00"}, {"start": 51, "end": 61, "speaker": "SPEAKER_01"}],
     "embeddings": {"SPEAKER_00": [1, .2, 0, 0], "SPEAKER_01": [0, 0, 0, 1]}})}, voices=VOICES)
check("17 příprava: 120000 a 120100 mají Mluvčí 2", all(
    "**Mluvčí 2** (" in note_of(r).read_text("utf-8") and emb_of(r) for r in ("20261129-120000", "20261129-120100")))

n110 = note_of("20261129-110100"); old_n = n110.read_text("utf-8")
r, last = voices("assign", "20261129-110100", "Osoba B", "--label", "Mluvčí 2")
t = n110.read_text("utf-8"); e = emb_of("20261129-110100")["speakers"]["SPEAKER_01"]
tr = (STATE / "transcripts" / "20261129-110100.txt").read_text("utf-8")
check("17 assign: přejmenuje a přidá vzorek", last.startswith("VOICES_OK") and "**Osoba B** (0:31)" in t
      and 'voices: ["Osoba A 0.98", "Osoba B (potvrzeno)"]' in t and "**Osoba B** (0:31)" in tr
      and len(prof("Osoba B")) == 2 and e["label"] == "Osoba B" and e["manual"] is True and e["score"] is None
      and e["orig_label"] == "Mluvčí 2", (r.stdout, r.stderr[-300:], t[:500]))
r, last = voices("assign", "20261129-110100", "Osoba B", "--label", "Mluvčí 2")
check("17 assign: idempotentní", last.startswith("VOICES_OK") and n110.read_text("utf-8") == t
      and len(prof("Osoba B")) == 2, (r.stdout, r.stderr[-300:]))
w.atomic_write(n110, old_n); (STATE / "transcripts" / "20261129-110100.txt").write_text(  # pád po zápisu embeddings
    "**Osoba A** (0:00): Kdy dorazí panely?\n\n**Mluvčí 2** (0:31): Ve čtvrtek.", "utf-8")
r, last = voices("assign", "20261129-110100", "Osoba B", "--label", "Mluvčí 2")
check("17 assign: dokončení po pádu", last.startswith("VOICES_OK") and n110.read_text("utf-8") == t
      and "**Osoba B** (0:31)" in (STATE / "transcripts" / "20261129-110100.txt").read_text("utf-8")
      and len(prof("Osoba B")) == 2, (r.stdout, r.stderr[-300:]))
r, last = voices("assign", "20261129-110100", "Osoba A", "--label", "Osoba B")
check("17 assign: name-taken", last == "VOICES_FAIL name-taken" and n110.read_text("utf-8") == t, (r.stdout, r.stderr[-300:]))

n120 = note_of("20261129-120000")
r, last = voices("assign", "20261129-120000", "Osoba B", "--label", "Mluvčí 2")
check("17 assign: unlike-profile", last == "VOICES_FAIL unlike-profile" and len(prof("Osoba B")) == 2
      and "**Mluvčí 2** (0:31)" in n120.read_text("utf-8")
      and emb_of("20261129-120000")["speakers"]["SPEAKER_01"]["label"] == "Mluvčí 2", (r.stdout, r.stderr[-300:]))
r, last = voices("assign", "20261129-120000", "Osoba B", "--label", "Mluvčí 2", "--force")
check("17 assign: --force", last.startswith("VOICES_OK") and len(prof("Osoba B")) == 3
      and "**Osoba B** (0:31)" in n120.read_text("utf-8"), (r.stdout, r.stderr[-300:]))
before = n120.read_text("utf-8")
r, last = voices("forget", "Osoba B", "20261129-120000")
check("17 forget", last.startswith("VOICES_OK") and len(prof("Osoba B")) == 2
      and emb_of("20261129-120000")["speakers"]["SPEAKER_01"]["manual"] is False
      and n120.read_text("utf-8") == before, (r.stdout, r.stderr[-300:]))
r, last = voices("forget", "Osoba B", "20261129-120000")
check("17 forget: už není → no-sample", last == "VOICES_FAIL no-sample", (r.stdout,))

n121 = note_of("20261129-120100")
r, last = voices("assign", "20261129-120100", "Osoba C", "--label", "Mluvčí 2")
check("17 assign: krátký vzorek", "VOICES_WARN sample-too-short" in r.stdout and last.startswith("VOICES_OK")
      and "Osoba C" not in json.loads(VOICES.read_text("utf-8")) and "**Osoba C** (0:52)" in n121.read_text("utf-8"),
      (r.stdout, r.stderr[-300:]))

os.remove(STATE / "embeddings" / "20261129-090000.json")
d15 = json.dumps({"turns": json.loads(turns), "embeddings": {"SPEAKER_00": [0, 0, 0, 1], "SPEAKER_01": [0, 0, 1, 1]}})
r, last = voices("assign", "20261129-090000", "Osoba C", "--label", "Mluvčí 2", env={"VOICE_INBOX_FAKE_DIAR": d15})
e = emb_of("20261129-090000")
check("17 assign: re-diarizace podle časů", last.startswith("VOICES_OK") and "VOICES_WARN sample-too-short" in r.stdout
      and "**Osoba C** (0:04)" in note_of("20261129-090000").read_text("utf-8") and e
      and e["speakers"]["SPEAKER_01"]["label"] == "Osoba C" and e["speakers"]["SPEAKER_01"]["orig_label"] == "Mluvčí 2"
      and e["speakers"]["SPEAKER_00"]["orig_label"] == "Mluvčí 1" and e["speakers"]["SPEAKER_01"]["first_s"] == 3.8,
      (r.stdout, r.stderr[-300:], e))

n090 = note_of("20261129-090100"); before = n090.read_text("utf-8")
d1 = json.dumps({"turns": [{"start": 0, "end": 61, "speaker": "SPEAKER_00"}], "embeddings": {"SPEAKER_00": [1, .2, 0, 0]}})
r, last = voices("assign", "20261129-090100", "Osoba A", "--label", "Mluvčí 1", env={"VOICE_INBOX_FAKE_DIAR": d1})
check("17 assign: prostý přepis chce --at", last == "VOICES_FAIL needs-at" and n090.read_text("utf-8") == before, (r.stdout, r.stderr[-300:]))
r, last = voices("assign", "20261129-090100", "Osoba A", "--at", "0:30", env={"VOICE_INBOX_FAKE_DIAR": d1})
after = n090.read_text("utf-8")
check("17 assign: prostý přepis s --at", last.startswith("VOICES_OK") and 'voices: ["Osoba A (potvrzeno)"]' in after
      and re.sub(r"voices: .*\n", "", after) == before and (STATE / "transcripts" / "20261129-090100.txt").read_text("utf-8")
      == "Kdy dorazí panely?\nVe čtvrtek.", (r.stdout, r.stderr[-300:], after[:400]))

n110 = note_of("20261129-110000"); moved = VAULT / "jina" / n110.name
moved.parent.mkdir(); shutil.move(str(n110), str(moved))
r, last = voices("assign", "20261129-110000", "Osoba A", "--label", "Osoba A")
check("17 assign: přesunutá poznámka", last.startswith("VOICES_OK") and not n110.exists()
      and 'voices: ["Osoba A (potvrzeno)", "Osoba B 0.98"]' in moved.read_text("utf-8"), (r.stdout, r.stderr[-300:]))

r, last = voices("assign", "20991231-000000", "Osoba A", "--label", "Mluvčí 1")
check("17 assign: unknown-rid", last == "VOICES_FAIL unknown-rid", r.stdout)
r, last = voices("assign", "20261129-110100", "Osoba C", "--label", "mluvčí 2")
check("17 assign: unknown-label", last == "VOICES_FAIL unknown-label" and "Osoba A" in r.stdout
      and "Osoba B" in r.stdout and "VOICES_WARN" in r.stdout, r.stdout)

put(long, "20261129-120300.m4a")  # oprava záměny: vzorek (rid, spk) přejde od Osoby B k Osobě C
worker(env=diar_env({"SPEAKER_00": [1, .2, 0, 0], "SPEAKER_01": [0, 1, 0, -1.2]}), voices=VOICES)  # k Osobě B 0,64 → worker ji nepozná
r, last = voices("assign", "20261129-120300", "Osoba B", "--label", "Mluvčí 2", "--force")
ok1 = last.startswith("VOICES_OK") and len(prof("Osoba B")) == 3
r, last = voices("assign", "20261129-120300", "Osoba C", "--label", "Osoba B", "--force")
check("17 assign: oprava záměny přesune vzorek", ok1 and last.startswith("VOICES_OK")
      and "VOICES_WARN removed-sample Osoba B" in r.stdout and len(prof("Osoba B")) == 2
      and not any(s["rid"] == "20261129-120300" for s in prof("Osoba B"))
      and [s["rid"] for s in prof("Osoba C")] == ["20261129-120300"], (r.stdout, r.stderr[-300:]))
voices("forget", "Osoba C", "20261129-120300")  # úklid: Osoba C ve voices.json nezůstane
check("17 assign: úklid po opravě záměny", "Osoba C" not in json.loads(VOICES.read_text("utf-8"))
      and len(prof("Osoba B")) == 2)

r, last = voices("list")
check("17 list", last.startswith("VOICES_OK") and re.search(r"^Osoba A: \d+ vzork", r.stdout, re.M)
      and re.search(r"^Osoba B: 2 vzork", r.stdout, re.M) and re.search(r"^matice.*\n\s*Osoba A\s", r.stdout, re.M),
      (r.stdout, r.stderr[-300:]))

# I1: rescan počítá náskok přes VŠECHNY profily – obsazené jméno nesmí dát mluvčímu druhou nejlepší osobu
_v_orig = VOICES.read_bytes()
_vj = json.loads(_v_orig.decode("utf-8"))
_vj["Osoba C"] = [{"rid": "x", "spk": "S", "emb": [1, 1, 0, 0], "speech_s": 30}]
VOICES.write_text(json.dumps(_vj), "utf-8")  # kandidát [1,.35,0,0]: A 0,94, C 0,90 → při zpracování bez jména
put(long, "20261129-130000.m4a")
worker(env=diar_env({"SPEAKER_00": [1, 0, 0, 0], "SPEAKER_01": [1, .35, 0, 0]}), voices=VOICES)
VOICES.write_bytes(_v_orig)  # Osoba C pryč z profilů
e = emb_of("20261129-130000")
check("17 rescan příprava: S0 Osoba A, S1 nerozpoznán", e and e["speakers"]["SPEAKER_00"]["label"] == "Osoba A"
      and e["speakers"]["SPEAKER_01"]["label"] == "Mluvčí 2", e)
vj2 = json.loads(_v_orig.decode("utf-8")); vj2["Osoba C"] = _vj["Osoba C"]
VOICES.write_text(json.dumps(vj2), "utf-8")  # profil C je teď „volný“ – bez náskoku přes A by ho rescan dal S1
r, last = voices("rescan", "--dry-run")
VOICES.write_bytes(_v_orig)
check("17 rescan: náskok přes všechny profily i obsazené jméno", last == "VOICES_OK rescan 0 planned"
      and "20261129-130000" not in r.stdout, (r.stdout, r.stderr[-300:]))

# I2: opakování dřívější opravy po záměně nepřejmenuje cizí repliky
put(long, "20261129-130100.m4a")
worker(env=diar_env({"SPEAKER_00": [1, 0, 0, 0], "SPEAKER_01": [-1, 0, 0, 0]}), voices=VOICES)  # S1 nepodobný nikomu
tr130 = STATE / "transcripts" / "20261129-130100.txt"
r1, l1 = voices("assign", "20261129-130100", "Osoba C", "--label", "Osoba A")
r2, l2 = voices("assign", "20261129-130100", "Osoba A", "--label", "Mluvčí 2", "--force")
swapped = tr130.read_text("utf-8")
r3, l3 = voices("assign", "20261129-130100", "Osoba C", "--at", "0:10")
check("17 assign: opakovaná oprava po záměně nepřejmenuje druhého mluvčího",
      l1.startswith("VOICES_OK") and l2.startswith("VOICES_OK") and l3.startswith("VOICES_OK")
      and "**Osoba C** (0:00)" in swapped and "**Osoba A** (0:31)" in swapped
      and "**Osoba C** (0:00)" in tr130.read_text("utf-8") and "**Osoba A** (0:31)" in tr130.read_text("utf-8")
      and "**Osoba C** (0:31)" not in tr130.read_text("utf-8"), (r1.stdout, r2.stdout, r3.stdout, tr130.read_text("utf-8")))
voices("forget", "Osoba A", "20261129-130100"); voices("forget", "Osoba C", "20261129-130100")  # úklid vzorků
check("17 assign: úklid po záměně", "Osoba C" not in json.loads(VOICES.read_text("utf-8")) and len(prof("Osoba B")) == 2
      and not any(s["rid"] == "20261129-130100" for s in prof("Osoba A")))

# M5: zastaralý embeddings/<rid>.json z dřívějšího běhu nesmí přežít selhání diarizace při opakování
(STATE / "embeddings").mkdir(exist_ok=True)
(STATE / "embeddings" / "20261129-130200.json").write_text('{"turns": [], "speakers": {}}', "utf-8")
put(long, "20261129-130200.m4a")
worker(env={"VOICE_INBOX_FAKE_SEGMENTS": segs2, "VOICE_INBOX_FAKE_DIAR": "FAIL"}, voices=VOICES)
check("17 worker: zastaralé embeddings se při selhání diarizace smažou", emb_of("20261129-130200") is None
      and "voices:" not in note_of("20261129-130200").read_text("utf-8"))

# bootstrap (spec §6): plain transcript před krokem 1/2, dva mluvčí pojmenovaní postupně přes --at
put(long, "20261129-130101.m4a")
worker(env={"VOICE_INBOX_FAKE_SEGMENTS": segs2, "VOICE_INBOX_FAKE_DIAR": "FAIL"}, voices=VOICES)
d2 = json.dumps({"turns": turns2, "embeddings": {"SPEAKER_00": [-1, 0, 0, 0], "SPEAKER_01": [0, -1, 0, 0]}})
n1301 = note_of("20261129-130101")
rb1, lb1 = voices("assign", "20261129-130101", "Osoba C", "--at", "0:10", env={"VOICE_INBOX_FAKE_DIAR": d2})
rb2, lb2 = voices("assign", "20261129-130101", "Osoba E", "--at", "0:40", env={"VOICE_INBOX_FAKE_DIAR": d2})
tb = n1301.read_text("utf-8")
check("17 assign: bootstrap – dva mluvčí postupně přes --at", lb1.startswith("VOICES_OK") and lb2.startswith("VOICES_OK")
      and 'voices: ["Osoba C (potvrzeno)", "Osoba E (potvrzeno)"]' in tb, (rb1.stdout, rb2.stdout, tb[:400]))
voices("forget", "Osoba C", "20261129-130101"); voices("forget", "Osoba E", "20261129-130101")  # úklid
check("17 assign: úklid po bootstrapu", not ({"Osoba C", "Osoba E"} & set(json.loads(VOICES.read_text("utf-8"))))
      and len(prof("Osoba B")) == 2)
# duch v monologu kroku 2 zůstává odmítnutý (orig_label u mluvčího je, u ducha ne)
put(long, "20261129-130102.m4a")
worker(env={"VOICE_INBOX_FAKE_SEGMENTS": segs2, "VOICE_INBOX_FAKE_DIAR": json.dumps(
    {"turns": [{"start": 0, "end": 45, "speaker": "SPEAKER_00"}, {"start": 50, "end": 55, "speaker": "SPEAKER_02"}],
     "embeddings": {"SPEAKER_00": [1, .2, 0, 0], "SPEAKER_02": [-1, 0, 0, 0]}})}, voices=VOICES)
rg, lg2 = voices("assign", "20261129-130102", "Osoba C", "--at", "0:52")
check("17 assign: duch v monologu → no-text", lg2 == "VOICES_FAIL no-text", (rg.stdout, emb_of("20261129-130102")))

# rescan: dodatečné rozpoznání dosud nerozpoznaných mluvčích proti aktuálním profilům
put(long, "20261129-120200.m4a")
worker(env=diar_env({"SPEAKER_00": [1, .2, 0, 0], "SPEAKER_01": [0, 0, 1, 0]}), voices=VOICES)
vj = json.loads(VOICES.read_text("utf-8"))
vj["Osoba D"] = [{"rid": "x", "spk": "S", "emb": [0, 0, 1, 0], "speech_s": 30}]
VOICES.write_text(json.dumps(vj), "utf-8")
n122 = note_of("20261129-120200"); before = n122.read_bytes(); vbefore = VOICES.read_bytes()
r, last = voices("rescan", "--dry-run")
check("17 rescan: dry-run nic nemění", last == "VOICES_OK rescan 1 planned"
      and "20261129-120200: Mluvčí 2 → Osoba D 1.00" in r.stdout and n122.read_bytes() == before
      and VOICES.read_bytes() == vbefore and emb_of("20261129-120200")["speakers"]["SPEAKER_01"]["label"] == "Mluvčí 2",
      (r.stdout, r.stderr[-300:]))
b110 = note_of("20261129-110100").read_text("utf-8")
r, last = voices("rescan")
t = n122.read_text("utf-8"); e = emb_of("20261129-120200")["speakers"]["SPEAKER_01"]
check("17 rescan: přejmenuje jen nerozpoznané", last == "VOICES_OK rescan 1 renamed" and "**Osoba D** (0:31)" in t
      and '"Osoba D 1.00"' in t and "**Osoba D** (0:31)" in (STATE / "transcripts" / "20261129-120200.txt").read_text("utf-8")
      and "Osoba B (potvrzeno)" in b110 and note_of("20261129-110100").read_text("utf-8") == b110
      and len(prof("Osoba D")) == 1 and e["label"] == "Osoba D" and e["manual"] is False
      and e["orig_label"] == "Mluvčí 2" and e["score"] is not None, (r.stdout, r.stderr[-300:], t[:500]))
r, last = voices("rescan")
check("17 rescan: opakovaně nic", last == "VOICES_OK rescan 0 renamed" and n122.read_text("utf-8") == t, (r.stdout,))


print(f"\nSOUHRN: {sum(results)}/{len(results)} PASS")
