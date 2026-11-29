# Krok 2 – rozpoznání známých hlasů – implementační plán

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Repliky známých hlasů se v přepisu podepíšou jménem (`**Osoba A** (0:11): …`) a profily hlasů přibývají jen příkazem `voices.py` na pokyn autora.

**Architecture:** `diarize.py` (diar-venv) navíc vrací otisky mluvčích z pyannote. Worker je v čistém Pythonu porovná s profily ve `voices.json` (nový modul `voice_match.py`), uloží `embeddings/<rid>.json` jako zdroj pravdy o mluvčích nahrávky a podle něj renderuje repliky a `voices:` ve frontmatteru. CLI `voices.py` (assign/forget/list/rescan) mění profily, embeddings, transkript i poznámku – idempotentně.

**Tech Stack:** Python 3.13 stdlib (worker, `C:\Python313`), pyannote 4.1.1 v diar-venv, testy vlastním harness `worker/test_worker.py` (ne pytest).

**Spec:** `docs/superpowers/specs/2026-11-29-voice-enrollment-step2-design.md`

## Global Constraints

- Vše lokálně; diar-venv offline (`HF_HUB_OFFLINE`, telemetrie vypnutá – beze změny z kroku 1).
- Repo je **veřejné**: žádná skutečná jména, otisky ani cesty k osobním nahrávkám v kódu, testech ani commitech. Testy jen „Osoba A/B/C“, data v dočasném `ROOT` testu.
- Worker, `voice_match.py` a `voices.py` jen stdlib (žádný numpy) – běží v `C:\Python313`.
- Konstanty (`voice_match.py`): `MATCH_MIN = 0.70`, `MATCH_MARGIN = 0.10`, `MIN_SPEECH_S = 8.0`, `MIN_SAMPLE_S = 20.0`, `UNLIKE_MAX = 0.50`. Mutex v `voices.py`: čekání max. 600 s, polling 5 s.
- Chyba rozpoznání hlasů nikdy neblokuje poznámku → warning + výstup kroku 1.
- Výstup `voices.py`: poslední řádek `VOICES_OK …` nebo `VOICES_FAIL <důvod>` (exit 0 / 1), varování řádky `VOICES_WARN …`.
- Formát `voices:` ve frontmatteru: `voices: ["Osoba A 0.97", "Mluvčí 2"]` (`json.dumps(…, ensure_ascii=False)`), ručně potvrzený `"<jméno> (potvrzeno)"`, skóre na 2 desetinná místa.
- Testy nikdy nečtou skutečný `%LOCALAPPDATA%\voice_inbox\voices.json`: helper `worker()` v testu dostane parametr `voices=ROOT / "voices_none.json"` a **vždy** předá `--voices` (upravit v Task 4); `voices.py` v testech také vždy s `--voices`.
- Testy: `python worker\test_worker.py` (vše), `python worker\test_worker.py unit` (jen sekce 0). Nová rid **20261129-1100xx / 1200xx** – před přidáním dalších vypiš všechna rid v testu (`grep -o "20[0-9]\{6\}-[0-9]\{6\}"`) a ověř, že nekolidují.
- Vývoj ve worktree `voice-inbox-voices` na větvi `feat/voices` (úloha Plánovače běží z checkoutu `main`).
- Commity: `feat(worker): …` česky + `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`; repo-local noreply e-mail už nastavený.

## Review Focus

- Ručně upravený `voices.json` s osobou s prázdným seznamem vzorků → osoba se přeskočí, nic nespadne (test v Task 1).
- Poznámka s CRLF konci řádků (Drive/Obsidian) → `relabel_note` i `set_voices_frontmatter` správně najdou frontmatter (test v Task 2).
- Poznámka přesunutá/přejmenovaná ve vaultu (cesta ve `state.json` neplatí) → `voices.py` ji najde přes `find_note` (test v Task 5).
- `assign` na rid, které ve stavu není → `VOICES_FAIL unknown-rid` (test v Task 5).
- Návěstí zadané jinak, než je v poznámce (`mluvčí 2`) → `VOICES_FAIL unknown-label` s výpisem dostupných návěstí (test v Task 5).

---

### Task 1: Porovnání otisků (`voice_match.py`)

**Files:**
- Create: `worker/voice_match.py`
- Test: `worker/test_worker.py` (sekce 0, za stávající `0 diar:` kontroly, před `if sys.argv[1:] == ["unit"]`)

**Interfaces:**
- Produces (`import voice_match as vm`):
  - `cosine(a: list[float], b: list[float]) -> float`
  - `valid_emb(e) -> bool` – seznam konečných čísel s nenulovou normou (NaN/None/[] → False)
  - `score_table(cands: dict[str, list[float]], profiles: dict[str, list[dict]]) -> dict[str, dict[str, float]]` – `spk → {jméno: max cosine přes vzorky}`; vzorky neplatné nebo jiné délky než otisk se ignorují, osoby bez použitelného vzorku se vynechají
  - `match_speakers(table, min_score=MATCH_MIN, margin=MATCH_MARGIN) -> dict[str, tuple[str, float]]` – `spk → (jméno, skóre)` jen pro rozpoznané
  - `add_sample(profiles: dict, name: str, sample: dict) -> bool` – sample `{"rid","spk","emb","speech_s","added"}`; False, když `(rid, spk)` už u jména je

- [ ] **Step 1: Testy (sekce 0)** – `A=[1,0,0,0]`, `B=[0,1,0,0]`, `P = {"Osoba A": [{"emb": A}], "Osoba B": [{"emb": B}]}`:
  - `0 hlasy: jasná shoda` – `match_speakers(score_table({"S0": [1,.2,0,0], "S1": [.2,1,0,0]}, P))` → `{"S0": ("Osoba A", ≈0.981), "S1": ("Osoba B", ≈0.981)}` (porovnej jména a `round(score, 2) == 0.98`)
  - `0 hlasy: pod prahem` – `S0=[1,1,1,1]` (0,5) → `{}`
  - `0 hlasy: malý náskok v řádku` – `S0=[1,.9,0,0]` (0,743 vs 0,669) → `{}`
  - `0 hlasy: jediný profil` – profily jen `Osoba A`, `S0=[1,.2,0,0]` → `{"S0": ("Osoba A", …)}`
  - `0 hlasy: sloupcový konflikt` – `S0=[1,0,.6,0]` (0,857), `S1=[1,0,.7,0]` (0,819) → `{}`
  - `0 hlasy: sloupec s jasným vítězem` – `S0=[1,.05,0,0]`, `S1=[1,0,.9,0]` (0,743) → `{"S0": ("Osoba A", …)}`, S1 nic
  - `0 hlasy: max přes vzorky` – `Osoba A` se vzorky `[A, [0,0,1,0]]`, `S0=[0,0,1,0]` → skóre 1,0
  - `0 hlasy: prázdný profil a neplatný otisk` – `{"Osoba A": [], "Osoba B": [{"emb": B}]}` nespadne; `valid_emb([float("nan")]*4) is False`, `valid_emb([0,0,0,0]) is False`
  - `0 hlasy: jiná dimenze` – vzorek `[1,0,0]` proti otisku délky 4 se přeskočí (osoba bez platného vzorku → ve výsledku `score_table` chybí), nic nespadne
  - `0 hlasy: add_sample idempotentní` – druhé přidání stejného `(rid, spk)` vrátí False a délka seznamu je 1

- [ ] **Step 2: `python worker\test_worker.py unit`** → FAIL (`ModuleNotFoundError: voice_match`)

- [ ] **Step 3: Implementace `worker/voice_match.py`** – algoritmus `match_speakers` (pořadí je podstatné):
  ```
  1. pro každé spk: seřaď skóre osob; best, second (0.0 když osoba jen jedna)
     vyřaď spk, když best < min_score nebo best − second < margin
  2. zbylé spk seskup podle jména své nejlepší osoby
  3. ve skupině: jediný → přiřaď; víc → přiřaď nejlepšímu jen když vede o ≥ margin před druhým ve skupině, jinak nikomu
  ```

- [ ] **Step 4: `python worker\test_worker.py unit`** → všechny PASS

- [ ] **Step 5: Commit** `feat(worker): porovnání otisků mluvčích s profily hlasů`

---

### Task 2: Text poznámky – přejmenování, `voices:`, počítání mluvčích

**Files:**
- Modify: `worker/voice_match.py`, `worker/voice_inbox_worker.py` (`count_speakers`, ř. ~305)
- Test: `worker/test_worker.py` (sekce 0)

**Interfaces:**
- Produces:
  - `vm.voices_field(speakers: dict[str, dict]) -> list[str]` – z `embeddings/<rid>.json["speakers"]`; pořadí podle `first_s`; vynechá `label is None`; `manual` → `"<label> (potvrzeno)"`, `score` → `"<label> 0.97"`, jinak `"<label>"`; když je jen jeden mluvčí s návěstím a není rozpoznaný (score None, manual False) → `[]`
  - `vm.relabel_note(text: str, old: str, new: str) -> tuple[str, list[str]]` – vrací nový text a řádky k ruční kontrole
  - `vm.set_voices_frontmatter(text: str, voices: list[str]) -> str` – nahradí řádek `voices:` ve frontmatteru, jinak ho vloží za `speakers:` (nebo za `duration:`); `[]` řádek odstraní; zbytek beze změny
  - `count_speakers(transcript) -> int` – regex `^\*\*(.+?)\*\* \((?:\d+:)?\d+:\d\d\):`

- [ ] **Step 1: Testy (sekce 0)** – vzorová poznámka `N`:
  ```
  ---\ntitle: "Mluvčí 2 a Osoba A"\nvoices: ["Mluvčí 1", "Mluvčí 2"]\n---\n\n## Shrnutí\n\nMluvčí 2 navrhla cenu, s Mluvčím 2 souhlasí Mluvčí 20.\n\n## Úkoly\n\n- [ ] Zavolat Mluvčí 2\n\n## Přepis\n\n**Mluvčí 1** (0:00): Ahoj.\n\n**Mluvčí 2** (0:05): Čau.\n
  ```
  - `0 relabel: Mluvčí N` – `relabel_note(N, "Mluvčí 2", "Osoba B")`: frontmatter beze změny (title pořád `"Mluvčí 2 a Osoba A"`), `"Osoba B navrhla cenu"`, `"Zavolat Osoba B"`, `"Mluvčí 20"` zůstane, `"**Osoba B** (0:05)"`, varování obsahuje řádek se `"s Mluvčím 2"`
  - `0 relabel: oprava jména` – poznámka s `**Osoba A** (0:00): Ahoj.` a shrnutím `Osoba C říkal, že Osoba A pošle fakturu.` → `relabel_note(t, "Osoba A", "Osoba C")` změní jen hlavičku, shrnutí beze změny, varování obsahuje řádek shrnutí
  - `0 relabel: CRLF` – `N.replace("\n", "\r\n")` → stejné výsledky (frontmatter nalezen, title nezměněn)
  - `0 voices: frontmatter` – `set_voices_frontmatter(N, ["Osoba A 0.97", "Mluvčí 2"])` nahradí řádek; na poznámce bez `voices:` s `speakers: 2` ho vloží hned za něj; `[]` ho odstraní
  - `0 voices: field` – pořadí podle `first_s`, `label None` vynechán, `"Osoba A (potvrzeno)"`, `"Osoba B 0.97"`; monolog nerozpoznaný → `[]`, monolog rozpoznaný → `["Osoba A 0.95"]`
  - `0 count_speakers: jména a hodiny` – `"**Osoba A** (0:00): x\n\n**Mluvčí 2** (1:02:05): y"` → 2

- [ ] **Step 2: unit** → FAIL
- [ ] **Step 3: Implementace** – `relabel_note`: rozděl frontmatter (`^---\r?\n … \r?\n---\r?\n`, zachovej původní konce řádků); v těle nahraď `**{old}** (` → `**{new}** (`; když `old` odpovídá `Mluvčí \d+`, nahraď i `(?<![\w*])Mluvčí N(?!\d)`; varování = řádky těla mimo hlavičky replik, kde zbývá `(?i)\bmluvč\w*\s+N(?!\d)` (pro Mluvčí N) nebo `old` jako celé slovo (pro skutečné jméno)
- [ ] **Step 4: unit** → PASS (včetně všech dosavadních `0 diar:`)
- [ ] **Step 5: Commit** `feat(worker): přejmenování mluvčích v poznámce a pole voices`

---

### Task 3: Otisky z diarizace a návěstí replik

**Files:**
- Modify: `worker/diarize.py` (výstup), `worker/voice_inbox_worker.py` (`diarize`, `assign_speakers`, `speaker_text`)
- Test: `worker/test_worker.py` (sekce 0 + stávající sekce 15 musí dál procházet)

**Interfaces:**
- Produces:
  - `diarize.py` stdout: `{"turns": [...], "embeddings": {"SPEAKER_00": [256 floatů zaokrouhlených na 5 míst], …}}` – pořadí podle `out.speaker_diarization.labels()`, neplatné vektory vynechány
  - `diarize(path, duration) -> dict | None` – vždy `{"turns": list[dict], "embeddings": dict[str, list[float]]}`; holý seznam (starý formát / `VOICE_INBOX_FAKE_DIAR` se seznamem) → `embeddings: {}`
  - `speaker_order(segments, turns) -> list[tuple[str, float]]` – mluvčí s textem v pořadí prvního segmentu, `(spk, start prvního segmentu)`
  - `speech_seconds(turns) -> dict[str, float]`
  - `assign_speakers(segments, turns, names: dict[str, str] | None = None) -> str` – `names` = `spk → jméno`; ostatní `Mluvčí N`, kde N = pozice v `speaker_order` (1-based); 1 mluvčí s textem → prostý text (i když má jméno)
  - `speaker_text(rid, segments, turns, names=None) -> str`

- [ ] **Step 1: Testy (sekce 0)**
  - `0 diar: jméno + číslo podle pořadí` – T z existujících testů, `names={"SPEAKER_00": "Osoba B"}` → `"**Mluvčí 1** (0:00): Ahoj. Jak se máš?\n\n**Osoba B** (0:06): Dobře.\n\n**Mluvčí 1** (1:01): Tak čau."`
  - `0 diar: duch bez textu` – úseky s SPEAKER_02 bez segmentu: `speaker_order` ho nevrátí; číslování Mluvčí 1/2 beze změny
  - `0 diar: speech_seconds` – součty délek úseků
- [ ] **Step 2: unit** → FAIL
- [ ] **Step 3: Implementace** worker částí; v `process` zatím jen přizpůsob volání na `diar["turns"]` (rozpoznání přijde v Task 4); `diarize.py` uprav podle Interfaces
- [ ] **Step 4:** `python worker\test_worker.py` → vše PASS (sekce 15 se starým formátem fake diarizace)
- [ ] **Step 5: Ruční ověření diarize.py** – `& "$env:LOCALAPPDATA\voice_inbox\diar-venv\Scripts\python.exe" worker\diarize.py <libovolná vlastní nahrávka ≥ 60 s se 2 hlasy>` → JSON s klíči `turns`, `embeddings`, u každého mluvčího 256 čísel (cestu k nahrávce nezapisovat do repa)
- [ ] **Step 6: Commit** `feat(worker): otisky mluvčích z diarizace a návěstí replik se jmény`

---

### Task 4: Rozpoznání při zpracování nahrávky

**Files:**
- Modify: `worker/voice_inbox_worker.py` (`DEFAULTS` + `--voices`, `SYSTEM_PROMPT`, `process`, `render_note`, `write_note`, `resummarize`)
- Test: `worker/test_worker.py` (nová sekce 16 za sekcí 15)

**Interfaces:**
- Consumes: Task 1–3 (`vm.score_table`, `vm.match_speakers`, `vm.voices_field`, `assign_speakers(..., names)`, `speech_seconds`, `speaker_order`)
- Produces:
  - `DEFAULTS["voices"] = str(LOCAL / "voices.json")` → argument `--voices`
  - `load_profiles(path: Path) -> dict` – chybějící soubor → `{}`; neplatný JSON → výjimka (zachytí ji volající)
  - `recognize(rid, segments, diar, profiles) -> dict` – vrací obsah `embeddings/<rid>.json`: `{"turns": diar["turns"], "speakers": {spk: {"emb", "speech_s", "label", "score", "manual": False, "first_s"}}}`; kandidáti = mluvčí s textem, s platným otiskem a `speech_s ≥ MIN_SPEECH_S`; duch → `label None`; loguje řádek `"%s: hlasy Mluvčí 1→Osoba A 0.98 (Osoba B 0.12); Mluvčí 2→? (…)"`
  - `load_voices(state_dir: Path, rid: str) -> list[str]` – `vm.voices_field` ze souboru, při chybě `[]`
  - `render_note(..., voices: list[str] | None = None)` a `write_note(..., voices=None)` – řádek `voices:` hned za `speakers:` (resp. za `duration:` u monologu)
  - SYSTEM_PROMPT: řádek o replikách nahradit textem „Přepis může být rozdělený na repliky „**Jméno** (čas)“ nebo „**Mluvčí N** (čas)“. Repliky se jménem jsou rozpoznané podle hlasu – ve shrnutí ta jména používej; „Mluvčí N“ jsou nerozpoznaní, ty nepojmenovávej ani nehádej.“

- [ ] **Step 1: Testy (sekce 16)** – `VOICES = ROOT / "voices.json"` s `{"Osoba A": [{"rid": "x", "spk": "S", "emb": [1,0,0,0], "speech_s": 30}], "Osoba B": [{"rid": "y", "spk": "S", "emb": [0,1,0,0], "speech_s": 30}]}`; `segs2 = [[0.5, 3, "Kdy dorazí panely?"], [31, 34, "Ve čtvrtek."]]`; úseky `SPEAKER_00 0–30`, `SPEAKER_01 30–61`; volání `worker(env=…, voices=VOICES)` (helper upravit podle Global Constraints):
  - `16 hlasy: oba rozpoznaní` (rid 20261129-110000, otisky `[1,.2,0,0]`/`[.2,1,0,0]`) → `"**Osoba A** (0:00): Kdy dorazí panely?\n\n**Osoba B** (0:31): Ve čtvrtek."`, `voices: ["Osoba A 0.98", "Osoba B 0.98"]`, existuje `STATE/embeddings/20261129-110000.json` s `label` „Osoba A“
  - `16 hlasy: jeden nerozpoznaný` (110100, druhý otisk `[0,1,0,1.2]` – k Osobě B 0,64: pod prahem, ale nad `UNLIKE_MAX`, takže ho Task 5 smí přiřadit) → `**Osoba A**` + `**Mluvčí 2** (0:31)`, `voices: ["Osoba A 0.98", "Mluvčí 2"]`
  - `16 hlasy: log se skóre` – nový text logu obsahuje `"hlasy Mluvčí 1→Osoba A 0.98"` (použij `worker_log`; skóre se loguje i ve tvaru `0.98`)
  - `16 hlasy: duch` (110200, třetí `SPEAKER_02 50–55` s otiskem `[0,1,0,0]`, bez segmentu) → v `voices:` není, v embeddings `label` null, `Osoba B` není přiřazena nikomu jinému
  - `16 hlasy: monolog` (110300, jeden úsek 0–61 s otiskem `[1,.2,0,0]`, oba segmenty) → prostý text bez `**`, `voices: ["Osoba A 0.98"]`, bez `speakers:`
  - `16 hlasy: voices přežije dosumarizaci` – `make_due(); worker(env={"VOICE_INBOX_FAKE_SUMMARY": fake_sm}, voices=VOICES)` → poznámka 110100 je `summarized` a má stále `voices: ["Osoba A 0.98", "Mluvčí 2"]`
  - `16 hlasy: poškozený voices.json` (110400, `VOICES_BAD` s textem `{nejson`) → poznámka s `**Mluvčí 1**`/`**Mluvčí 2**`, bez `voices:`, log obsahuje `"rozpoznání hlasů selhalo"`
- [ ] **Step 2:** `python worker\test_worker.py` → sekce 16 FAIL
- [ ] **Step 3: Implementace** – v `process` po `diarize`: `try: profiles = load_profiles(Path(a.voices)); rec = recognize(...); atomic_write(state_dir/"embeddings"/f"{rid}.json", json.dumps(rec)); names = {spk: s["label"] for spk, s in rec["speakers"].items() if s["score"] is not None}` / `except Exception: log.warning("%s: rozpoznání hlasů selhalo, bez jmen: …")`; embeddings se zapíše před transkriptem; `write_note` i `resummarize` předají `voices=load_voices(...)`
- [ ] **Step 4:** `python worker\test_worker.py` → vše PASS
- [ ] **Step 5: Commit** `feat(worker): rozpoznání známých hlasů při zpracování nahrávky`

---

### Task 5: `voices.py` – assign, forget, list

**Files:**
- Create: `worker/voices.py`
- Modify: `README.md` (sekce Diarizace: odstavec „Známé hlasy“ – co je `voices.json`, příkazy, že data jsou mimo repo)
- Test: `worker/test_worker.py` (sekce 17)

**Interfaces:**
- Consumes: worker (`DEFAULTS`, `State`, `atomic_write`, `find_note`, `diarize`, `acquire_mutex`, `load_profiles`, `speech_seconds`, `rid_time`), `vm.*`
- Produces (CLI, společné volby `--state-dir --vault --voices` s výchozími hodnotami z `DEFAULTS`):
  - `voices.py assign <rid> <jméno> (--label "<návěstí>" | --at m:ss) [--force]`
  - `voices.py forget <jméno> <rid>`
  - `voices.py list`
  - pomocné: `map_labels_by_times(transcript: str, turns: list[dict]) -> dict[str, str]` (`návěstí → spk`, každé návěstí jen když ≥ 80 % jeho replik začíná v úseku téhož spk); `speaker_at(turns, t: float) -> str | None`; `wait_mutex(timeout_s=600, poll_s=5)`

- [ ] **Step 1: Testy (sekce 17)** – helper `voices(*args, env=None)` = `subprocess.run([sys.executable, VOICES_PY, "--state-dir", STATE, "--vault", VAULT, "--voices", VOICES, *args])`, kontroluje poslední řádek stdout:
  - Příprava: zpracuj 20261129-120000 (`SPEAKER_00 0–30` `[1,.2,0,0]`, `SPEAKER_01 30–61` `[0,0,1,0]`, `segs2`) a 20261129-120100 (`SPEAKER_00 0–51` `[1,.2,0,0]`, `SPEAKER_01 51–61` `[0,0,0,1]`, segmenty `[0.5,3,"Kdy dorazí panely?"]`, `[52,55,"Ve čtvrtek."]`) přes `worker(..., voices=VOICES)`.
  - `17 assign: přejmenuje a přidá vzorek` – `assign 20261129-110100 "Osoba B" --label "Mluvčí 2"` → `VOICES_OK`; poznámka `"**Osoba B** (0:31)"` a `voices: ["Osoba A 0.98", "Osoba B (potvrzeno)"]`; transkript přejmenován; `Osoba B` má ve `voices.json` 2 vzorky
  - `17 assign: idempotentní` – stejné volání podruhé → `VOICES_OK`, poznámka bajtově stejná, pořád 2 vzorky
  - `17 assign: name-taken` – `assign 20261129-110100 "Osoba A" --label "Osoba B"` → `VOICES_FAIL name-taken`
  - `17 assign: unlike-profile / --force` – `assign 20261129-120000 "Osoba B" --label "Mluvčí 2"` (otisk `[0,0,1,0]`, skóre k Osobě B 0) → `VOICES_FAIL unlike-profile`; s `--force` → `VOICES_OK`, Osoba B má 3 vzorky
  - `17 forget` – `forget "Osoba B" 20261129-120000` → `VOICES_OK`, Osoba B má 2 vzorky, `embeddings/20261129-120000.json` má u toho mluvčího `manual: false`, poznámka beze změny
  - `17 assign: krátký vzorek` – `assign 20261129-120100 "Osoba C" --label "Mluvčí 2"` (10 s řeči) → `VOICES_WARN sample-too-short` + `VOICES_OK`, `Osoba C` ve `voices.json` není, poznámka má `**Osoba C** (0:52)`
  - `17 assign: re-diarizace podle časů` – smaž `embeddings/20261129-090000.json` (krok-1 poznámka s `**Mluvčí 2** (0:04)`), env `VOICE_INBOX_FAKE_DIAR` = objekt s úseky ze sekce 15 a otisky → `assign 20261129-090000 "Osoba C" --label "Mluvčí 2"` → `VOICES_OK` (krátký vzorek → i `VOICES_WARN sample-too-short`), poznámka `**Osoba C** (0:04)`, embeddings vznikl
  - `17 assign: prostý přepis chce --at` – rid 20261129-090100 (bez replik), env fake diarizace s jedním úsekem 0–61 `[1,.2,0,0]`: `--label "Mluvčí 1"` → `VOICES_FAIL needs-at`; `assign 20261129-090100 "Osoba A" --at 0:30` → `VOICES_OK`, text poznámky beze změny, jen `voices: ["Osoba A (potvrzeno)"]`
  - `17 assign: přesunutá poznámka` – přesuň poznámku 110000 do jiné složky vaultu, `assign … --label "Osoba A" "Osoba A"` (potvrzení) → `VOICES_OK` a změna v přesunutém souboru
  - `17 assign: unknown-rid` a `unknown-label` – `assign 20991231-000000 …` → `VOICES_FAIL unknown-rid`; `--label "mluvčí 2"` → `VOICES_FAIL unknown-label` a řádek s dostupnými návěstími
  - `17 list` – výstup obsahuje `Osoba A` s počtem vzorků a řádek matice skóre
- [ ] **Step 2:** `python worker\test_worker.py` → sekce 17 FAIL
- [ ] **Step 3: Implementace** – pořadí zápisů v `assign`: `voices.json` → `embeddings/<rid>.json` (`label=jméno, manual=True, score=None`) → transkript (`relabel_note` na text bez frontmatteru) → poznámka (`relabel_note` + `set_voices_frontmatter(load_voices)`); poznámka = `state["note"]`, když neexistuje → `find_note`; chybí → `VOICES_FAIL note: missing` po zápisu profilu a embeddings; varování z `relabel_note` jako `VOICES_WARN check: <řádek>`. Bez embeddings: `diarize(Path(it["archive"]), it["duration"])`, `map_labels_by_times` pro návěstí z transkriptu, `first_s` z prvního úseku.
- [ ] **Step 4:** `python worker\test_worker.py` → vše PASS
- [ ] **Step 5: Commit** `feat(worker): příkaz voices.py pro přiřazení a správu hlasových profilů`

---

### Task 6: `voices.py rescan`

**Files:**
- Modify: `worker/voices.py`, `README.md` (jedna věta k `rescan`)
- Test: `worker/test_worker.py` (sekce 17, na konec)

**Interfaces:**
- Consumes: Task 5 (přejmenovací cesta `assign` bez přidání vzorku), `vm.score_table`, `vm.match_speakers`
- Produces: `voices.py rescan [--dry-run]` → `VOICES_OK rescan <n> renamed` (dry-run: `VOICES_OK rescan <n> planned` + řádky `rid: Mluvčí 2 → jméno 0.93`)

- [ ] **Step 1: Testy**
  - Příprava: zpracuj 20261129-120200 (`SPEAKER_00 0–30` `[1,.2,0,0]`, `SPEAKER_01 30–61` `[0,0,0,1]`, `segs2`) → `Osoba A` + `Mluvčí 2`; pak do `VOICES` přímo dopiš `Osoba D` se vzorkem `[0,0,0,1]`.
  - `17 rescan: dry-run nic nemění` – `rescan --dry-run` → `VOICES_OK rescan 1 planned` a řádek `20261129-120200: Mluvčí 2 → Osoba D 1.00`; poznámka 120200 bajtově beze změny (ostatní nahrávky: potvrzené/pojmenované/duch se nenabízejí)
  - `17 rescan: přejmenuje jen nerozpoznané` – `rescan` → `VOICES_OK rescan 1 renamed`; poznámka 120200 má `**Osoba D** (0:31)` a `"Osoba D 1.00"` ve `voices:`; `Osoba B (potvrzeno)` u 110100 zůstává; `Osoba D` má pořád 1 vzorek
- [ ] **Step 2:** FAIL
- [ ] **Step 3: Implementace** – kandidáti jen `label` ve tvaru `Mluvčí \d+`, `manual false`, platný otisk, `speech_s ≥ MIN_SPEECH_S`; osoby už v nahrávce přiřazené se z profilů pro tuto nahrávku vyřadí (1:1)
- [ ] **Step 4:** `python worker\test_worker.py` → vše PASS
- [ ] **Step 5: Commit** `feat(worker): voices.py rescan pro dodatečné rozpoznání`

---

### Task 7: Nasazení a start profilů (s autorem)

**Files:** žádné nové v repu; data v `%LOCALAPPDATA%\voice_inbox\`

- [ ] **Step 1:** Final review celé větve (`git diff main...feat/voices`) + sken diffu na osobní údaje (jména blízkých, cesty k nahrávkám, IP, e-maily) – nic nesmí projít.
- [ ] **Step 2:** Se souhlasem autora: fast-forward `main`, `git push` (veřejné repo), smazat worktree a větev.
- [ ] **Step 3: Bootstrap** (reálná jména jen v příkazu, ne v repu): `python worker\voices.py assign <rid> <autor> --at 1:00` a `… <osoba B> --at 6:00` → oba `VOICES_OK`; `voices.py list` → 2 osoby, vzájemné skóre < 0,5.
- [ ] **Step 4: Reálné ověření** – autor nahraje dvojhlasou nahrávku ≥ 60 s z jiného prostředí; v `worker.log` řádek `hlasy …` se skóre, v poznámce jména; autor potvrdí správnost. Skóre zapsat do memory `reference_voice_inbox` jako podklad kalibrace prahu.
- [ ] **Step 5:** Memory `reference_voice_inbox`: `voices.json`, příkazy `voices.py`, prahy, bootstrap hotový.
