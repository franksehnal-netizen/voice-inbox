# Krok 2 – rozpoznání známých hlasů (enrollment) – design

Stav: návrh po review (Gemini, 2026-11-29) · navazuje na krok 1 (`2026-11-27-diarization-step1-design.md`, main `948d261`)

## Záměr a proč

Poznámky z Voice Inboxu jdou přímo do Obsidianu a **dál s nimi pracuje Claude** (přiřazuje postřehy k entitám
ve vaultu, dělá souhrny, úkoly). Krok 1 rozliší mluvčí jen uvnitř jedné nahrávky (`**Mluvčí 1**`, číslováno podle
pořadí) – Claude pak neví, kdo co řekl, a informace se ztrácí nebo se hádá z obsahu.
Cíl: známé hlasy (autor + pár blízkých lidí) se v přepisu objeví jménem, např. `**Osoba A** (0:11): …`.

Hlavní konzument je model, ne člověk → **špatné jméno je horší než žádné**: chybnou atribuci Claude zapíše do vaultu
jako fakt. Proto přísná pravidla a jméno jen při jasné shodě; jinak zůstane `Mluvčí N`.

## Cíle

- Rozpoznat uložené hlasy v nových nahrávkách (≥ 60 s, diarizované – jako krok 1) a podepsat repliky jménem.
- Hlasové profily přibývají **jen na explicitní pokyn** (autor řekne Claudovi „v té nahrávce byla Mluvčí 2 osoba B“
  → Claude spustí příkaz). Žádné samoučení.
- Startovní profily z už potvrzené nahrávky (2 mluvčí, 15:40; autor potvrdil, kdo je kdo).
- Do frontmatteru informace o rozpoznaných hlasech včetně jistoty, ať Claude může atribuci vážit.
- Shrnutí (claude -p) smí používat rozpoznaná jména.

## Ne-cíle

- Samoučení z automatických shod (riziko tichého driftu profilu).
- Pojmenování z obsahu („Osoba C říkala…“) – to je krok 3.
- Repliky u monologu: nahrávka s 1 mluvčím zůstává v textu prostý přepis jako dnes (jen frontmatter, viz § 4).
- Přepis slovenštiny jiným jazykem whisperu (samostatný nápad).
- Automatické přejmenování starých poznámek při změně profilu (jen ručním příkazem `rescan`).

## Anti-cíle (selhání, i kdyby to „fungovalo“)

- Jméno u repliky, kterou řekl někdo jiný (false positive) – tvrdší chyba než nerozpoznání.
- Otrávený profil (do vzorků osoby se dostane cizí hlas) – zhoršuje všechny budoucí nahrávky.
- Hlasové otisky nebo jména blízkých ve veřejném repu nebo v testech (otisk hlasu = biometrický údaj).
- Rozbitá nebo zablokovaná poznámka kvůli chybě rozpoznání – musí vždy spadnout na výstup kroku 1.
- Přepsání ručních úprav nebo oprávněných zmínek o lidech v poznámce při přejmenování mluvčího.

## Omezení

- Vše lokálně (stejně jako krok 1: diar-venv offline, bez telemetrie). Repo je **veřejné** – profily, otisky,
  jména a mapování žijí jen v `%LOCALAPPDATA%\voice_inbox\` (mimo repo), jména se v kódu ani testech neobjeví
  (testy: „Osoba A/B“, dočasný state-dir mimo repo).
- Worker běží v `C:\Python313` bez numpy/torch; diar-venv má numpy/torch/pyannote.
- Úloha Plánovače (pythonw, bez okna), každých 5 min; jedna instance (pojmenovaný mutex, `acquire_mutex` neblokuje).

## Recon (ověřeno 2026-11-29)

- `pyannote/speaker-diarization-community-1` vrací `DiarizeOutput.speaker_embeddings` – centroid otisku na mluvčího
  (256 floatů), pořadí odpovídá `out.speaker_diarization.labels()`. Počítá se tak jako tak → **0 s navíc**.
- Sonda na potvrzené nahrávce (úseky 3–7:50 min diarizované zvlášť vs. celá nahrávka): kosinová podobnost stejné
  osoby **0,95–0,998**, druhé osoby (opačné pohlaví) **0,16–0,24**. Optimistické (stejné prostředí, úseky jsou
  podmnožinou referenční nahrávky, chybí srovnání dvou lidí stejného pohlaví); kalibrace na reálných nahrávkách.
- pyannote čísluje mluvčí v každém běhu nezávisle (SPEAKER_00/01 se mezi úseky prohodily).
- Číslování `Mluvčí N` v kroku 1 vzniká **až po spárování s whisper segmenty** (`assign_speakers`, pořadí prvního
  segmentu s textem), ne z pořadí úseků pyannote; mluvčí pyannote bez textu („duch“) v přepisu vůbec není.

## Zvažované přístupy

| Přístup | Trade-off | Verdikt |
|---|---|---|
| **A) Otisky z diarizační pipeline + porovnání ve workeru** | 0 s navíc, žádná nová závislost; porovnání v čistém Pythonu testovatelné s podvrženými otisky bez GPU | **zvoleno** |
| B) Samostatný embedding model (SpeechBrain/WeSpeaker) nad vystřiženými úseky | duplikuje práci pipeline, nová závislost, čas navíc | ne |
| C) Cloudová identifikace mluvčích | porušuje „vše lokálně“ | ne |
| Porovnání uvnitř diar-venv (numpy) místo workeru | profily by musel číst podproces; testy jen s GPU venv | ne |

Způsob doplňování profilů (rozhodl autor): **učení jen na pokyn**, ne pevný jediný vzorek (slabé mimo původní
prostředí) a ne samoučení (drift).

## Návrh

### 1. `diarize.py` – výstup s otisky

stdout místo seznamu úseků objekt:
```json
{"turns": [{"start": 0.0, "end": 3.5, "speaker": "SPEAKER_00"}, …],
 "embeddings": {"SPEAKER_00": [256 floatů], "SPEAKER_01": […]}}
```
Mluvčí s neplatným otiskem (NaN / nulová norma) se do `embeddings` nedává. Worker zvládne i starý formát (holý
seznam úseků) = chování kroku 1. `VOICE_INBOX_FAKE_DIAR` v testech přijímá oba formáty.

### 2. Uložená data (mimo repo)

- `%LOCALAPPDATA%\voice_inbox\voices.json` – profily:
  `{"<jméno>": [{"rid": "…", "spk": "SPEAKER_01", "emb": [...], "speech_s": 251.5, "added": "2026-11-29"}], …}`.
  Vzorek je jednoznačný podle `(rid, spk)` – opakované přidání téhož je no-op (idempotence).
  Skóre mluvčího proti osobě = **max** kosinové podobnosti přes její vzorky (víc prostředí).
- `<state_dir>\embeddings\<rid>.json` – **zdroj pravdy o mluvčích nahrávky**:
  ```json
  {"speakers": {"SPEAKER_01": {"emb": [...], "speech_s": 184.8, "label": "Osoba A", "score": 0.97, "manual": false,
                               "first_s": 11.0},
                "SPEAKER_00": {"emb": [...], "speech_s": 65.8, "label": "Mluvčí 2", "score": null, "manual": false,
                               "first_s": 250.0},
                "SPEAKER_02": {"emb": [...], "speech_s": 5.0, "label": null, "score": null, "manual": false}}}
  ```
  `label: null` = mluvčí bez textu v přepisu (duch) – v poznámce ani ve `voices:` není. `first_s` = začátek první
  repliky (k ověření mapování). `voices.py` po každé změně aktualizuje `label`/`score`/`manual`.

### 3. Rozpoznání při zpracování nahrávky (worker)

1. Spárování whisper segmentů s úseky (jako krok 1) → množina **mluvčích s textem**; jen ti se číslují, rozpoznávají
   a dostanou návěstí. Duchové dostanou `label: null`.
2. Kandidáti: mluvčí s textem, s platným otiskem a `speech_s ≥ VOICE_MIN_SPEECH_S` (**8 s**).
3. Pravidla (všechna musí platit, jinak `Mluvčí N`):
   - **práh:** skóre ≥ `VOICE_MATCH_MIN` (start **0,70**);
   - **náskok v řádku:** skóre nejlepší osoby − skóre druhé nejlepší osoby (přes **všechny** profily) ≥
     `VOICE_MATCH_MARGIN` (**0,10**); při jediném profilu se za druhou bere 0;
   - **náskok ve sloupci:** pokud se nad prahem k téže osobě hlásí víc mluvčích, nejlepší musí vést o ≥ margin,
     jinak tu osobu **nedostane nikdo** (nejasné – dva podobné hlasy, např. cizí člověk stejného pohlaví);
   - **1:1:** osoba max. jednou na nahrávku. Pořadí: nejdřív se vyřadí mluvčí neplnící práh/řádkový náskok (nikoho
     neblokují), pak sloupcová kontrola, pak přiřazení od nejvyššího skóre.
4. `Mluvčí N` si drží číslo podle pořadí prvního výskytu mezi mluvčími s textem (jako krok 1), i když ostatní mají
   jména – např. `**Osoba A**` a `**Mluvčí 2**`.
5. Log vždy se skóre pro kalibraci: `rid: hlasy Mluvčí 1→Osoba A 0.97 (B 0.21); Mluvčí 2→? (Osoba A 0.31, B 0.55)`.
6. Uloží `embeddings/<rid>.json` (atomicky) **před** zápisem transkriptu; chyba kdekoli v rozpoznání = warning
   + výstup kroku 1 (nikdy neblokuje poznámku).

`assign_speakers` dostane mapování `SPEAKER_xx → návěstí`; repliky `**<návěstí>** (m:ss): …`.

### 4. Poznámka

- Přepis: `**Osoba A** (0:11): …` / `**Mluvčí 2** (4:10): …`.
- Frontmatter: `speakers: 2` (beze změny) + `voices: ["Osoba A 0.97", "Mluvčí 2"]`; ručně potvrzený mluvčí
  `"Osoba A (potvrzeno)"`. Pořadí podle prvního výskytu.
- **Monolog ≥ 60 s:** text beze změny (prostý přepis), ale rozpoznaná osoba jde do `voices: ["Osoba A 0.95"]` (Claude
  ví, kdo mluvil); nerozpoznaný monolog `voices:` nemá. `speakers:` u monologu dál chybí.
- `render_note` bere `voices:` z `embeddings/<rid>.json` (když existuje) – platí pro první zápis, stav `transcribed`
  po pádu i `resummarize`, takže se nikdy neztratí ani nevrátí na starý stav.
- `count_speakers` počítá repliky s libovolným návěstím včetně času ≥ 1 h:
  `^\*\*(.+?)\*\* \((?:\d+:)?\d+:\d\d\):`.
- SYSTEM_PROMPT: „Repliky se jménem jsou rozpoznané podle hlasu – ve shrnutí ta jména používej; `Mluvčí N` jsou
  nerozpoznaní, ty nepojmenovávej ani nehádej.“

### 5. Příkaz `worker/voices.py` (spouští Claude na pokyn autora)

Běží v `C:\Python313`, sdílí funkce s workerem, stejné výchozí cesty/argumenty jako worker. Před zápisem čeká na
mutex workeru (polling po 5 s, max. 10 min, pak `VOICES_FAIL busy`). Deterministický výstupní řádek
`VOICES_OK …` / `VOICES_FAIL <důvod>` + případná varování `VOICES_WARN …`.

**`voices.py assign <rid> (<návěstí> | --at m:ss) <jméno> [--force]`** – tento mluvčí v nahrávce `rid` je `<jméno>`.

1. **Určení mluvčího:**
   - `embeddings/<rid>.json` existuje → podle `label` (nebo `--at`: mluvčí, jehož úsek pokrývá daný čas).
   - neexistuje (nahrávka před krokem 2) → re-diarizace archivovaného audia (`archive` ze `state.json`, ~20 s
     na 15 min), pak mapování **podle času, ne podle pořadí**: má-li transkript repliky (krok 1), vezmou se časy
     replik daného návěstí a mluvčí = ten pyannote mluvčí, jehož úseky je pokrývají většinově (≥ 80 % replik,
     jinak `VOICES_FAIL ambiguous`). Transkript bez replik (před krokem 1) → návěstí nejde použít, **povinné
     `--at m:ss`**. Výsledek se uloží jako `embeddings/<rid>.json`.
2. **Kontrola vzorku** (proti otrávení profilu):
   - `speech_s < VOICE_MIN_SAMPLE_S` (**20 s**) nebo neplatný otisk → přejmenuje se jen poznámka, vzorek se
     nepřidá (`VOICES_WARN sample-too-short`).
   - má-li osoba už vzorky a nový je jim nepodobný (max skóre < 0,50) → `VOICES_FAIL unlike-profile` (možná
     záměna); `--force` ho přidá.
   - `<jméno>` už v téže nahrávce nosí jiný mluvčí → `VOICES_FAIL name-taken`.
3. **Zápis v tomto pořadí, každý krok idempotentní** (opakované spuštění po pádu dokončí zbytek, nic nezdvojí):
   `voices.json` (vzorek podle `(rid, spk)`) → `embeddings/<rid>.json` (`label`, `manual: true`, `score: null`)
   → transkript → poznámka.
4. **Přejmenování v transkriptu a poznámce** – jen tělo poznámky za frontmatterem, frontmatter mění jen `voices:`:
   - v `## Přepis` hlavičky replik `**<staré návěstí>** (` → `**<jméno>** (`;
   - mimo hlavičky replik se nahrazuje **jen `Mluvčí N`** jako celý výraz (`Mluvčí 2` ≠ `Mluvčí 20`), nikdy skutečné
     jméno (oprava „Osoba A“ → „Osoba C“ mimo hlavičky nic nepřepíše – zmínky o Osobě A jako třetí osobě zůstanou);
   - zbylé výskyty, které nešlo bezpečně nahradit (skloňované `Mluvčím 2`, u opravy jména zmínky starého jména ve
     shrnutí/úkolech), vypíše jako `VOICES_WARN check: <řádky>` → Claude je opraví ručně po přečtení poznámky.
   - poznámka chybí / Drive nedostupný → `VOICES_FAIL note: …` po zápisu profilu a embeddings; opakované spuštění
     dokončí jen poznámku.
   - poznámka bez replik (před krokem 1): jen `voices:` ve frontmatteru, text se nemění.

**`voices.py list`** – osoby, počet vzorků (rid, speech_s), matice vzájemných skóre profilů (varování, když dvě
osoby mají max skóre > 0,5 – profily se přibližují).

**`voices.py forget <jméno> <rid>`** – odebere vzorek; v `embeddings/<rid>.json` nastaví `manual: false`
(poznámku nemění).

**`voices.py rescan [--dry-run]`** – pro všechny `embeddings/*.json` znovu provede rozpoznání (§ 3) jen pro mluvčí
s návěstím `Mluvčí N` a `manual: false`; nově rozpoznané přejmenuje stejnou funkcí jako `assign` (bez přidání
vzorku). Jména už přidělená a ruční potvrzení nemění. Nespouští se automaticky.

### 6. Start (bootstrap)

Potvrzená nahrávka `<rid>` vznikla před krokem 1 (poznámka bez replik) → po nasazení Claude spustí
`voices.py assign <rid> --at 1:00 <autor>` a `… --at 6:00 <osoba B>` (časy uprostřed dlouhých souvislých
replik každého z nich, ověřené z přepisu s mluvčími). Ověří `voices.py list` (2 osoby, vzájemné skóre ≪ 0,5).

## Testy

- Jednotkové (bez GPU, podvržené 4rozměrné otisky): práh, řádkový náskok, jediný profil, sloupcový konflikt (dva
  mluvčí nad prahem pro tutéž osobu s malým rozdílem → nikdo), 1:1, mluvčí < 8 s, neplatný otisk, duch bez textu
  (nedostane návěstí ani jméno, neukradne shodu); přejmenování (`Mluvčí 2` vs `Mluvčí 20`, oprava jména nemění
  zmínky mimo hlavičky, frontmatter kromě `voices:` beze změny); `count_speakers` se jmény a s časem `1:02:05`;
  mapování návěstí → pyannote mluvčí podle časů replik; starý formát výstupu diarize.
- Integrační v `test_worker.py` s fake diarizací a dočasným `voices.json` v testovacím state-dir (jména „Osoba A/B“):
  poznámka s návěstím jména + `voices:`; `voices:` přežije `resummarize`; monolog s rozpoznanou osobou; `assign`
  přejmenuje poznámku i transkript a přidá vzorek, druhé spuštění nic nezdvojí; `assign` bez embeddings s `--at`;
  `unlike-profile` / `--force`; `rescan` přejmenuje jen nerozpoznané; poškozený `voices.json` → výstup kroku 1
  + warning. Nová rid volit až po výpisu všech rid v testu (kolize v kroku 1).
- Reálně (ručně): bootstrap výše + první nová dvojhlasá nahrávka z jiného prostředí → log se skóre; kalibrace prahu
  podle skutečných čísel.

## Rozhodnutí builderova návrhu (k připomínkám autora)

Sloupcový náskok; `voices:` i u rozpoznaného monologu; `--at m:ss` pro nahrávky bez replik; min. 20 s řeči pro
vzorek profilu a kontrola nepodobnosti 0,50; mimo hlavičky replik se nahrazuje jen `Mluvčí N`; `voices.py` čeká na
mutex max. 10 min; „(potvrzeno)“ u ručně přiřazených.

## Co je na builderovi

Přesné umístění funkcí (worker vs. `voices.py`), formát logu, atomické zápisy (`atomic_write`), parsování
frontmatteru a hranic sekcí poznámky, migrace starého formátu výstupu diarize.
