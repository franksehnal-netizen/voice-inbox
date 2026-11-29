# Voice Inbox

Hlasová poznámka z mobilu → přepis na PC (lokálně, Whisper) → shrnutí a zařazení (Claude) → poznámka v Obsidianu.
Plán, rozhodnutí a historie: `voice_inbox_plan.md`.

```
iPhone PWA (app/, https://voice-inbox-5l6.pages.dev)
  → Apps Script endpoint (apps_script/) → My Drive/voice_inbox/incoming/<yyyyMMdd-HHmmss>.<ext>
  → PC: naplánovaná úloha „Voice Inbox Worker“ (každých 5 min + při přihlášení, pythonw, bez okna)
      worker/voice_inbox_worker.py: whisper large-v3 (GPU) → diarizace pyannote (≥ 60 s) → claude -p (sonnet, bez nástrojů)
  → Obsidian wiki/sources/voice/{ae,zlin-city,osobni,nezarazeno}/YYYY-MM-DD-HHMM-<slug>.md
  → audio do My Drive/voice_inbox/processed/YYYY-MM/ (nikdy se nemaže)
```

## Provoz

| Co | Kde |
|---|---|
| Log | `%LOCALAPPDATA%\voice_inbox\worker.log` (bez práce se nic nezapisuje) |
| Stav nahrávek | `%LOCALAPPDATA%\voice_inbox\state.json` – `new → transcribed → noted → archived`, chyba `failed` |
| Přepisy | `%LOCALAPPDATA%\voice_inbox\transcripts\<id>.txt` |
| Úloha | Plánovač úloh → „Voice Inbox Worker“; instalace/změna `worker/install_task.ps1` |
| Jméno autora pro shrnutí | `%LOCALAPPDATA%\voice_inbox\config.json` – `{"owner": "<jméno ve 2. pádě>"}` (mimo repo; bez něj „autora“) |

- Poznámka `status: needs-summary` (v `nezarazeno`) = shrnutí selhalo; worker to zkouší znovu (6× s odstupem 10 min → 24 h),
  pak ji přesune do domény. Ručně upravenou poznámku (bez textu „Čeká na shrnutí“) už nemění.
- `status: no-speech` = v nahrávce nebyla řeč.
- Rozlišení mluvčích: nahrávka ≥ 60 s se 2+ hlasy → přepis po replikách `**Mluvčí N** (m:ss): …` a `speakers: N`
  ve frontmatteru. Když diarizace selže (chybí venv/token, chyba), přepis je bez mluvčích a v logu je varování.
- Nahrávka `failed` (3× nečitelné audio) zůstává v `incoming`. Znovu zkusit: `python worker/voice_inbox_worker.py --retry-failed`.
- Index, `_hot` a log vaultu worker nemění; zapracování do wiki vault skillem `voice-notes-ingest` („projdi hlasovky“).

- Známé hlasy: `%LOCALAPPDATA%\voice_inbox\voices.json` (mimo repo) drží profily `{jméno: [vzorky s otiskem hlasu]}`.
  Profil přibývá jen ručním příkazem (žádné samoučení); data, jména a otisky se do repa nikdy nedávají.
  `python worker\voices.py assign <rid> <jméno> --label "Mluvčí 2"` (nebo `--at m:ss`, `--force`) přiřadí mluvčího,
  přejmenuje ho v transkriptu a poznámce a přidá vzorek; `forget <jméno> <rid>` vzorek odebere; `list` vypíše
  osoby, počty vzorků a matici podobnosti; `rescan [--dry-run]` dodatečně rozpozná dosud nerozpoznané mluvčí
  podle aktuálních profilů (bez přidání vzorku). Výstup: poslední řádek `VOICES_OK …` / `VOICES_FAIL <důvod>`.

## Příkazy

```powershell
python worker\voice_inbox_worker.py                 # jeden běh ručně
python worker\test_worker.py                        # testy (~1 min, GPU + 3 krátká volání Clauda)
python worker\test_worker.py unit                   # jen jednotkové testy (vteřiny, bez GPU)
powershell -File worker\install_task.ps1            # (pře)registrace úlohy
Unregister-ScheduledTask -TaskName 'Voice Inbox Worker' -Confirm:$false   # vypnout
python app\deploy.py                                # nasadit PWA (ověří sha256)
```

Závislosti: Python 3.13 + faster-whisper + nvidia-cublas/cudnn (viz memory `reference_local_transcription_whisper`),
ffmpeg/ffprobe v PATH, přihlášený `claude` CLI (npm). Token appky: memory `reference_voice_inbox`.

Diarizace (volitelná): samostatný venv `%LOCALAPPDATA%\voice_inbox\diar-venv` s pyannote + torch CUDA – instalace
v hlavičce `worker/diar_requirements.txt`. Model `pyannote/speaker-diarization-community-1` je gated: účet na
huggingface.co, na stránce modelu přijmout podmínky, read token jako user proměnná prostředí `HF_TOKEN`
(worker ji dočte z registru, restart úlohy netřeba). Ruční test: `diar-venv\Scripts\python.exe worker\diarize.py <audio>`.
`diarize.py` běží offline (model jen z HF cache, telemetrie pyannote vypnutá) – první stažení modelu
s `HF_HUB_OFFLINE=0` v prostředí ručního testu.
