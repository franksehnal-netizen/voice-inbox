"""Diarizace mluvčích (pyannote) – běží v samostatném venv diar-venv, worker ho volá jako podproces.

Použití: diarize.py <audio>
stdout: JSON {"turns": [{"start": s, "end": s, "speaker": "SPEAKER_00"}, …] (exclusive – bez překryvů),
        "embeddings": {"SPEAKER_00": [256 čísel], …}} (neplatné vektory vynechány), exit 0.
Chyba: exit ≠ 0, popis na stderr. Potřebuje HF_TOKEN (gated model pyannote/speaker-diarization-community-1).
Instalace venv: viz diar_requirements.txt.
"""
import json
import os
import subprocess
import sys
import warnings

# vše lokálně: pyannote jinak posílá telemetrii na otel.pyannote.ai (čte se při importu → nastavit před ním);
# HF offline = model jen z cache – první stažení: HF_HUB_OFFLINE=0 (viz README)
os.environ["PYANNOTE_METRICS_ENABLED"] = "false"
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

MODEL = "pyannote/speaker-diarization-community-1"
SR = 16000


def main() -> int:
    if len(sys.argv) != 2:
        print("usage: diarize.py <audio>", file=sys.stderr)
        return 2
    warnings.filterwarnings("ignore")
    import numpy as np
    import torch
    if not torch.cuda.is_available():  # na CPU by to trvalo minuty → raději hned bez mluvčích
        print("CUDA není k dispozici (ovladač/GPU?) – diarizace přeskočena", file=sys.stderr)
        return 3
    from pyannote.audio import Pipeline

    # dekód přes ffmpeg do paměti – obchází torchcodec (na Windows bez FFmpeg DLL)
    r = subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-i", sys.argv[1], "-f", "s16le", "-ac", "1",
                        "-ar", str(SR), "-"], capture_output=True, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    if r.returncode != 0:
        print("ffmpeg: " + r.stderr.decode("utf-8", "replace")[:300], file=sys.stderr)
        return 1
    wav = torch.from_numpy(np.frombuffer(r.stdout, np.int16).astype(np.float32) / 32768.0)[None]
    pipe = Pipeline.from_pretrained(MODEL, token=os.environ.get("HF_TOKEN"))
    if pipe is None:
        print("model se nenačetl (HF_TOKEN / přijatá licence?)", file=sys.stderr)
        return 1
    pipe.to(torch.device("cuda"))
    out = pipe({"waveform": wav, "sample_rate": SR})
    turns = [{"start": round(s.start, 2), "end": round(s.end, 2), "speaker": spk}
             for s, _, spk in out.exclusive_speaker_diarization.itertracks(yield_label=True)]
    embs = {}
    emb = getattr(out, "speaker_embeddings", None)
    labels = out.speaker_diarization.labels() if emb is not None else []
    if emb is not None and len(labels) == len(emb):  # nesouhlasí-li počty, žádné otisky (zip by je přiřadil špatně)
        for spk, vec in zip(labels, np.asarray(emb, dtype=np.float64)):
            if np.all(np.isfinite(vec)) and np.linalg.norm(vec) > 0:
                embs[spk] = [round(float(x), 5) for x in vec]
    print(json.dumps({"turns": turns, "embeddings": embs}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
