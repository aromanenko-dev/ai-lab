#!/usr/bin/env python3
"""
Russian text-to-speech on CPU with Piper (works on Intel and Apple Silicon Macs).

Setup (once):
    python3.13 -m venv tts-env
    source tts-env/bin/activate
    pip install piper-tts

Run:
    python ru_tts.py "Привет! Это проверка синтеза речи."
    python ru_tts.py --voice ru_RU-dmitri-medium "Другой голос."
    python ru_tts.py --speed 1.2 --out slow.wav "Помедленнее, пожалуйста."
    python ru_tts.py --file text.txt --out book.wav --no-play

Russian voices you can pass with --voice:
    ru_RU-irina-medium, ru_RU-dmitri-medium, ru_RU-denis-medium, ru_RU-ruslan-medium
"""
import argparse
import subprocess
import sys
import time
import wave
from pathlib import Path

from piper_tts import PiperVoice, SynthesisConfig

VOICES_DIR = Path(__file__).resolve().parent / "voices"


def ensure_voice(name: str) -> Path:
    """Download the voice (.onnx + .onnx.json) from Hugging Face the first time."""
    VOICES_DIR.mkdir(exist_ok=True)
    model = VOICES_DIR / f"{name}.onnx"
    if not model.exists():
        print(f"Downloading voice {name} (~60 MB, once)...")
        subprocess.run(
            [sys.executable, "-m", "piper_tts.download_voices",
             "--download-dir", str(VOICES_DIR), name],
            check=True,
        )
    return model


def main() -> None:
    p = argparse.ArgumentParser(description="Russian TTS with Piper")
    source = p.add_mutually_exclusive_group()
    source.add_argument("text", nargs="?", default="Привет! Это проверка синтеза речи на моём компьютере.")
    source.add_argument("--file", type=Path, help="read the text from a UTF-8 file")
    p.add_argument("--voice", default="ru_RU-irina-medium")
    p.add_argument("--out", default="output.wav")
    p.add_argument("--speed", type=float, default=1.0,
                   help="length scale: >1 slower, <1 faster")
    p.add_argument("--no-play", action="store_true", help="don't play the result")
    args = p.parse_args()

    text = args.text
    if args.file:
        try:
            text = args.file.read_text(encoding="utf-8-sig")  # -sig drops a BOM
        except (OSError, UnicodeDecodeError) as e:
            p.error(f"cannot read {args.file}: {e}")
        if not text.strip():
            p.error(f"{args.file} is empty")

    model_path = ensure_voice(args.voice)
    voice = PiperVoice.load(model_path)  # CPU by default, no GPU needed

    config = SynthesisConfig(length_scale=args.speed, sentence_silence=0.2)

    start = time.perf_counter()
    with wave.open(args.out, "wb") as wav_file:
        voice.synthesize_wav(text, wav_file, syn_config=config)
    took = time.perf_counter() - start

    with wave.open(args.out, "rb") as w:
        audio_sec = w.getnframes() / w.getframerate()
    print(f"Saved {args.out}: {audio_sec:.1f}s of audio in {took:.2f}s "
          f"({audio_sec / took:.1f}x real time)")

    if not args.no_play and sys.platform == "darwin":
        subprocess.run(["afplay", args.out])  # macOS built-in player


if __name__ == "__main__":
    main()
