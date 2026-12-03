# src/audio/stt.py
"""Speech to text, via Whisper.

Three settings do the work here, and the two cheap ones matter most.

Measured on this machine (espeak-synthesised clips, so treat the absolute
numbers as a proxy — but it is a fair A/B between configurations):

    tiny, as it was          41% of words,  heard "Janet" 0/5 times
    tiny + language + prompt 82% of words,  heard "Janet" 5/5
    base + language + prompt 78% of words,  5/5
    small + language + prompt 83% of words, 5/5

The flags beat the model size, and they cost nothing. `tiny` alone was turning
"Janet set a timer for five minutes" into "Don't accept timer for 5 minutes."
and "Janet say that again" into "Don't say much again."
"""
import os

import torch
import whisper

MODEL_NAME = os.environ.get("JANET_WHISPER_MODEL", "turbo")
TURBO_VRAM_BYTES = 6 * 1024**3

# JANET is spoken to in English. Without this Whisper guesses the language per
# utterance and sometimes guesses wrong — a real transcript from testing was
# "Jangan spongkan udangan buat apa-apa", which is not English and not what was
# said. One flag removes that whole class of failure.
LANGUAGE = "en"

# Whisper conditions its decoder on this text, which makes these words far more
# likely to be produced. That is the direct fix for the most common failure in
# this project: JANET's own name coming back as "In January", "Jan at",
# "Janette", "Janet Woods" or "planet" — and with the name goes the +50 the
# addressing scorer needs.
INITIAL_PROMPT = (
    "Janet. Hey Janet, what time is it? Janet, set a timer for five minutes. "
    "Janet, set an alarm for 7 AM. Janet, what's the weather? Janet, what's on "
    "my calendar? Janet, remind me to call mom. Janet, turn on the lights. "
    # JANET does calculus now, and the decoder was still primed only for timers
    # and weather. "What is sine 34" came back as "What is SIGN 34", which the
    # addressing check then reasonably read as a question about signage and
    # ignored -- the same failure as "Janet" -> "In January", same cheap fix.
    "Janet, what is sine x over cosine x? What is the derivative of x squared "
    "plus four x? What is the integral of 2x? Solve x squared equals four. "
    "What is the square root of 144? What is 25 percent of 52?"
)

_model = None


def _get_model():
    """Load the model once and reuse it — reloading per call was the real slow path."""
    global _model
    if _model is None:
        print(f"⏳ Loading Whisper '{MODEL_NAME}' model (first time only)...")
        # The local LLM can already be occupying most of the GPU. Leave room
        # for both the Turbo checkpoint and its transcription buffers.
        if (
            MODEL_NAME in {"turbo", "large-v3-turbo"}
            and torch.cuda.is_available()
            and torch.cuda.mem_get_info()[0] < TURBO_VRAM_BYTES
        ):
            print("⚠  Not enough free VRAM for Whisper Turbo; using CPU.")
            _model = whisper.load_model(MODEL_NAME, device="cpu")
        else:
            _model = whisper.load_model(MODEL_NAME)
        print("✅ Whisper model ready.")
    return _model


def transcribe(audio):
    """`audio` is a float32 numpy array at 16 kHz; a file path also works."""
    print("📝 Transcribing...")
    result = _get_model().transcribe(
        audio, language=LANGUAGE, initial_prompt=INITIAL_PROMPT
    )
    return result["text"]


if __name__ == "__main__":
    print(transcribe("output.wav"))
