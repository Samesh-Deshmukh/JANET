"""Local sherpa-onnx keyword spotting on the existing microphone frames."""
import os
from pathlib import Path

MODEL = "sherpa-onnx-kws-zipformer-gigaspeech-3.3M-2024-01-01"
KEYWORDS = Path(__file__).resolve().parents[2] / "config" / "hey_janet.keywords.txt"
SETUP = "See instructions.md → Wake-word setup, or explicitly set JANET_LISTEN_MODE=wake_word_free."


def load_wake_detector():
    """Validate the listen mode and load assets only when wake spotting is on."""
    mode = os.getenv("JANET_LISTEN_MODE", "wake_word").strip().lower()
    if mode == "wake_word_free":
        return None
    if mode != "wake_word":
        raise ValueError(
            f"Invalid JANET_LISTEN_MODE={mode!r}; choose wake_word or wake_word_free."
        )
    directory = os.getenv("JANET_KWS_MODEL_DIR", f"~/.local/share/janet/{MODEL}").strip()
    if not directory:
        raise ValueError(f"JANET_KWS_MODEL_DIR is empty. {SETUP}")
    return WakeDetector(Path(directory).expanduser())


class WakeDetector:
    """Streaming CPU inference for the single keyword in KEYWORDS."""

    def __init__(self, directory):
        paths = {
            part: directory / f"{part}-epoch-12-avg-2-chunk-16-left-64.int8.onnx"
            for part in ("encoder", "decoder", "joiner")
        }
        paths.update(tokens=directory / "tokens.txt", keywords_file=KEYWORDS)
        missing = [str(path) for path in paths.values() if not path.is_file()]
        if missing:
            raise RuntimeError(f"Missing wake-word files: {', '.join(missing)}. {SETUP}")
        try:
            from sherpa_onnx import KeywordSpotter

            self._spotter = KeywordSpotter(
                **{name: str(path) for name, path in paths.items()},
                sample_rate=16000, num_threads=1, provider="cpu",
            )
            self.reset()
        except Exception as exc:
            raise RuntimeError(f"Could not load wake-word detector: {exc}. {SETUP}") from exc

    def reset(self):
        # A new stream also discards model context across gaps in mic audio.
        self._stream = self._spotter.create_stream()

    def process(self, frame):
        self._stream.accept_waveform(16000, frame)
        while self._spotter.is_ready(self._stream):
            self._spotter.decode_stream(self._stream)
            if self._spotter.get_result(self._stream):
                self.reset()
                return True
        return False
