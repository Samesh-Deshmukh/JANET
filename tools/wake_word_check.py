#!/usr/bin/env python3
"""Headless wake/session regressions. Run: venv/bin/python tools/wake_word_check.py."""
import os
import queue
import sys
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import main
from audio import speaker, wake_word
from audio.listen_session import ListenSession
from intent import dispatch
from utils import confirm
from utils.history import ConversationHistory


class Clock:
    now = 100.0

    def __call__(self):
        return self.now


class StubVAD:
    def process(self, frame):
        return {1: "start", 3: "end"}.get(frame[0])

    def reset(self):
        pass


class StubWake:
    def process(self, frame):
        return frame[0] == 2

    def reset(self):
        pass


class WakeChecks(unittest.TestCase):
    def setUp(self):
        self.clock = Clock()
        self.listening = ListenSession(self.clock)
        self.history = ConversationHistory()
        self.addCleanup(confirm.clear)

    def capture(self, events, *, wake=True, speaking=False, barge_in=False):
        def frames():
            for seconds, marker in events:
                self.clock.now = 100 + seconds
                yield np.full(512, marker, dtype=np.float32)

        collected = queue.Queue()
        with (patch.object(main, "frames", frames),
              patch.object(main, "SpeechDetector", StubVAD),
              patch.object(speaker, "is_speaking", return_value=speaking),
              patch.object(main, "BARGE_IN", barge_in)):
            main._capture(collected, threading.Event(), StubWake() if wake else None,
                          self.listening if wake else None)
        return list(collected.queue)

    def handle(self, item, transcript, reply=None):
        audio, admission = item
        with (patch.object(main, "transcribe", return_value=transcript),
              patch.object(main, "respond", return_value=reply) as respond,
              patch.object(speaker, "speak") as speak):
            try:
                main._handle(audio, self.history, admission, self.listening)
            finally:
                self.listening.release(admission)
        return respond, speak

    def test_wake_and_command_in_one_breath(self):
        [item] = self.capture([(0, 1), (0.4, 2), (1, 4), (2, 3)])
        self.assertIn(1, item[0])  # retained the audio before the wake event
        respond, _ = self.handle(item, "Janet! Set a timer for five minutes.")
        self.assertEqual(respond.call_args.args[0], "Set a timer for five minutes.")
        self.assertTrue(respond.call_args.kwargs["wake_addressed"])

    def test_wake_pause_then_command(self):
        wake, command = self.capture([(0, 1), (0.4, 2), (1, 3), (8, 1), (10, 3)])
        respond, speak = self.handle(wake, "Janet, um.")
        respond.assert_not_called()
        speak.assert_not_called()
        respond, _ = self.handle(command, "What's the weather?")
        self.assertTrue(respond.call_args.kwargs["wake_addressed"])

    def test_wake_only_expires(self):
        [wake] = self.capture([(0, 1), (0.4, 2), (1, 3), (16, 1), (17, 3)])
        respond, _ = self.handle(wake, "Janet.")
        respond.assert_not_called()
        self.assertTrue(self.listening.expired(wake[1].session))

    def test_idle_chatter_never_emits_audio(self):
        self.assertEqual(self.capture([(0, 1), (3, 3)]), [])

    def test_long_reply_and_followup_at_the_boundary(self):
        [first] = self.capture([(0, 1), (0.4, 2), (1, 3)])
        reply = SimpleNamespace(text="It's sunny.", facts=None, reasoning=None)
        _, speech = self.handle(first, "Janet, what's the weather?", reply)
        # Queuing does not renew the deadline; even a 40-second playback can
        # open a fresh window as soon as it actually completes and settles.
        self.assertFalse(self.listening.is_open(116))
        speech.call_args.kwargs["on_complete"](140.3)
        self.assertFalse(self.listening.is_open(140.2))
        self.assertIsNone(self.listening.admit(140.2))
        [followup] = self.capture([(55.29, 1), (57, 3), (57.5, 1), (59, 3)])
        respond, speech = self.handle(followup, "What about tomorrow?", reply)
        self.assertFalse(respond.call_args.kwargs["wake_addressed"])
        self.assertAlmostEqual(respond.call_args.kwargs["reply_age"], 14.99)
        speech.call_args.kwargs["on_complete"](164)
        self.assertTrue(self.listening.is_open(178.99))
        self.assertFalse(self.listening.is_open(179))

    def test_ignored_chatter_and_empty_transcript_do_not_renew(self):
        self.listening.wake(100)
        chatter, empty = self.capture([(6, 1), (8, 3), (10, 1), (11, 3)])
        self.handle(chatter, "This is background chatter.")[1].assert_not_called()
        self.handle(empty, "")[0].assert_not_called()
        self.assertFalse(self.listening.is_open(115))

    def test_speaker_only_successful_conversation_notifies_with_settle_time(self):
        self.listening.wake(100)
        admission = self.listening.admit(100)
        session = admission.session
        self.listening.release(admission)
        callbacks = [self.listening.reply_completion(session) for _ in range(2)]
        speech_queue = queue.Queue()

        def play(phrase):
            if phrase == "broken reply":
                raise OSError("test audio failure")
            if phrase == "long reply":
                self.clock.now = 140
            if phrase == "Alarm!":
                self.clock.now = 145

        with (patch.object(speaker, "_queue", speech_queue),
              patch.object(speaker, "_pending", 0),
              patch.object(speaker, "_quiet_until", 0),
              patch.object(speaker, "start"),
              patch.object(speaker, "time", SimpleNamespace(monotonic=self.clock)),
              patch.object(speaker.tts, "say", side_effect=play)):
            speaker.speak("long reply", on_complete=callbacks[0])
            speaker.speak("broken reply", on_complete=callbacks[1])
            speaker.speak("Alarm!")
            speech_queue.put(speaker._STOP)
            speaker._worker()
            self.assertTrue(speaker.is_speaking())
            self.assertAlmostEqual(session.deadline, 155.3)
            self.assertEqual(session.pending_replies, 0)

    def test_dropped_reply_does_not_extend_window(self):
        self.listening.wake(100)
        admission = self.listening.admit(100)
        session = admission.session
        self.listening.release(admission)
        full = queue.Queue(maxsize=1)
        full.put("already full")
        with patch.object(speaker, "_queue", full), patch.object(speaker, "start"):
            speaker.speak("dropped", on_complete=self.listening.reply_completion(session))
        self.clock.now = 115
        self.assertTrue(self.listening.expired(session))

    def test_confirmation_expires_before_a_later_wake(self):
        [first] = self.capture([(0, 1), (0.4, 2), (1, 3)])
        self.clock.now = 101

        def handle(*args):
            confirm.request(lambda: self.fail("expired confirmation ran"))
            self.listening.reply_completion(first[1].session)(105)

        def read(*, timeout):
            self.clock.now = 120.1
            raise queue.Empty

        def check_cleared(*, timeout):
            self.assertFalse(confirm.is_pending())
            raise KeyboardInterrupt

        source = SimpleNamespace(get=lambda **kwargs: next(reads)(**kwargs))
        reads = iter([lambda **kwargs: first, read, check_cleared])
        with patch.object(main, "_handle", side_effect=handle):
            with self.assertRaises(KeyboardInterrupt):
                main._process_utterances(source, self.history, self.listening)

    def test_confirmation_is_eligible_only_after_prompt_playback(self):
        self.listening.wake(100)
        [early] = self.capture([(1, 1), (2, 3)])
        self.listening.reply_completion(early[1].session)(104)
        respond, _ = self.handle(early, "Yes.")
        self.assertFalse(respond.call_args.kwargs["allow_confirmation"])
        [answer] = self.capture([(18.9, 1), (21, 3)])
        respond, _ = self.handle(answer, "Yes.")
        self.assertTrue(respond.call_args.kwargs["allow_confirmation"])

    def test_admitted_confirmation_runs_once_after_speech_deadline(self):
        self.listening.wake(100)
        initial = self.listening.admit(100)
        self.listening.reply_completion(initial.session)(104)
        self.listening.release(initial)
        [(audio, admission)] = self.capture([(18.9, 1), (20, 3)])
        confirmed = []

        def run():
            confirmed.append(True)
            return "Created the event."

        confirm.request(run)
        with (patch.object(main, "transcribe", return_value="Yes."),
              patch.object(dispatch.responder, "compose", return_value=None),
              patch.object(dispatch, "score") as score):
            main._handle(audio, self.history, admission, self.listening)
        score.assert_not_called()
        self.listening.release(admission)
        self.assertEqual(confirmed, [True])
        self.assertFalse(confirm.is_pending())

    def test_default_and_explicit_wake_word_free(self):
        with (patch.dict(os.environ, {}, clear=True),
              patch.object(wake_word, "WakeDetector") as load):
            wake_word.load_wake_detector()
            load.assert_called_once()
            os.environ.update(JANET_LISTEN_MODE="wake_word_free", JANET_KWS_MODEL_DIR="")
            load.reset_mock()
            self.assertIsNone(wake_word.load_wake_detector())
            load.assert_not_called()
            os.environ["JANET_LISTEN_MODE"] = "bad"
            with self.assertRaisesRegex(ValueError, "JANET_LISTEN_MODE"):
                wake_word.load_wake_detector()
        events = [(0, 1), (1, 3)]
        [(_, admission)] = self.capture(events, wake=False, speaking=True, barge_in=True)
        self.assertIsNone(admission)
        self.assertEqual(self.capture(events, speaking=True, barge_in=True), [])

    def test_wake_address_runs_nli_without_a_veto(self):
        ctx = SimpleNamespace(query="set a timer", history=self.history, speak=None)
        with (patch.object(dispatch, "classify", return_value=("TIMER", 0.9, {})),
              patch.object(dispatch, "dispatch", return_value="Timer set") as handler,
              patch.object(dispatch, "score", return_value=(5, [("nli", 5)])) as score,
              patch.object(dispatch.responder, "compose") as compose):
            dispatch.respond(ctx.query, ctx, wake_addressed=True)
        score.assert_called_once_with(ctx.query, self.history)
        handler.assert_called_once_with("TIMER", {}, ctx)
        self.assertEqual(compose.call_args.args[2], "Timer set")
        self.assertEqual(compose.call_args.kwargs["score"], 5)


if __name__ == "__main__":
    unittest.main()
