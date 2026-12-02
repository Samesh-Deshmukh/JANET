"""Wake session shared by capture, dispatch, and playback completion."""
import threading
import time
from dataclasses import dataclass

WINDOW_S = 15.0


@dataclass
class Session:
    deadline: float
    outstanding: int = 0             # capturing, queued, or being handled
    queued_replies: int = 0
    pending_replies: int = 0
    played_reply: int = 0
    played_at: float | None = None
    first_request: bool = True       # only the main thread reads/writes this

    def is_open(self, now):
        return now < self.deadline and (self.played_at is None or now >= self.played_at)


@dataclass(frozen=True)
class Admission:
    session: Session
    played_reply: int
    reply_age: float | None


class ListenSession:
    def __init__(self, clock=time.monotonic):
        self.clock = clock
        self._lock = threading.Lock()
        self._current = None

    def is_open(self, now):
        with self._lock:
            return self._current is not None and self._current.is_open(now)

    def wake(self, now):
        with self._lock:
            self._current = Session(now + WINDOW_S)

    def admit(self, started_at):
        """Reserve a turn at speech onset, so expiry cannot cut it short."""
        with self._lock:
            session = self._current
            if session is None or not session.is_open(started_at):
                return None
            session.outstanding += 1
            age = None if session.played_at is None else started_at - session.played_at
            return Admission(session, session.played_reply, age)

    def release(self, admission):
        with self._lock:
            admission.session.outstanding -= 1

    def expired(self, session):
        """No admitted answer or pending prompt can still use this session."""
        with self._lock:
            return (not session.outstanding and not session.pending_replies
                    and self.clock() >= session.deadline)

    def reply_completion(self, session):
        """Return a callback for this specific conversational playback."""
        with self._lock:
            session.queued_replies += 1
            session.pending_replies += 1
            reply_number = session.queued_replies

        def completed(quiet_at):
            with self._lock:
                session.pending_replies -= 1
                if quiet_at is not None and session is self._current:
                    session.played_reply = reply_number
                    session.played_at = quiet_at
                    session.deadline = quiet_at + WINDOW_S

        return completed
