"""The PIN of the tester game, where the AIs' cards are visible (DECISIONS.md 2026-12-23).

The PIN is in TESTER_PIN (.env here, Render's settings online), never in the code: the repository is public.
A short PIN can be guessed by trying, so wrong tries are limited per visitor and for all visitors together.
"""

from __future__ import annotations

import hmac
import os
import time
from collections import deque

WRONG_PER_VISITOR = 5       # in 10 minutes
WRONG_PER_DAY = 50          # all visitors together: a visitor's address can be faked


class PinError(Exception):
    def __init__(self, message: str, status: int):
        super().__init__(message)
        self.status = status


class Pin:
    def __init__(self, pin: str | None, clock=time.time):
        self.pin, self.clock = pin, clock
        self.wrong: deque = deque()                         # (time, visitor) of the wrong tries of the last day

    @classmethod
    def from_environment(cls) -> "Pin":
        return cls(os.environ.get("TESTER_PIN") or None)

    def check(self, given, visitor: str) -> None:
        """Raises PinError unless `given` is the PIN. While somebody has to wait, the right PIN is refused too."""
        if not self.pin:
            raise PinError("The tester game is not switched on.", 403)
        now = self.clock()
        while self.wrong and self.wrong[0][0] <= now - 86400:
            self.wrong.popleft()
        recent = sum(who == visitor and when > now - 600 for when, who in self.wrong)
        if recent >= WRONG_PER_VISITOR:
            raise PinError("Too many wrong PINs. Please wait 10 minutes.", 429)
        if len(self.wrong) >= WRONG_PER_DAY:
            raise PinError("Too many wrong PINs today. Please come back tomorrow.", 429)
        if not isinstance(given, str) or not hmac.compare_digest(given.encode(errors="replace"), self.pin.encode()):
            self.wrong.append((now, visitor))
            raise PinError("Wrong PIN", 403)
