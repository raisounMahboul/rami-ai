import os
import sys

# PyTorch 2.14 on Python 3.15 (Windows) crashes with an access violation during interpreter
# shutdown after any backward pass (see LOG.md, 2026-12-10). Without this, a fully passing test
# run would end with a crash exit code. Exit with pytest's real status once it is known.
_status = {}


def pytest_sessionfinish(session, exitstatus):
    _status["code"] = int(exitstatus)


def pytest_unconfigure(config):
    if "code" in _status:
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(_status["code"])
