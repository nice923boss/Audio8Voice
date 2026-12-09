"""Wrapper: redirect stdout/stderr BEFORE any import."""
import os
import sys
import traceback

_LOG_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")  # same as voices.DATA_DIR
os.makedirs(_LOG_DIR, exist_ok=True)
_log = open(os.path.join(_LOG_DIR, "app.log"), "a", buffering=1, encoding="utf-8")
if sys.stdout is None:
    sys.stdout = _log
if sys.stderr is None:
    sys.stderr = _log

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

try:
    import app
    app.main()
except SystemExit as e:
    _log.write(f"[launcher] SystemExit: {e}\n")
except Exception:
    traceback.print_exc(file=_log)
finally:
    _log.flush()
