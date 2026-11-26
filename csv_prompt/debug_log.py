"""[rf-csv] logging for the CSV prompt builder.

Everything (Python + forwarded browser events) prints to stdout, i.e. the
Windows console ComfyUI runs in, with a common [rf-csv] tag so `findstr
rf-csv` / grepping catches the whole trace. Lines are also kept in a ring
buffer, retrievable at GET /api/rapidfire/csv_log.
"""

import time
import traceback
from collections import deque

_RING = deque(maxlen=500)


def rf_log(side, msg, level="INFO"):
    line = f"[rf-csv] {time.strftime('%H:%M:%S')} [{side}] [{level}] {msg}"
    print(line, flush=True)
    _RING.append(line)
    return line


def rf_exc(side, exc, context=""):
    """Log an exception: one-line summary + formatted traceback."""
    rf_log(side, f"{context} raised {type(exc).__name__}: {exc}", "ERR")
    tb = traceback.format_exc()
    for line in tb.rstrip().splitlines()[1:]:
        rf_log(side, "  tb> " + line.rstrip(), "ERR")


def get_log_lines():
    return list(_RING)
