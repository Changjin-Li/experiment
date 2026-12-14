"""Test-session bootstrap: put the repository root on ``sys.path``.

The package is installed with ``pip install -e .`` in the documented workflow;
this keeps ``pytest`` working from a plain checkout as well, and it is the only
place that adjusts ``sys.path`` for the project root.
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
