"""
Makes the examples importable, so the tests can run the Python tokenizer in ``examples/``.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).parent.parent / "examples"))
