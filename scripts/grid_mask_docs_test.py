"""Keep the published grid mask contract synchronized with prepare's schema."""
from pathlib import Path
import subprocess
import sys
import unittest


class GridMaskDocsTest(unittest.TestCase):
    def test_generated_contract_is_current(self):
        script = Path(__file__).with_name("generate_grid_mask_docs.py")
        subprocess.run([sys.executable, str(script), "--check"], check=True)
