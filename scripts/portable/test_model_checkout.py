"""Check the portable model assets as Git materializes them in a fresh directory.

Run from a Git checkout with python -B scripts/portable/test_model_checkout.py.
Only the locked JSON paths are read from the index. No model download, native
toolchain, global Git configuration change or in-place checkout is required.
"""

import hashlib
import json
from pathlib import Path
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
LOCK = ROOT / "scripts" / "portable" / "inputs.lock.json"


class PortableModelCheckoutTests(unittest.TestCase):
    def test_model_asset_bytes_match_the_portable_lock(self) -> None:
        assets = json.loads(LOCK.read_text(encoding="utf-8"))["model_assets"]
        self.assertTrue(assets)
        for rel in assets:
            self.assertRegex(rel, r"^engine/model_bundle/models/[\w-]+/[\w.-]+\.json$")

        for autocrlf in ("false", "input", "true"):
            with tempfile.TemporaryDirectory() as temp:
                prefix = Path(temp).resolve().as_posix() + "/"
                subprocess.run(
                    ["git", "-c", f"core.autocrlf={autocrlf}", "-c", "core.eol=lf",
                     "checkout-index", f"--prefix={prefix}", "--", *assets],
                    cwd=ROOT, check=True, timeout=30,
                )
                for rel, expected in assets.items():
                    with self.subTest(autocrlf=autocrlf, path=rel):
                        data = (Path(temp) / rel).read_bytes()
                        self.assertEqual(len(data), expected["bytes"])
                        self.assertEqual(hashlib.sha256(data).hexdigest(), expected["sha256"])


if __name__ == "__main__":
    unittest.main()
