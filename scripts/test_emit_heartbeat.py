#!/usr/bin/env python3
"""Offline stdlib unit tests for `scripts/emit_heartbeat.py` (`<= 35` lines contract)."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

import emit_heartbeat as hb  # noqa: E402


class TestEmitHeartbeatSnapshot(unittest.TestCase):
    def test_snapshot_respects_35_line_cap_and_alerts_protected_or_suspicious(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            log_p = Path(td) / "runner.log"
            log_p.write_text("\n".join(f"tick {i}: ok" for i in range(30)), encoding="utf-8")
            snap = hb.build_heartbeat_snapshot(
                ROOT,
                log_path=log_p,
                changed_files_override=["stacks/jepa_lewm/phase21_seed_vault.py"],
                diff_override="+    assert close(x, y, atol=0.5)\n",
            )
            self.assertLessEqual(len(snap.splitlines()), 35)
            self.assertIn("ALERT: stacks/jepa_lewm/phase21_seed_vault.py", snap)
            self.assertIn("ALERT: atol=", snap)


if __name__ == "__main__":
    unittest.main(verbosity=2)
