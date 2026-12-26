#!/usr/bin/env python3
"""Offline unit tests for Stage M2 (Colab Ultra 20x primary backend contract, security, & env pack inventory).

Runs strictly offline on Mac control plane (zero GPU, zero Colab sessions, zero network).
"""

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
COLAB_DIR = ROOT / "colab"
BIN_DIR = ROOT / "bin"
for _p in (str(COLAB_DIR), str(BIN_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import stage_m2_colab_runner as m2r  # noqa: E402
import stage_m2_launch as m2l  # noqa: E402


class TestStageM2Contracts(unittest.TestCase):
    def test_01_cloud_contract_and_agents_colab_primary_dual_tiers(self) -> None:
        cfg_txt = (ROOT / "configs" / "cloud_contract.yaml").read_text(encoding="utf-8")
        agents_txt = (ROOT / "AGENTS.md").read_text(encoding="utf-8")
        for req in (
            'primary_compute_backend: "google_colab_ultra_20x"',
            'ms3_vulkan_colab_status: "PASS_NATIVE_HARDWARE_VULKAN"',
            "L4_22GB:",
            "T4_15GB:",
            "A100_H100_80GB:",
            "db94fd89453ad4cb24ebc8c9fada0b9e3dcc22873f9c3bbe22c75607a57ec72a",
            "046121074b8ecb242668c6e10e3aad3146cad2e8537cac239cdd343b31e2396d",
            "0b5e3c4bf77a473cd8c61d32fbd87b28cdbba043fb3b8267f3b8bcfb1d5b9e6b",
            "ae1e99fcefd534ed978cdeb8326f08030c96e28b7a81ffcbc98a857c84d14be1",
            "ram_only_token_refresh_path:",
            "unconditional_secret_shred_in_finally: true",
        ):
            self.assertIn(req, cfg_txt, f"Missing '{req}' in configs/cloud_contract.yaml")
        for req in ("L4_22GB", "A100_H100_80GB", "emb-ms3-cu124.tar.zst", "nvidia_icd.json", "10_nvidia.json"):
            self.assertIn(req, agents_txt, f"Missing '{req}' in AGENTS.md")

    def test_02_minimal_token_payload_and_unconditional_shred(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            fake_conf = td_p / "rclone.conf"
            fake_conf.write_text(
                "[gdrive]\n"
                "type = drive\n"
                "client_id = cid\n"
                "client_secret = DO_NOT_COPY\n"
                'token = {"access_token":"tok_m2_xyz","refresh_token":"DO_NOT_COPY_RT","expiry":"2099-01-01T00:00:00Z"}\n',
                encoding="utf-8",
            )
            payload = m2l.build_minimal_access_token_payload(fake_conf)
            self.assertIsNotNone(payload)
            self.assertEqual(payload["access_token"], "tok_m2_xyz")
            self.assertNotIn("refresh_token", payload)
            self.assertNotIn("client_secret", payload)

            secret_f = td_p / "secret.json"
            secret_f.write_text(json.dumps(payload), encoding="utf-8")
            self.assertTrue(m2r.shred_secret_file(secret_f))
            self.assertFalse(secret_f.exists())

        self.assertEqual(str(m2r.RCLONE_REFRESH_CONF), "/dev/shm/.rclone_refresh.json")
        self.assertGreaterEqual(sum(m2r.RATE_LIMIT_BACKOFF_SCHEDULE_S), 65.0)
        src = (COLAB_DIR / "stage_m2_colab_runner.py").read_text(encoding="utf-8")
        shred_idx = src.index("for secret_p in (RCLONE_SHM_CONF")
        self.assertNotIn("if auto_unassign:", src[max(0, shred_idx - 200):shred_idx])

    def test_03_m2_gdrive_client_blocks_forbidden_targets(self) -> None:
        fake_requests = mock.MagicMock()
        with mock.patch.dict(sys.modules, {"requests": fake_requests}):
            with tempfile.TemporaryDirectory() as td:
                td_p = Path(td)
                fake_conf = td_p / "rclone.conf"
                fake_conf.write_text(
                    '[gdrive]\ntoken = {"access_token":"tok_123"}\n',
                    encoding="utf-8",
                )
                cli = m2r.StageM2GDriveClient(conf_path=fake_conf)
                dummy = td_p / "a.bin"
                dummy.write_bytes(b"abc")
                for bad in (
                    "Restricted_Tenant/x",
                    "../Restricted_Tenant/y",
                    "Embodied_AI_Cloud_EVIL/z",
                    "Embodied_AI_Cloud/../Private_Cloud/leak",
                    "OtherRoot/z",
                ):
                    with self.assertRaises(ValueError):
                        cli.download_file(bad, td_p / "out.bin", 999999999.0)
                    with self.assertRaises(ValueError):
                        cli.upload_file(dummy, bad, 999999999.0)
                fake_requests.Session.return_value.request.assert_not_called()

    def test_04_core_4task_datasets_and_hc6_notices(self) -> None:
        self.assertEqual(len(m2l.CORE_4TASK_DATASETS), 8)
        for ds in m2l.CORE_4TASK_DATASETS:
            self.assertTrue(ds.endswith(".h5"))
            self.assertNotIn("ycb", ds.lower())
        notices = (ROOT / "THIRD_PARTY_NOTICES.md").read_text(encoding="utf-8")
        self.assertIn("emb-ms3-cu124.tar.zst", notices)
        self.assertIn("db94fd89453ad4cb24ebc8c9fada0b9e3dcc22873f9c3bbe22c75607a57ec72a", notices)
        self.assertIn("emb-mujoco-cu124.tar.zst", notices)


if __name__ == "__main__":
    unittest.main(verbosity=2)
