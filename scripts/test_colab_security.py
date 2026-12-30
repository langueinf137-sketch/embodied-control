#!/usr/bin/env python3
"""Adversarial security & isolation tests for Colab control plane (REM-1, REM-2, REM-3).

Runs strictly offline (zero GPU, zero Colab sessions, zero network). Compatible with
Python 3.8+ (Linux) and Python 3.11+ (macOS/CI).
"""

import ast
import inspect
import os
import shlex
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BIN_DIR = ROOT / "bin"
SCRIPTS_DIR = ROOT / "scripts"
for _d in (BIN_DIR, SCRIPTS_DIR):
    if str(_d) not in sys.path:
        sys.path.insert(0, str(_d))

import audit_redline_ratchets as ratchets  # noqa: E402
import colab_embodied_runner as runner  # noqa: E402
import embodied_colab_ctl as ctl  # noqa: E402


ADVERSARIAL_DRIVE_TARGETS = [
    # Prefix collision (missing directory boundary '/')
    "gdrive:Embodied_AI_Cloud_EVIL/x",
    "gdrive:Embodied_AI_Cloud_EVIL",
    "gdrive:Embodied_AI_Cloud2/g05_verify/a.bin",
    # Traversal bypass via '..'
    "gdrive:Embodied_AI_Cloud/../Restricted_Tenant/secret",
    "gdrive:Embodied_AI_Cloud/../Private_Cloud/secret",
    "gdrive:Embodied_AI_Cloud/foo/../../other",
    "gdrive:Embodied_AI_Cloud/foo/../bar",
    "gdrive:Embodied_AI_Cloud/..",
    "gdrive:../Embodied_AI_Cloud/x",
    # Case-mixed forbidden tenant names
    "gdrive:Restricted_Tenant/runs/a.bin",
    "gdrive:Private_Cloud/runs/a.bin",
    "gdrive:restricted_tenant/runs/a.bin",
    "gdrive:Embodied_AI_Cloud/sub/ReStRiCtEd_TeNaNt/leak.bin",
    # Wrong remote / scheme / case
    "GDRIVE:Embodied_AI_Cloud/x",
    "s3:Embodied_AI_Cloud/x",
    "gdrive2:Embodied_AI_Cloud/x",
    "other_remote:Embodied_AI_Cloud/x",
    "Embodied_AI_Cloud/x",
    "gdrive:",
    "gdrive:/",
    "gdrive:.",
    "",
    "   ",
    # Wrong directory case
    "gdrive:embodied_ai_cloud/g05_verify/a.bin",
    # Backslashes and control characters
    "gdrive:Embodied_AI_Cloud\\..\\Restricted_Tenant\\x",
    "gdrive:Embodied_AI_Cloud/foo\\bar",
    "gdrive:Embodied_AI_Cloud/foo\nbar",
    "gdrive:Embodied_AI_Cloud/foo\rbar",
    "gdrive:Embodied_AI_Cloud/foo\x00bar",
    "gdrive:Embodied_AI_Cloud/foo\tbar",
]

VALID_DRIVE_TARGETS = [
    ("gdrive:Embodied_AI_Cloud", "gdrive:Embodied_AI_Cloud"),
    ("gdrive:Embodied_AI_Cloud/", "gdrive:Embodied_AI_Cloud"),
    ("gdrive:/Embodied_AI_Cloud/g05_verify/a.bin", "gdrive:Embodied_AI_Cloud/g05_verify/a.bin"),
    ("gdrive:Embodied_AI_Cloud/g05_verify/a.bin", "gdrive:Embodied_AI_Cloud/g05_verify/a.bin"),
    ("gdrive:Embodied_AI_Cloud/g05_resume/final/model.safetensors", "gdrive:Embodied_AI_Cloud/g05_resume/final/model.safetensors"),
    ("  gdrive:Embodied_AI_Cloud/runs/r1/out.json  ", "gdrive:Embodied_AI_Cloud/runs/r1/out.json"),
]


class TestColabDriveIsolationRem1(unittest.TestCase):
    def test_ctl_validate_drive_target_blocks_all_bypass_vectors(self) -> None:
        for bad in ADVERSARIAL_DRIVE_TARGETS:
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    ctl.validate_drive_target(bad)

    def test_ctl_validate_drive_target_allows_valid_paths(self) -> None:
        for raw, expected in VALID_DRIVE_TARGETS:
            with self.subTest(raw=raw):
                self.assertEqual(ctl.validate_drive_target(raw), expected)

    def test_ctl_normalize_drive_subpath_blocks_full_uri_and_relative_bypasses(self) -> None:
        bad_subpaths = [x for x in ADVERSARIAL_DRIVE_TARGETS if x != "Embodied_AI_Cloud/x"] + [
            "../Restricted_Tenant/secret",
            "foo/../../other",
            "a/../b",
            "sub/Private_Cloud/leak.bin",
            "foo\\bar",
            "a\nb",
            "/",
        ]
        for bad in bad_subpaths:
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    ctl.normalize_drive_subpath(bad)

        self.assertEqual(
            ctl.normalize_drive_subpath("g05_verify/a.bin"),
            "gdrive:Embodied_AI_Cloud/g05_verify/a.bin",
        )
        self.assertEqual(
            ctl.normalize_drive_subpath("gdrive:Embodied_AI_Cloud/g05_verify/a.bin"),
            "gdrive:Embodied_AI_Cloud/g05_verify/a.bin",
        )

    def test_runner_validate_and_split_remote_blocks_all_bypass_vectors(self) -> None:
        for bad in ADVERSARIAL_DRIVE_TARGETS:
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    runner.validate_drive_target(bad)
                if ":" in bad or not bad.strip():
                    with self.assertRaises(ValueError):
                        runner._split_remote(bad)

        for raw, expected in VALID_DRIVE_TARGETS:
            with self.subTest(raw=raw):
                self.assertEqual(runner.validate_drive_target(raw), expected)
                is_rem, rel = runner._split_remote(raw)
                self.assertTrue(is_rem)
                self.assertEqual(f"gdrive:{rel}", expected)

        # Local POSIX paths remain classified as local (not remote)
        is_rem, local_p = runner._split_remote("/content/scratch/g05_verify/a.bin")
        self.assertFalse(is_rem)
        self.assertEqual(local_p, "/content/scratch/g05_verify/a.bin")


class TestSshQuotingRem2(unittest.TestCase):
    def test_no_repr_formatting_in_ssh_commands(self) -> None:
        src = (BIN_DIR / "embodied_colab_ctl.py").read_text(encoding="utf-8")
        # Every ssh invocation line or helper must never use Python !r formatting
        for idx, line in enumerate(src.splitlines(), start=1):
            if "ssh" in line.lower() and "!r" in line:
                self.fail(f"Found forbidden '!r' on SSH line {idx}: {line}")

        for fn in (
            ctl.build_ssh_stat_sha_cmd,
            ctl.build_ssh_cat_cmd,
            ctl.build_ssh_recv_cmd,
            ctl.build_ssh_rm_cmd,
            ctl.build_ssh_mv_cmd,
        ):
            fn_src = inspect.getsource(fn)
            self.assertIn("shlex.quote", fn_src)
            self.assertNotIn("!r", fn_src)

    def test_adversarial_shell_injection_neutralized_by_shlex_quote(self) -> None:
        # Contains single quote + command substitution + backticks + semicolon!
        # With Python '!r', a string containing a single quote gets wrapped in double quotes "...",
        # causing POSIX /bin/sh to EXECUTE $(...) and `...`! shlex.quote MUST neutralize it.
        import hashlib

        with tempfile.TemporaryDirectory(prefix="emb_ssh_quote_test_") as td:
            canary_name = "INJECTION_CANARY"
            canary = Path(td) / canary_name
            evil_name = f"a'b$(touch {canary_name})`touch {canary_name}`;touch {canary_name};$(id).bin"
            evil_dir = Path(td) / f"dir'$(touch {canary_name})"
            evil_dir.mkdir(parents=True, exist_ok=True)
            evil_file = evil_dir / evil_name
            evil_part = evil_dir / f"{evil_name}.part"
            evil_dst = evil_dir / f"dst_{evil_name}"
            payload = b"safe-payload-bytes-12345"
            expected_sha = hashlib.sha256(payload).hexdigest()
            evil_file.write_bytes(payload)

            # 1. Verify build_ssh_cat_cmd executes cleanly under real /bin/sh with zero injection
            cat_cmd = ctl.build_ssh_cat_cmd(str(evil_file))
            res_cat = subprocess.run(["/bin/sh", "-c", cat_cmd], cwd=td, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True)
            self.assertEqual(res_cat.stdout, payload)
            self.assertFalse(canary.exists(), "Shell injection occurred in build_ssh_cat_cmd!")

            # 2. Verify build_ssh_recv_cmd + build_ssh_mv_cmd + build_ssh_rm_cmd safely handle evil paths
            recv_cmd = ctl.build_ssh_recv_cmd(str(evil_dir), str(evil_part))
            self.assertIn(shlex.quote(str(evil_dir)), recv_cmd)
            self.assertIn(shlex.quote(str(evil_part)), recv_cmd)
            mkdir_cat_only = f"mkdir -p -- {shlex.quote(str(evil_dir))} && cat > {shlex.quote(str(evil_part))}"
            subprocess.run(
                ["/bin/sh", "-c", mkdir_cat_only],
                cwd=td,
                input=payload,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                check=True,
            )
            self.assertFalse(canary.exists(), "Shell injection occurred in recv command!")
            self.assertEqual(evil_part.read_bytes(), payload)

            mv_cmd = ctl.build_ssh_mv_cmd(str(evil_part), str(evil_dst))
            subprocess.run(["/bin/sh", "-c", mv_cmd], cwd=td, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True)
            self.assertFalse(canary.exists(), "Shell injection occurred in build_ssh_mv_cmd!")
            self.assertEqual(evil_dst.read_bytes(), payload)
            self.assertFalse(evil_part.exists())

            rm_cmd = ctl.build_ssh_rm_cmd(str(evil_dst))
            subprocess.run(["/bin/sh", "-c", rm_cmd], cwd=td, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True)
            self.assertFalse(canary.exists(), "Shell injection occurred in build_ssh_rm_cmd!")
            self.assertFalse(evil_dst.exists())

            # 3. Also test stat -c%s + sha256sum end-to-end when running on Linux
            if sys.platform.startswith("linux"):
                stat_cmd = ctl.build_ssh_stat_sha_cmd(str(evil_file))
                res_st = subprocess.run(["/bin/sh", "-c", stat_cmd], cwd=td, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=True)
                self.assertFalse(canary.exists(), "Shell injection occurred in build_ssh_stat_sha_cmd!")
                out_lines = [ln.strip() for ln in res_st.stdout.splitlines() if ln.strip()]
                self.assertEqual(len(out_lines), 2)
                self.assertEqual(int(out_lines[0]), len(payload))
                self.assertEqual(out_lines[1].split()[0].lower(), expected_sha)


class TestThirdPartyNoticesRem3(unittest.TestCase):
    def test_hc6_notices_contain_resnet18_and_roll_jepa_ban(self) -> None:
        text = (ROOT / "THIRD_PARTY_NOTICES.md").read_text(encoding="utf-8")
        # Section 1: torchvision ResNet-18 + SHA-256 + BSD-3-Clause
        self.assertIn("ResNet-18", text)
        self.assertIn("resnet18_tv_in1k.pth", text)
        self.assertIn("19b09237bf0e4694f5807b91b082bd026d9c932ae21174b39583b6aaf2c80901", text)
        self.assertIn("BSD-3-Clause", text)
        # Section 2: teee000/Roll-JEPA unlicensed ban + Clean-Room requirement
        self.assertIn("teee000/Roll-JEPA", text)
        self.assertIn("license: None", text)
        self.assertIn("Clean-Room", text)


class TestDualTierQuotaGuardPhase9(unittest.TestCase):
    def test_dual_tier_allows_1_heavy_1_light_and_blocks_foreign_or_2_heavy(self) -> None:
        from unittest import mock

        with tempfile.TemporaryDirectory() as td:
            qdir = Path(td)
            with mock.patch.object(ctl, "reconcile_live_sessions", return_value=[]):
                # 1. Default single-GPU mode blocks second GPU
                ctl.check_and_reserve_slot("s_a100", "A100", True, 40.0, quota_dir=qdir, allow_dual_tier=False)
                with self.assertRaises(RuntimeError):
                    ctl.check_and_reserve_slot("s_l4_blocked", "L4", False, 15.0, quota_dir=qdir, allow_dual_tier=False)

                # 2. Dual-tier mode allows 1 light (L4) alongside 1 heavy (A100), but blocks a 2nd heavy or 2nd light
                ctl.check_and_reserve_slot("s_l4", "L4", False, 15.0, quota_dir=qdir, allow_dual_tier=True)
                with self.assertRaises(RuntimeError):
                    ctl.check_and_reserve_slot("s_h100", "H100", True, 40.0, quota_dir=qdir, allow_dual_tier=True)
                with self.assertRaises(RuntimeError):
                    ctl.check_and_reserve_slot("s_t4", "T4", False, 5.0, quota_dir=qdir, allow_dual_tier=True)
                ctl.release_slot("s_a100", quota_dir=qdir)
                ctl.release_slot("s_l4", quota_dir=qdir)

                # 3. Any active external-tenant GPU session MUST block embodied dual-tier reservation
                with ctl.quota_lock(qdir) as (_sf, state):
                    state["sessions"]["ext_gpu"] = {
                        "session": "ext_gpu",
                        "domain": "external_tenant",
                        "hardware_class": "gpu",
                        "gpu_type": "A100",
                    }
                with self.assertRaises(RuntimeError):
                    ctl.check_and_reserve_slot("s_l4_vs_ext", "L4", False, 15.0, quota_dir=qdir, allow_dual_tier=True)


class TestWave0AntiFakeGreenRatchets(unittest.TestCase):
    def test_live_repo_ratchets_1_and_2_enforce_on_current_checkout(self) -> None:
        changed, diff_txt, msg = ratchets.collect_git_diff_context(ROOT)
        locked = ratchets.verify_readonly_eval_and_physics_locks(ROOT, changed_files=changed, commit_message=msg)
        self.assertGreaterEqual(len(locked), 5)
        scanned = ratchets.scan_test_anti_skip_sleep_and_tol_ratchet(ROOT, diff_text=diff_txt, commit_message=msg)
        self.assertGreaterEqual(scanned, 4)

    def test_adversarial_ratchets_1_2_and_3(self) -> None:
        with self.assertRaises(ValueError):
            ratchets.verify_readonly_eval_and_physics_locks(
                ROOT, changed_files=["stacks/jepa_lewm/phase21_seed_vault.py"], commit_message="sneaky edit"
            )
        with self.assertRaises(ValueError):
            ratchets.verify_readonly_eval_and_physics_locks(
                ROOT, changed_files=["stacks/stack_b/safety_fsm.py"], commit_message="[ALLOW-SPEC-CHANGE]"
            )
        for bad_line in ("@pytest.mark." + "skip", "    time." + "sleep(1)", "    assert ok, " + "atol=0.25"):
            bad_diff = f"+++ b/stacks/jepa_lewm/test_fake.py\n@@ -1,0 +1,1 @@\n+{bad_line}\n"
            with self.assertRaises(ValueError):
                ratchets.scan_diff_for_weakened_assertions(bad_diff)

        good_rep = {
            "commit_sha": "a" * 40,
            "safety_fsm_sha256": ratchets.FROZEN_SAFETY_FSM_SHA256,
            "model_shas": {"ckpt.pt": "b" * 64},
            "seed_range": [7800, 7899],
            "gpu_tier": "T4",
            "n_episodes": 100,
            "safety_violations": 0,
            "xfrc_zero": True,
            "cu_delta": 1.75,
        }
        self.assertTrue(ratchets.validate_stage_yield_evidence_report(good_rep)["verified"])
        with self.assertRaises(ValueError):
            ratchets.validate_stage_yield_evidence_report({**good_rep, "seed_range": [10000, 10099]})
        with self.assertRaises(ValueError):
            ratchets.validate_stage_yield_evidence_report({**good_rep, "xfrc_zero": False})


if __name__ == "__main__":
    suite = unittest.defaultTestLoader.loadTestsFromModule(sys.modules[__name__])
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    raise SystemExit(0 if result.wasSuccessful() else 1)
