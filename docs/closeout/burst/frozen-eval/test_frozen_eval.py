"""Offline unit tests. No model runtime, external paths or test labels."""
import copy
import json
import os
from pathlib import Path
import tempfile
from unittest import TestCase, mock, main

import frozen_eval as f

ROOT = Path(__file__).resolve().parent


def fake_freeze():
    m = json.loads((ROOT / "freeze_manifest.json").read_text())
    m.update(status="frozen", freeze_utc="2026-11-25T17:00:00Z", approved_by="test reviewer",
             test_unseen_attestation=True, deployment_candidate="ce_compiled_fp32_b1",
             validation_decision="Reviewed validation evidence.", flashattention_scope="not_claimed",
             quantization_disposition="excluded_unmet", quantization_exclusion_reason="Unmet after validation-only checks, not claimed.",
             bundle_sha256={name: f.sha(ROOT / name) for name in f.BUNDLE})
    return m


class GuardTests(TestCase):
    def test_draft_is_nonexecuting_and_sets_pairs(self):
        draft = f.parse_manifest(ROOT / "freeze_manifest.json")
        self.assertEqual(f.plan(draft)["ce_bf16_contiguous_b64"]["reference"], "ce_eager_fp32_b64")
        with self.assertRaisesRegex(RuntimeError, "Draft cannot open"):
            f.authorize(draft, f.APPROVAL, "hash", "hash")

    def test_cli_rejects_draft_before_any_input_check_or_model_setup(self):
        args = ["frozen_eval.py", "--manifest", str(ROOT / "freeze_manifest.json"), "--evaluate"]
        with mock.patch("sys.argv", args), mock.patch("os.environ", {"SCRATCH": "/nowhere"}):
            with mock.patch.object(f, "verify_inputs") as checks, mock.patch.object(f, "prepare") as prep:
                with self.assertRaisesRegex(RuntimeError, "Draft cannot open"):
                    f.main()
                checks.assert_not_called()
                prep.assert_not_called()

    def test_approval_uses_exact_digest_and_allocation(self):
        with mock.patch.dict(os.environ, {"SLURM_JOB_ID": "123"}):
            m = fake_freeze()
            f.authorize(m, f.APPROVAL, "b"*64, "b"*64)
            with self.assertRaisesRegex(RuntimeError, "exact reviewed"):
                f.authorize(m, f.APPROVAL, "c"*64, "b"*64)
            with self.assertRaisesRegex(RuntimeError, "exact reviewed"):
                f.authorize(m, "looks good", "b"*64, "b"*64)
        with mock.patch.dict(os.environ, {}, clear=True):
            with self.assertRaisesRegex(RuntimeError, "Slurm"):
                f.authorize(m, f.APPROVAL, "b"*64, "b"*64)

    def test_frozen_manifest_binds_bundle(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "manifest.json"
            m = fake_freeze()
            p.write_text(json.dumps(m))
            self.assertEqual(f.parse_manifest(p), m)
            m["bundle_sha256"]["frozen_eval.py"] = "0" * 64
            p.write_text(json.dumps(m))
            with self.assertRaisesRegex(RuntimeError, "mismatch"):
                f.parse_manifest(p)

    def test_core_candidate_freeze_gate(self):
        m = fake_freeze()
        self.assertIn("ce_compiled_fp32_b1", f.plan(m))
        for attr, val in [("quantization_disposition", "pending_core_validation"),
                          ("deployment_candidate", "not_a_candidate"), ("flashattention_scope", "pending")]:
            bad = copy.deepcopy(m)
            bad[attr] = val
            with self.assertRaises(RuntimeError):
                f.plan(bad)

    def test_quant_requires_a_matched_triplet(self):
        m = fake_freeze()
        m["quantization_disposition"] = "include_validated"
        m["quant_candidates"] = [dict(name=role, role=role, backend="ort_cpu",
            precision="fp32" if role=="matched_fp32" else "int8", batch=64,
            validation_evidence="sample validation evidence", artifact=f"results/{role}.onnx", sha256="f"*64)
            for role in ("ptq", "trained_qat", "matched_fp32")]
        self.assertEqual(f.plan(m)["trained_qat"]["reference"], "matched_fp32")
        bad = copy.deepcopy(m)
        bad["quant_candidates"].pop()
        with self.assertRaisesRegex(RuntimeError, "together"):
            f.plan(bad)
        bad = copy.deepcopy(m)
        bad["deployment_candidate"] = "ptq"
        with self.assertRaisesRegex(RuntimeError, "CPU-only"):
            f.plan(bad)
        bad = copy.deepcopy(m)
        bad["quant_candidates"][0]["batch"] = 1
        with self.assertRaisesRegex(RuntimeError, "matched backend and batch"):
            f.plan(bad)

    def test_ledger_is_one_use_even_after_crash(self):
        with tempfile.TemporaryDirectory() as d:
            ledger = f.reserve(Path(d), {"status": "mock"})
            self.assertTrue((ledger / "claimed.json").is_file())
            with self.assertRaises(FileExistsError):
                f.reserve(Path(d), {"status": "copy"})
            self.assertFalse((ledger / "summary.json").exists())

    def test_cli_preflight_stops_before_runtime_and_ledger(self):
        args = ["frozen_eval.py", "--manifest", str(ROOT / "freeze_manifest.json"), "--preflight"]
        with mock.patch("sys.argv", args), mock.patch.dict(os.environ, {"SCRATCH": "/nowhere"}):
            with mock.patch.object(f, "verify_inputs") as checks, mock.patch.object(f, "prepare") as prep, \
                 mock.patch.object(f, "reserve") as reserve, mock.patch.object(f, "evaluate") as assess:
                f.main()
                checks.assert_called_once()
                prep.assert_not_called()
                reserve.assert_not_called()
                assess.assert_not_called()

    def test_approved_dispatch_requires_ledger_before_evaluation(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            manifest = root / "freeze_manifest.json"
            manifest.write_text(json.dumps(fake_freeze()))
            args = ["frozen_eval.py", "--manifest", str(manifest), "--evaluate",
                    "--approval", f.APPROVAL, "--approved-sha256", f.sha(manifest)]
            base = root / f.STAGE
            base.mkdir()
            with mock.patch("sys.argv", args), mock.patch.dict(os.environ, {"SCRATCH": str(root), "SLURM_JOB_ID": "123"}):
                with mock.patch.object(f, "verify_inputs"), mock.patch.object(f, "prepare", return_value=(None, [], {})):
                    def mock_eval(*params):
                        ledger = params[-2]
                        self.assertEqual(ledger.name, f.LEDGER)
                        self.assertTrue((ledger / "claimed.json").is_file())
                        raise RuntimeError("mock run failed")
                    with mock.patch.object(f, "evaluate", side_effect=mock_eval):
                        with self.assertRaisesRegex(SystemExit, "One-use ledger stays locked"):
                            f.main()
            self.assertTrue((base / f.LEDGER / "incomplete.json").is_file())

    def test_reject_symlink_escape_and_artifact_digest(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)
            (p / "stage").mkdir()
            (p / "foreign").write_bytes(b"no")
            (p / "stage" / "link").symlink_to(p / "foreign")
            with self.assertRaisesRegex(RuntimeError, "out-of-repo"):
                f.trusted_file(p / "stage", "link")
            with self.assertRaisesRegex(RuntimeError, "mismatch"):
                f.verify(p / "foreign", "0"*64)


if __name__ == "__main__":
    main()
