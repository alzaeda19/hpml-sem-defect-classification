#!/usr/bin/env python3
"""Materialize the core-only manifest after explicit team approval; never evaluates data."""
import argparse
from datetime import datetime, timezone
from hashlib import file_digest
import json
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--approved-by", required=True)
    p.add_argument("--confirm", required=True)
    p.add_argument("--flashattention-scope", required=True,
                   choices=("not_claimed", "separate_validated_experiment"))
    p.add_argument("--quantization-decision", required=True)
    args = p.parse_args()
    if (len(args.approved_by.strip()) < 4 or
            args.approved_by.startswith("ACTUAL APPROVING") or
            args.quantization_decision.startswith("REPLACE WITH") or
            args.confirm != "CORE_FP32_SCOPE_APPROVED_TEST_UNSEEN" or
            len(args.quantization_decision.strip()) < 30):
        p.error("Need named approval, exact core-only/no-prior-test attestation, and documented INT8 decision.")
    here = Path(__file__).resolve().parent
    m = json.loads((here / "freeze_manifest.core.draft.json").read_text())
    if m["status"] != "draft" or m["quant_candidates"] or m["deployment_candidate"] != "ce_compiled_fp32_b1":
        p.error("Core proposal contents have changed; review them before freezing.")
    m.update(status="frozen", approved_by=args.approved_by.strip(),
             freeze_utc=datetime.now(timezone.utc).isoformat(), test_unseen_attestation=True,
             flashattention_scope=args.flashattention_scope,
             quantization_disposition="excluded_unmet",
             quantization_exclusion_reason=m["quantization_exclusion_reason"] +
                 " Reviewed freeze decision: " + args.quantization_decision.strip())
    for name in ("frozen_eval.py", "frozen_eval.sbatch"):
        with (here / name).open("rb") as f:
            m["bundle_sha256"][name] = file_digest(f, "sha256").hexdigest()
    out = here / "freeze_manifest.core.approved.json"
    with out.open("x") as f:
        json.dump(m, f, indent=2)
        f.write("\n")
    with out.open("rb") as f:
        print(out.name, file_digest(f, "sha256").hexdigest())


if __name__ == "__main__":
    main()
