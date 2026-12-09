"""Verify inputs for the original Carinthia KD protocol; no training or device required."""
import hashlib
from pathlib import Path

INPUTS = {
    "results/semdefect_diag_20261123_seed42_j41659_teacher/best.pt": "5339e7af602056593cde73158b71e7618d1d6fc1a507ccc18e99c3004549fc84",
    "splits/carinthia_seed42.json": "4431a2848ce6ddc8ba2243e40aab3286d0cf0f07cd1708160dd978f331f2b05d",
    "data_real/carinthia/data/carinthia.csv": "040ea33ca45fc9dcd74fde2e811b1b576879d00afd1ba4383dc9dc01b0328905",
}

def main():
    for filename, expected in INPUTS.items():
        path = Path(filename)
        if not path.is_file():
            raise SystemExit(f"Missing input: {path}")
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        if digest.hexdigest() != expected:
            raise SystemExit(f"Checksum mismatch: {path}")
        print("OK", path)
    from semdefect.distill.train import check_inputs, load_cfg
    config = load_cfg("configs/distill_effb0.yaml", ["class_weights=null", "eval.test=false"])
    check_inputs(config)
    # Exercise the same pretrained student factory on CPU with the offline cache.
    from semdefect.distill import build_student
    build_student(config["student"]["name"], pretrained=True, img_size=config["img_size"])
    print("Project data paths and pretrained student initialization passed.")

if __name__ == "__main__":
    main()
