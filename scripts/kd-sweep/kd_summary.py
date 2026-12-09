"""Report successful validation cells and identify missing ones."""
import csv
import json
from pathlib import Path
import sys

root = Path(sys.argv[1])
fields = ["temperature", "alpha", "best_epoch", "macro_f1_4", "macro_f1", "accuracy", "val_loss", "macro_f1_drop_points"]
expected = {(t, a) for t in (2., 4., 8.) for a in (.5, .7, .9)}
seen = set()
rows = []
for path in sorted(root.glob("kd-*/student/metrics.json")):
    status = path.parents[1] / "exit-code.txt"
    if not status.is_file() or status.read_text().strip() != "0":
        continue
    m = json.loads(path.read_text())
    key = (m["temperature"], m["alpha"])
    assert key in expected and key not in seen, (key, path)
    assert m["top_level_split"] == "val" and m["epochs"] == 30 and m["best_epoch"] >= 1
    assert m["teacher_untrained"] is False and m["test_evaluated"] is False and "test" not in m
    assert len(m["history"]) == 30 and m["best_epoch"] <= 30
    rows.append({f: m[f] for f in fields})
    seen.add(key)
writer = csv.DictWriter(sys.stdout, fieldnames=fields)
writer.writeheader()
writer.writerows(sorted(rows, key=lambda r: (-r["macro_f1_4"], r["val_loss"])))
print(f"{len(rows)}/9 complete. Missing cells {sorted(expected-seen)}", file=sys.stderr)
