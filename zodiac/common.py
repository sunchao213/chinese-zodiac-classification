import csv
import json
import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
# Keep model downloads on the same drive as the project. Set before importing Paddle.
os.environ.setdefault("PADDLE_HOME", str(PROJECT_ROOT / ".cache" / "paddle"))
os.environ.setdefault("MPLCONFIGDIR", str(PROJECT_ROOT / ".cache" / "matplotlib"))


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def write_csv(path, rows, fields):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def load_classes(root):
    classes = read_json(Path(root) / "classes.json")
    if len(classes) != 12 or [x["id"] for x in classes] != list(range(12)):
        raise ValueError("classes.json must list exactly 12 ordered classes with IDs 0..11")
    if len({x["folder"] for x in classes}) != 12:
        raise ValueError("Class folder names must be unique")
    if any(not x.get("name_zh") for x in classes):
        raise ValueError("Each class needs name_zh")
    return classes

