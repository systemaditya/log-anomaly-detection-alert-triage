"""Bundle the summary tables in results/tables/ into web/data.json for the results dashboard.

Run from the repository root after any table changes:

    python scripts/build_dashboard_data.py

The dashboard (web/) is a static site; it reads only this file, so every number it
shows comes from the committed tables.
"""

import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "results" / "tables"
OUT = ROOT / "web" / "data.json"


def cast(value: str):
    if value == "":
        return None
    try:
        number = float(value)
    except ValueError:
        return value
    return int(number) if number.is_integer() and "." not in value else number


def main() -> None:
    data = {}
    for path in sorted(TABLES.glob("*.csv")):
        with path.open(newline="") as f:
            data[path.stem] = [{k: cast(v) for k, v in row.items()} for row in csv.DictReader(f)]
    OUT.write_text(json.dumps(data, separators=(",", ":")))
    print(f"wrote {OUT} ({len(data)} tables)")


if __name__ == "__main__":
    main()
