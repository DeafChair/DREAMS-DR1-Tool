# -*- coding: utf-8 -*-
"""kit 共用的小工具：表格格式化 + csv/json 输出。"""
from __future__ import annotations

import csv
import json
import sys
import unicodedata


def dwidth(s: str) -> int:
    return sum(2 if unicodedata.east_asian_width(ch) in "WF" else 1 for ch in s)


def pad(s: str, n: int) -> str:
    return s + " " * max(0, n - dwidth(s))


def fmt(v) -> str:
    if v is None:
        return "-"
    if isinstance(v, bool):
        return "Y" if v else "N"
    if isinstance(v, float):
        if v != v:                      # NaN -> "-"
            return "-"
        if v == int(v) and abs(v) < 1e6:
            return str(int(v))
        return f"{v:.6g}"
    s = str(v)
    return s if s else "-"


def print_rows(rows: list[dict], cols: list[str], max_width: int = 40) -> None:
    data = [[fmt(r.get(c)) for c in cols] for r in rows]
    widths = []
    for i, c in enumerate(cols):
        w = max([dwidth(c)] + [dwidth(r[i]) for r in data])
        widths.append(min(w, max_width))
    print("  ".join(pad(c, widths[i]) for i, c in enumerate(cols)))
    print("  ".join("-" * widths[i] for i in range(len(cols))))
    for r in data:
        cells = []
        for i, v in enumerate(r):
            if dwidth(v) > widths[i]:
                v = v[: max(1, widths[i] - 1)] + "~"
            cells.append(pad(v, widths[i]))
        print("  ".join(cells))


def emit(rows: list[dict], cols: list[str], as_json: bool = False,
         as_csv: bool = False) -> None:
    if as_json:
        print(json.dumps(rows, ensure_ascii=False, indent=1, default=str))
    elif as_csv:
        w = csv.writer(sys.stdout)
        w.writerow(cols)
        for r in rows:
            w.writerow([r.get(c) for c in cols])
    else:
        print_rows(rows, cols)
