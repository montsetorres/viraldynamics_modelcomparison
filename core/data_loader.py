"""
CSV loader for per-subject viral load data.

Expected layout: one CSV file per subject inside a data directory.
Each CSV has two relevant columns — time (days since infection) and viral
load. Column names are configurable. The loader auto-detects whether the
viral-load column is on the linear or log10 scale.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import numpy as np
import pandas as pd


@dataclass
class SubjectData:
    subject_id: str
    t: np.ndarray            # days since infection
    v_log10: np.ndarray      # log10(vRNA copies / ml)

    def __len__(self) -> int:
        return len(self.t)


def _detect_log_scale(v: np.ndarray) -> bool:
    """Heuristic: if all values < 20, assume already log10. Viral loads are
    typically 10^2 - 10^9 copies/ml, so a value of 7 on the linear scale would
    be nonsensical. Tunable if your data violates this."""
    finite = v[np.isfinite(v)]
    if len(finite) == 0:
        return False
    return finite.max() < 20.0


def load_subject_csv(
    path: str | Path,
    time_col: str = "time",
    vl_col: str = "viral_load",
    subject_id: str | None = None,
    is_log10: bool | None = None,
    floor: float = 1e-3,
) -> SubjectData:
    """Load a single subject's CSV.

    Args:
        path: path to CSV file.
        time_col, vl_col: column names. Case-insensitive match is attempted.
        subject_id: defaults to file stem.
        is_log10: force-interpret VL column as log10 or linear. If None,
            auto-detect.
        floor: replace VL values <= 0 with this before taking log10.
    """
    path = Path(path)
    df = pd.read_csv(path)
    cols_lower = {c.lower(): c for c in df.columns}
    if time_col not in df.columns:
        time_col = cols_lower.get(time_col.lower(), time_col)
    if vl_col not in df.columns:
        vl_col = cols_lower.get(vl_col.lower(), vl_col)
    if time_col not in df.columns or vl_col not in df.columns:
        raise KeyError(
            f"Could not find columns {time_col!r}/{vl_col!r} in {path.name}. "
            f"Available: {list(df.columns)}"
        )
    df = df[[time_col, vl_col]].dropna()
    df = df.sort_values(time_col).reset_index(drop=True)
    t = df[time_col].to_numpy(dtype=float)
    v = df[vl_col].to_numpy(dtype=float)

    log_scale = is_log10 if is_log10 is not None else _detect_log_scale(v)
    if log_scale:
        v_log10 = v
    else:
        v_safe = np.where(v > 0, v, floor)
        v_log10 = np.log10(v_safe)

    sid = subject_id if subject_id is not None else path.stem
    # Strip whitespace and forbid characters that break Windows folder names.
    sid = str(sid).strip()
    for ch in ' \t\n\r':
        sid = sid.replace(ch, '_')
    return SubjectData(subject_id=sid, t=t, v_log10=v_log10)


def load_directory(
    data_dir: str | Path,
    pattern: str = "*.csv",
    **kwargs,
) -> list[SubjectData]:
    """Load every CSV in a directory as one subject each."""
    data_dir = Path(data_dir)
    paths = sorted(data_dir.glob(pattern))
    if not paths:
        raise FileNotFoundError(f"No files matching {pattern} in {data_dir}")
    return [load_subject_csv(p, **kwargs) for p in paths]


def iter_subjects(subjects: list[SubjectData]) -> Iterator[SubjectData]:
    for s in subjects:
        yield s
