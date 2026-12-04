"""Tabular utilities with transparent fallback when Pandas DLLs are blocked."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pyarrow as pa

_PANDAS_CHECKED = False
_PANDAS_MODULE: Any = None
_PANDAS_ERROR: Optional[str] = None


def get_pandas() -> Tuple[Any, Optional[str]]:
    """Attempt to import pandas once and cache either the module or error."""
    global _PANDAS_CHECKED, _PANDAS_MODULE, _PANDAS_ERROR
    if not _PANDAS_CHECKED:
        try:
            import pandas as pd  # type: ignore

            _PANDAS_MODULE = pd
            _PANDAS_ERROR = None
        except (ImportError, OSError) as exc:
            _PANDAS_MODULE = None
            _PANDAS_ERROR = f"{type(exc).__name__}: {exc}"
        _PANDAS_CHECKED = True
    return _PANDAS_MODULE, _PANDAS_ERROR


def to_display_table(rows: List[Dict[str, Any]]) -> Any:
    """Return a pandas DataFrame when available, or a pyarrow Table fallback.

    Streamlit's st.dataframe accepts pyarrow.Table directly without importing pandas.
    """
    pd_mod, _ = get_pandas()
    if pd_mod is not None:
        return pd_mod.DataFrame(rows)
    if not rows:
        return pa.table({})
    return pa.Table.from_pylist(rows)


def write_rows_to_csv(rows: List[Dict[str, Any]], path: str | Path) -> Path:
    """Write structured row dicts to CSV using pandas when available or stdlib csv."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    pd_mod, _ = get_pandas()
    if pd_mod is not None:
        pd_mod.DataFrame(rows).to_csv(out, index=False)
        return out

    if not rows:
        out.write_text("", encoding="utf-8")
        return out

    fieldnames: List[str] = []
    for row in rows:
        for k in row.keys():
            if k not in fieldnames:
                fieldnames.append(k)

    with out.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return out
