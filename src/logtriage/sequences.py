"""Turn sessions into ordered sequences of event numbers, the input every detector uses."""

from __future__ import annotations

import pandas as pd


def event_sequences(sessions: pd.DataFrame, line_events: pd.DataFrame) -> pd.Series:
    """Return one list of event numbers per session, in log order.

    ``sessions`` needs ``line_ids`` (lists of line numbers, as built by
    ``build_sessions``); ``line_events`` needs ``line_id`` and ``event`` columns
    (one row per parsed line). The result is aligned with ``sessions.index``.
    """
    lookup = line_events.set_index("line_id")["event"]
    exploded = sessions["line_ids"].explode()
    events = exploded.map(lookup)
    if events.isna().any():
        raise ValueError(f"{int(events.isna().sum())} line_ids have no parsed event")
    return events.astype("int32").groupby(level=0, sort=False).agg(list).reindex(sessions.index)
