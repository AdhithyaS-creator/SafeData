"""
The last step before a release leaves SafeData.

A release keeps the row order of its source. If nobody was deleted, row i is
person i, whatever was done to the values. Sorting by the published values
replaces that order with one that says nothing new.

Measure a release before this step: the measurements use the original index to
know who each record is.
"""

import pandas as pd


def published_order(release: pd.DataFrame) -> pd.DataFrame:
    """
    Sort by every column, left to right, keeping the original index.

    Only identical records can swap places, so the order of the values does not
    depend on the order they arrived in. A shuffle with a fixed seed would not
    do: the code is public, so anyone could undo it.

    The index still says who each record is. It is kept only so that an attack
    can be scored; use prepare_release for anything that is published.
    """
    return release.sort_values(list(release.columns))


def prepare_release(release: pd.DataFrame) -> pd.DataFrame:
    """The table to publish: sorted by its own values, without the original index."""
    return published_order(release).reset_index(drop=True)
