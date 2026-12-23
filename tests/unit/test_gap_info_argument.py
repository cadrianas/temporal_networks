"""
Every gap-aware function accepts ``gap_info`` to set the time step.

Weekly snapshots labelled by date look like daily data with a gap at every
step. With an explicit ``gap_threshold=7`` they must give the same results as
the same snapshots labelled ``YYYY-Wnn``.
"""

import inspect
import random
import warnings
from datetime import date, timedelta

import igraph as ig
import numpy as np
import pandas as pd
import pytest

import temporal_networks as tn

# Seven weeks, with the fifth one not observed.
MONDAYS = [date(2024, 1, 1) + timedelta(weeks=w) for w in (0, 1, 2, 3, 5, 6)]
BY_DATE = [d.isoformat() for d in MONDAYS]
BY_WEEK = ["{0}-W{1:02d}".format(*d.isocalendar()) for d in MONDAYS]

# Functions that need more than (graphs, graph_labels).
EXTRA = {
    "vertex_properties": {"node_name": "n1"},
    "communities_measures": {"seed": 1, "algorithms": ["louvain"]},
    "track_communities": {"seed": 1},
    "flag_anomalous_snapshots": {"threshold": 1.0},
}
FUNCTIONS = [name for name in tn.__all__
             if {"graphs", "graph_labels"}
             <= set(inspect.signature(getattr(tn, name)).parameters)]


@pytest.fixture(scope="module")
def graphs():
    rng = random.Random(5)
    result = []
    for _ in MONDAYS:
        edges = [(i, j) for i in range(8) for j in range(i + 1, 8)
                 if rng.random() < 0.3]
        g = ig.Graph(n=8, edges=edges)
        g.vs["name"] = [f"n{i}" for i in range(8)]
        result.append(g)
    return result


def _comparable(result):
    """Drop what depends on the label text or the unit of time."""
    if isinstance(result, dict):
        result = pd.concat(result)
    if isinstance(result, pd.DataFrame):
        for column in ("interval", "mean_interval", "std_interval"):
            if column in result:
                result = result.assign(
                    **{column: result[column] / result[column].max()})
        return result.drop(columns=["Graph", "label", "start_label",
                                    "end_label"], errors="ignore")
    return pd.DataFrame({"value": [result]})


def test_the_list_of_functions_is_complete():
    assert len(FUNCTIONS) == 18


@pytest.mark.parametrize("name", FUNCTIONS)
def test_dates_with_gap_info_equal_week_labels(name, graphs):
    function, extra = getattr(tn, name), EXTRA.get(name, {})
    gaps = tn.detect_temporal_gaps(BY_DATE, gap_threshold=7)
    assert gaps["segments"] == [(0, 4), (4, 6)]

    with warnings.catch_warnings():
        warnings.filterwarnings("error", message="Every step")
        by_date = function(graphs, graph_labels=BY_DATE, gap_info=gaps,
                           **extra)
    by_week = function(graphs, graph_labels=BY_WEEK, **extra)
    pd.testing.assert_frame_equal(_comparable(by_date), _comparable(by_week))


@pytest.mark.parametrize("name", FUNCTIONS)
def test_gap_info_for_other_labels_is_rejected(name, graphs):
    other = tn.detect_temporal_gaps(BY_WEEK[:3])
    with pytest.raises(ValueError, match="gap_info covers 3 labels"):
        getattr(tn, name)(graphs, graph_labels=BY_WEEK, gap_info=other,
                          **EXTRA.get(name, {}))


def test_unit_of_gap_info_is_used_for_intervals():
    """Month-start dates are evenly spaced in months, but not in days."""
    labels = [f"2024-{month:02d}-01" for month in range(1, 7)]
    graphs = [ig.Graph(n=2, edges=[(0, 1)]) for _ in labels]
    gaps = tn.detect_temporal_gaps(labels, gap_threshold=1, unit="months")
    assert not gaps["has_gaps"]
    table = tn.burstiness_coefficient(graphs, labels, gap_info=gaps)
    assert table["mean_interval"].tolist() == [1.0]
    assert table["burstiness"].tolist() == [-1.0]


def test_business_days():
    labels = [d.date().isoformat()
              for d in pd.bdate_range("2024-01-01", "2024-01-19")]
    graphs = [ig.Graph(n=2, edges=[(0, 1)]) for _ in labels]
    gaps = tn.detect_temporal_gaps(labels, gap_threshold=3)
    sim = tn.snapshot_similarity(graphs, labels, gap_info=gaps)
    assert np.all(sim["jaccard"] == 1.0)
