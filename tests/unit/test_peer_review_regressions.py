"""
Regression tests for bugs found by applying a peer-review checklist.

Most of these bugs were silent: the function returned a plausible-looking
result that was wrong. Every class has tests that fail on release 0.1.0; the
others guard against over-correcting. The path algorithms are also compared
with plain enumeration of all paths in small random networks.
"""

import itertools
import random
import warnings

import igraph as ig
import numpy as np
import pandas as pd
import pytest

import temporal_networks as tn
from temporal_networks._community_utils import _detect_communities
from temporal_networks.plot_community_evolution import (
    _create_animation_frames,
)


def _events(times, sources, targets, **extra):
    return pd.DataFrame({"t": times, "u": sources, "v": targets, **extra})


def _path_graph(n_edges=2):
    return ig.Graph(n=4, edges=[(i, i + 1) for i in range(n_edges)])


# ---------------------------------------------------------------- ingestion

class TestEventIngestion:

    @pytest.mark.parametrize("times", [[2019, 2020], [0.0, 1.0]])
    def test_numeric_times_are_rejected(self, times):
        """Years used to be read as nanoseconds, giving one 1970 snapshot."""
        df = _events(times, ["a", "b"], ["b", "c"])
        with pytest.raises(ValueError, match="numeric"):
            tn.snapshots_from_events(df, "t", "u", "v", freq="Y")

    def test_suggested_conversion_for_years_works(self):
        df = _events([2019, 2020], ["a", "b"], ["b", "c"])
        df["t"] = df["t"].astype(str)
        _, labels = tn.snapshots_from_events(df, "t", "u", "v", freq="Y")
        assert labels == ["2019", "2020"]

    @pytest.mark.parametrize("missing", [None, np.nan])
    def test_missing_endpoint_is_rejected(self, missing):
        """It used to create a node named 'nan' and drop the event."""
        df = _events(["2024-01", "2024-01"], ["a", "b"], ["b", missing])
        with pytest.raises(ValueError, match="no value in 'v'"):
            tn.snapshots_from_events(df, "t", "u", "v")

    def test_int_and_float_ids_are_the_same_node(self):
        df = _events(["2024-01", "2024-01"], [1, 2], [2.0, 3.0])
        graphs, _ = tn.snapshots_from_events(df, "t", "u", "v")
        assert graphs[0].vs["name"] == ["1", "2", "3"]
        assert graphs[0].ecount() == 2

    def test_time_zone_does_not_shift_the_bin(self):
        times = pd.to_datetime(["2024-01-01 00:30", "2024-02-01 00:30"])
        df = _events(times.tz_localize("Europe/Athens"),
                     ["a", "b"], ["b", "c"])
        _, labels = tn.snapshots_from_events(df, "t", "u", "v")
        assert labels == ["2024-01", "2024-02"]

    def test_missing_weight_is_rejected(self):
        df = _events(["2024-01", "2024-01"], ["a", "b"], ["b", "c"],
                     w=[1.0, np.nan])
        with pytest.raises(ValueError, match="weight_col"):
            tn.snapshots_from_events(df, "t", "u", "v", weight_col="w")

    def test_subdaily_freq_gives_a_clear_error(self):
        times = pd.date_range("2024-01-01", periods=5, freq="h")
        df = _events(times, ["a"] * 5, ["b"] * 5)
        with pytest.raises(ValueError, match="shorter than a day"):
            tn.snapshots_from_events(df, "t", "u", "v", freq="h")


# -------------------------------------------------------------- time labels

class TestLabels:

    def test_integer_year_labels(self):
        sim = tn.snapshot_similarity([_path_graph()] * 3, [2019, 2020, 2023])
        assert sim["jaccard"].iloc[0] == 1.0
        assert np.isnan(sim["jaccard"].iloc[1])

    def test_warns_when_every_step_is_a_gap(self):
        labels = ["2024-01-01", "2024-01-08", "2024-01-15"]
        with pytest.warns(UserWarning, match="Every step"):
            tn.detect_temporal_gaps(labels)

    @pytest.mark.parametrize("labels", [
        ["2024-02", "2024-01"], ["2024-01", "2024-01"]])
    def test_warns_when_labels_are_not_increasing(self, labels):
        with pytest.warns(UserWarning, match="chronological"):
            tn.detect_temporal_gaps(labels)

    @pytest.mark.parametrize("labels", [
        ["2024-01", "2024-02", "2024-06", "2024-07"],
        ["2024-01", "2024-06"],
        ["2024-01-01", "2024-01-08", "2024-01-15"],
    ])
    def test_no_warning_for_ordinary_or_explicit_cadence(self, labels):
        threshold = 7 if len(labels[0]) == 10 else None
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            tn.detect_temporal_gaps(labels, gap_threshold=threshold)


# --------------------------------------------------- time-respecting paths

def _random_sequence(seed, directed):
    rng = random.Random(seed)
    graphs = []
    for _ in range(4):
        pairs = (itertools.permutations(range(5), 2) if directed
                 else itertools.combinations(range(5), 2))
        edges = [p for p in pairs if rng.random() < 0.18]
        graphs.append(ig.Graph(n=5, edges=edges, directed=directed))
    return graphs


def _enumerate_walks(graphs, source, allow_wait):
    """Every time-respecting walk from ``source`` as [(node, step), ...]."""
    walks, frontier = [[(source, 0)]], [[(source, 0)]]
    while frontier:
        longer = []
        for walk in frontier:
            node, step = walk[-1]
            last = len(graphs) if allow_wait else min(step + 1, len(graphs))
            for t in range(step, last):
                for nxt in graphs[t].neighbors(node, mode="out"):
                    longer.append(walk + [(nxt, t + 1)])
        walks += longer
        frontier = longer
    return walks


@pytest.mark.parametrize("directed", [True, False])
@pytest.mark.parametrize("seed", range(6))
class TestPathsAgainstEnumeration:

    @pytest.mark.parametrize("allow_wait", [True, False])
    def test_reachability(self, seed, directed, allow_wait):
        graphs = _random_sequence(seed, directed)
        table = tn.temporal_reachability(graphs, allow_wait=allow_wait)
        for source in range(5):
            expected = {}
            for walk in _enumerate_walks(graphs, source, allow_wait):
                node, step = walk[-1]
                expected[node] = min(step, expected.get(node, step))
            rows = table[(table.source == source) & table.reachable]
            assert dict(zip(rows.target, rows.first_arrival_idx)) == expected

    def test_betweenness(self, seed, directed):
        graphs = _random_sequence(seed, directed)
        expected = dict.fromkeys(range(5), 0.0)
        for source in range(5):
            walks = _enumerate_walks(graphs, source, True)
            first = {}
            for walk in walks:
                node, step = walk[-1]
                first[node] = min(step, first.get(node, step))
            # Prefix-foremost: every node on the path is reached at its own
            # earliest arrival.
            foremost = [w for w in walks
                        if all(first[node] == step for node, step in w)]
            for target in set(first) - {source}:
                paths = [w for w in foremost if w[-1][0] == target]
                for path in paths:
                    for node, _ in path[1:-1]:
                        expected[node] += 1 / len(paths)
        table = tn.temporal_betweenness(graphs, normalized=False)
        actual = dict(zip(table.node, table.betweenness))
        assert actual == pytest.approx(expected)


def test_strict_path_through_a_node_reached_twice():
    """s-x-v-w is valid although v was already reached directly from s."""
    graphs = []
    for edges in ([("s", "v"), ("s", "x")], [("x", "v")], [("v", "w")]):
        g = ig.Graph(directed=True)
        g.add_vertices(["s", "v", "w", "x"])
        g.add_edges(edges)
        graphs.append(g)
    table = tn.temporal_reachability(graphs, allow_wait=False)
    row = table[(table.source == "s") & (table.target == "w")].iloc[0]
    assert row.reachable and row.first_arrival_idx == 3


# ----------------------------------------------------------- change points

def _series(values):
    return pd.DataFrame({"Graph": [f"s{i}" for i in range(len(values))],
                         "m": values})


class TestChangePoints:

    @pytest.mark.parametrize("n", [4, 8, 20])
    def test_diff_finds_one_clear_step_at_default_threshold(self, n):
        """A 1 -> 20 step went unnoticed in series of up to 20 points."""
        found = tn.detect_change_points(
            _series([1.0] * n + [20.0] * n), method="diff")
        assert found["index"].tolist() == [n]

    @pytest.mark.parametrize("method", ["diff", "zscore"])
    def test_rounding_error_is_not_a_change(self, method):
        noise = np.array([0.0, 1e-16] + [0.0] * 28)
        linear = np.arange(30) * 0.1
        for values in (0.3 + noise, linear if method == "diff" else noise + 1):
            assert tn.detect_change_points(_series(values), method=method,
                                           threshold=3.0).empty

    def test_infinite_value_does_not_disable_the_column(self):
        values = [3.0] * 15 + [50.0] + [3.0] * 15 + [np.inf]
        found = tn.detect_change_points(_series(values), method="zscore")
        assert found["index"].tolist() == [15]

    def test_pelt_finds_the_step(self):
        pytest.importorskip("ruptures")
        values = [1.0] * 10 + [20.0] * 10
        found = tn.detect_change_points(_series(values), method="pelt",
                                        threshold=1)
        assert found["index"].tolist() == [10]

    def test_pelt_ignores_missing_values(self):
        """One NaN used to produce change points at 5, 10 and 15."""
        pytest.importorskip("ruptures")
        values = [np.nan] + [1.0] * 10 + [20.0] * 10
        found = tn.detect_change_points(_series(values), method="pelt",
                                        threshold=1)
        assert found["index"].tolist() == [11]


# ------------------------------------------------------------- communities

def _heavy_middle(directed=False):
    """A path a-b-c-d whose middle tie is 100 times stronger."""
    g = ig.Graph(n=4, edges=[(0, 1), (1, 2), (2, 3)], directed=directed)
    g.vs["name"] = list("abcd")
    g.es["weight"] = [1.0, 100.0, 1.0]
    return g


class TestCommunityWeights:

    def test_directed_graphs_keep_their_weights(self):
        """Converting to undirected used to discard the weights."""
        tables = [tn.communities_measures([_heavy_middle(directed)],
                                          ["2024-01"], ["louvain"], seed=1)
                  for directed in (False, True)]
        pd.testing.assert_frame_equal(tables[0]["louvain"],
                                      tables[1]["louvain"])

    def test_tracking_uses_weights_only_on_request(self):
        def groups(**kwargs):
            return tn.track_communities([_heavy_middle()], ["2024-01"],
                                        seed=1, **kwargs)["members"].tolist()
        assert groups() == [["a", "b"], ["c", "d"]]
        assert groups(use_weights=True) == [["a", "b", "c", "d"]]


def test_animation_shows_node_names_at_fixed_positions():
    g = ig.Graph.Full(3)
    g.vs["name"] = ["alice", "bob", "carol"]
    # Same people, stored in a different order in the second snapshot.
    h = ig.Graph.Full(3)
    h.vs["name"] = ["carol", "alice", "bob"]
    partitions, _ = _detect_communities([g, h], "louvain", seed=1)
    frames = _create_animation_frames([g, h], partitions, random.Random(1))
    nodes = [frame.data[1] for frame in frames]
    assert "alice" in nodes[0].text[0]
    assert (nodes[0].x[0], nodes[0].y[0]) == (nodes[1].x[1], nodes[1].y[1])


# ------------------------------------------------------------ saving files

class TestOutputFoldersAreCreated:

    def test_vertex_properties(self, tmp_path):
        """The CSV used to be lost when the folder did not exist yet."""
        g = _heavy_middle()
        tn.vertex_properties([g], "a", ["2024-01"], filename="a.csv",
                             save_path=str(tmp_path / "new"),
                             visualisation=False)
        assert (tmp_path / "new" / "a.csv").is_file()

    @pytest.mark.parametrize("function", [
        tn.network_properties, tn.calculate_centralities])
    def test_csv_filename(self, function, tmp_path):
        path = tmp_path / "new" / "out.csv"
        function([_heavy_middle()], ["2024-01"], filename=str(path))
        assert path.is_file()

    def test_community_animation(self, tmp_path):
        path = tmp_path / "new" / "out.html"
        tn.plot_community_evolution([_heavy_middle()], "louvain", str(path))
        assert path.is_file()


# ------------------------------------------------- failures are not hidden

@pytest.mark.parametrize("function, args", [
    (tn.calculate_centralities, ()), (tn.vertex_properties, ("a",))])
def test_failed_measure_is_reported(function, args, monkeypatch):
    def fail(self):
        raise ValueError("did not converge")
    monkeypatch.setattr(ig.Graph, "pagerank", fail)
    with pytest.warns(UserWarning, match="did not converge"):
        table = function([_heavy_middle()], *args, graph_labels=["2024-01"])
    assert table["PageRank"].isna().all()
    assert table["Degree_Centrality"].notna().all()
