"""
Shared community-detection helper.

Promoted from ``plot_community_evolution`` so that both the visualization
and the lineage-tracking modules detect communities through one consistent
implementation rather than duplicating the algorithm-name mapping and the
directed/undirected, edge-weight and dendrogram-cut handling.
"""

import contextlib
import logging
import random
import warnings

import igraph as ig
from typing import Any, Dict, Iterator, List, Optional, Tuple

from ._gap_utilities import _COMPUTE_ERRORS

logger = logging.getLogger(__name__)

# Map public algorithm names to igraph.Graph method names. Names align with
# ``communities_measures`` and ``plot_community_evolution`` ("louvain"), with
# "multilevel" exposed as an alias for the same Louvain/multilevel method.
_ALGORITHM_MAP = {
    "edge_betweenness": "community_edge_betweenness",
    "walktrap": "community_walktrap",
    "fast_greedy": "community_fastgreedy",
    "label_prop": "community_label_propagation",
    "spinglass": "community_spinglass",
    "leiden": "community_leiden",
    "louvain": "community_multilevel",
    "multilevel": "community_multilevel",
    "infomap": "community_infomap",
}

# Extra keyword arguments per algorithm. igraph's ``community_leiden``
# defaults to the CPM objective with ``resolution=1``, which on an
# unweighted graph puts every vertex in its own community. Modularity is
# what the Leiden method is normally used (and cited) for, and it matches
# Louvain's objective, so it is the package default.
_ALGORITHM_KWARGS: Dict[str, Dict[str, Any]] = {
    "leiden": {"objective_function": "modularity"},
}


@contextlib.contextmanager
def _seeded_igraph_rng(seed: Optional[int]) -> Iterator[None]:
    """
    Temporarily seed igraph's random number generator.

    igraph's stochastic community algorithms (Louvain, Leiden, label
    propagation, Infomap, spinglass) draw from a process-wide generator.
    With ``seed=None`` this is a no-op. Otherwise a ``random.Random(seed)``
    is installed for the duration of the block and igraph's default
    generator (the :mod:`random` module) is restored afterwards. igraph
    offers no way to read the current generator, so a custom generator
    installed by the caller is not preserved.
    """
    if seed is None:
        yield
        return
    ig.set_random_number_generator(random.Random(seed))
    try:
        yield
    finally:
        ig.set_random_number_generator(random)


# Algorithms that only operate on undirected graphs.
_UNDIRECTED_ONLY = {
    "walktrap", "fast_greedy", "label_prop", "spinglass",
    "louvain", "multilevel", "leiden",
}

# Algorithms whose result is a dendrogram that must be cut into a clustering.
_DENDROGRAM = {"walktrap", "fast_greedy", "edge_betweenness"}


# Keyword under which each algorithm takes edge weights as tie strengths.
# ``edge_betweenness`` is absent on purpose: igraph reads its weights as
# distances, so passing strengths would treat strong ties as long ones.
_WEIGHT_KEYWORD = {
    "walktrap": "weights", "fast_greedy": "weights",
    "label_prop": "weights", "spinglass": "weights", "leiden": "weights",
    "louvain": "weights", "multilevel": "weights",
    "infomap": "edge_weights",
}


def _partition_graph(graph: ig.Graph, algo_key: str,
                     use_weights: bool) -> Any:
    """
    Run one community detection algorithm on one graph.

    The graph is copied and made undirected if the algorithm needs it. With
    ``use_weights=True`` parallel edges are also merged (adding up their
    weights) and the ``weight`` edge attribute, if present, is used as tie
    strength by every algorithm except ``edge_betweenness``. Errors raised
    by igraph propagate to the caller.
    """
    g = graph.copy()
    if g.is_directed() and algo_key in _UNDIRECTED_ONLY:
        # Without combine_edges igraph drops all edge attributes here.
        g = g.as_undirected(combine_edges=dict(weight="sum"))

    kwargs = dict(_ALGORITHM_KWARGS.get(algo_key, {}))
    if use_weights:
        g.simplify(multiple=True, loops=True,
                   combine_edges=dict(weight="sum"))
        if algo_key in _WEIGHT_KEYWORD and "weight" in g.es.attributes():
            kwargs[_WEIGHT_KEYWORD[algo_key]] = g.es["weight"]

    result = getattr(g, _ALGORITHM_MAP[algo_key])(**kwargs)
    # Dendrograms must be cut into a flat clustering.
    return result.as_clustering() if algo_key in _DENDROGRAM else result


def _detect_communities(graphs: List[ig.Graph],
                        community_algorithm: str,
                        seed: Optional[int] = None,
                        use_weights: bool = False
                        ) -> Tuple[List[Any], str]:
    """
    Detect communities for each graph using the chosen algorithm.

    Parameters
    ----------
    graphs : list of igraph.Graph
        Graphs on which to run community detection.
    community_algorithm : str
        Name of the community detection algorithm to apply. One of
        ``edge_betweenness``, ``walktrap``, ``fast_greedy``, ``label_prop``,
        ``spinglass``, ``leiden``, ``louvain`` / ``multilevel``, ``infomap``.
    seed : int, optional
        Seed for igraph's random number generator during detection, making
        stochastic algorithms reproducible (see ``_seeded_igraph_rng``).
    use_weights : bool, optional
        Whether to use the ``weight`` edge attribute (default False).

    Returns
    -------
    tuple of (list, str)
        The per-graph partitions (``None`` where detection failed) and the
        capitalized algorithm name.
    """
    algo_key = community_algorithm.lower()
    if algo_key not in _ALGORITHM_MAP:
        raise ValueError(f"Unknown algorithm: {community_algorithm}. "
                         f"Must be one of: {list(_ALGORITHM_MAP.keys())}")

    algo_name = community_algorithm.capitalize()

    logger.info("Detecting communities with %s algorithm...", algo_name)

    communities_list: List[Any] = []
    with _seeded_igraph_rng(seed):
        for graph_idx, graph in enumerate(graphs):
            communities_list.append(
                _detect_one(graph, graph_idx, algo_key, use_weights))

    return communities_list, algo_name


def _detect_one(graph: ig.Graph, graph_idx: int, algo_key: str,
                use_weights: bool) -> Any:
    """Detect communities on one graph; ``None`` if detection fails."""
    try:
        return _partition_graph(graph, algo_key, use_weights)
    except _COMPUTE_ERRORS as e:
        warnings.warn(f"Community detection failed for graph {graph_idx}: "
                      f"{e}; skipping this snapshot")
        return None
