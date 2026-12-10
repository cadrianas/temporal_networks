"""
Shared community-detection helper.

Promoted from ``plot_community_evolution`` so that both the visualization
and the lineage-tracking modules detect communities through one consistent
implementation rather than duplicating the algorithm-name mapping and the
directed/undirected and dendrogram-cut handling.
"""

import contextlib
import logging
import random
import warnings

import igraph as ig
from typing import Any, Dict, Iterator, List, Optional, Tuple

from ._gap_utilities import _COMPUTE_ERRORS

logger = logging.getLogger(__name__)

# Map public algorithm names to igraph functions. Names align with
# ``communities_measures`` and ``plot_community_evolution`` ("louvain"), with
# "multilevel" exposed as an alias for the same Louvain/multilevel method.
_ALGORITHM_MAP = {
    "edge_betweenness": ig.Graph.community_edge_betweenness,
    "walktrap": ig.Graph.community_walktrap,
    "fast_greedy": ig.Graph.community_fastgreedy,
    "label_prop": ig.Graph.community_label_propagation,
    "spinglass": ig.Graph.community_spinglass,
    "leiden": ig.Graph.community_leiden,
    "louvain": ig.Graph.community_multilevel,
    "multilevel": ig.Graph.community_multilevel,
    "infomap": ig.Graph.community_infomap,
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


def _detect_communities(graphs: List[ig.Graph],
                        community_algorithm: str,
                        seed: Optional[int] = None) -> Tuple[List[Any], str]:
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

    algo_func = _ALGORITHM_MAP[algo_key]
    algo_kwargs = _ALGORITHM_KWARGS.get(algo_key, {})
    algo_name = community_algorithm.capitalize()

    logger.info("Detecting communities with %s algorithm...", algo_name)

    communities_list: List[Any] = []
    with _seeded_igraph_rng(seed):
        for graph_idx, graph in enumerate(graphs):
            communities_list.append(
                _detect_one(graph, graph_idx, algo_key, algo_func,
                            algo_kwargs))

    return communities_list, algo_name


def _detect_one(graph: ig.Graph, graph_idx: int, algo_key: str,
                algo_func: Any, algo_kwargs: Dict[str, Any]) -> Any:
    """Detect communities on one graph; ``None`` if detection fails."""
    try:
        g = graph.copy()
        # Modularity-based algorithms only operate on undirected graphs.
        if g.is_directed() and algo_key in _UNDIRECTED_ONLY:
            g = g.as_undirected()

        # walktrap, fast_greedy and edge_betweenness return a
        # VertexDendrogram that must be cut into a flat clustering.
        if algo_key in _DENDROGRAM:
            return algo_func(g, **algo_kwargs).as_clustering()
        return algo_func(g, **algo_kwargs)
    except _COMPUTE_ERRORS as e:
        warnings.warn(f"Community detection failed for graph {graph_idx}: "
                      f"{e}; skipping this snapshot")
        return None
