Conventions and limits
======================

This page states what the numbers mean, and what the package does not do.

Time and gaps
-------------

**The time step comes from the label format.** ``YYYY-MM`` means monthly,
``YYYY-MM-DD`` daily, ``YYYY-Wnn`` weekly, ``YYYY-Qn`` quarterly and ``YYYY``
yearly. Any larger step between two labels is a gap. The spacing of the data is
deliberately not used: a rule that guesses the step from the spacing can hide
real gaps. So weekly snapshots labelled ``2024-01-01``, ``2024-01-08`` are read
as daily data with a gap at every step, comparisons are all ``NaN``, and a
warning is issued.

**You can set the time step yourself.** Compute the gaps with
:func:`~temporal_networks.detect_temporal_gaps` and pass the result as
``gap_info``, which every analysis function accepts:

.. code-block:: python

   gaps = detect_temporal_gaps(labels, gap_threshold=7)
   sim = snapshot_similarity(graphs, graph_labels=labels, gap_info=gaps)

A gap is a step *larger* than ``gap_threshold``:

=============================  ====================================
Data                           Arguments
=============================  ====================================
Weekly, labelled by date       ``gap_threshold=7``
Business days                  ``gap_threshold=3``
Monthly, labelled by date      ``gap_threshold=1, unit="months"``
Two-week bins (``freq="2W"``)  ``gap_threshold=2``
Census every five years        ``gap_threshold=5``
=============================  ====================================

With ``gap_threshold=3``, a missing Tuesday in business-day data goes
unnoticed, because it is a shorter step than a weekend.

**An empty period and an unobserved period look the same.** A period without
events produces no snapshot, so it is reported as a gap. If you know that a
period was observed and nothing happened, insert an empty graph with its label.

**Seasonal or planned ties are not special.** An edge is present in a snapshot
or it is not; the package has no notion of a tie that is known to be temporary.

Nodes
-----

**Nodes are matched by name.** The ``name`` vertex attribute is used, then
``label``, then the position in the graph. Without names, every snapshot must
store its nodes in the same order.

**Inactive nodes stay in the snapshot.** Snapshots built by
:func:`~temporal_networks.snapshots_from_events` all contain every node that
ever appears. A node without contacts in a period lowers the density and mean
degree, makes ``Is Connected`` false, and forms a community of size 1 (filter
on ``size > 1`` in :func:`~temporal_networks.track_communities`).

Edges
-----

**Weights are mostly ignored.** With ``weight_col``, an edge weight is the sum
of that column over the period. Without it, repeated events give a weight equal
to the number of events. No normalisation is applied. Weights are used, as tie
strength, only by :func:`~temporal_networks.communities_measures` and by
:func:`~temporal_networks.track_communities` with ``use_weights=True``. Degree,
centralities, paths, similarity and burstiness count each edge the same.

**Direction** is kept, except by community detection methods that only work on
undirected graphs (all but Infomap and edge betweenness). There, reciprocal
edges are merged. :func:`~temporal_networks.snapshot_similarity` compares
directed edges, but its ``temporal_correlation`` column ignores direction.
``Is Connected`` means strongly connected for a directed graph.

Time-respecting paths
---------------------

- A path uses at most one edge per snapshot. If several contacts can follow
  each other within one period, use a shorter period.
- Latency is counted in snapshots from the start of the sequence, not in days,
  and not from the moment the path leaves its source.
- With ``cross_gaps=False`` a path stays within one continuous segment. If the
  process continued while you were not observing, the result underestimates what
  could be reached.
- With ``allow_wait=False`` every hop must use the very next snapshot, and nodes
  may be revisited.
- :func:`~temporal_networks.temporal_betweenness` counts *prefix-foremost*
  paths: every node on the path is reached at its earliest possible time.

Statistics on short sequences
-----------------------------

- The burstiness of an edge or node with two events is always ``-1``, because it
  has a single interval. Check ``n_events`` before interpreting it.
- ``method="zscore"`` cannot flag anything at ``threshold=3`` in a segment of
  fewer than 11 snapshots. A warning is issued.
- Louvain, Leiden, label propagation, Infomap and spinglass are random. Pass
  ``seed`` to get the same communities each time.

Missing results
---------------

A measure that fails on one snapshot is reported as ``NaN`` with a
``UserWarning``; the other snapshots are still analysed. Do not silence
warnings in an unattended analysis. To stop at the first problem instead, use
``warnings.simplefilter("error")``.
