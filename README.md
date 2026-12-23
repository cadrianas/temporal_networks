# temporal_networks

[![PyPI version](https://badge.fury.io/py/temporal-networks.svg)](https://pypi.org/project/temporal-networks/)
[![CI](https://github.com/cadrianas/temporal_networks/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/cadrianas/temporal_networks/actions/workflows/tests.yml?query=branch%3Amain)
[![Documentation Status](https://readthedocs.org/projects/temporal-networks/badge/?version=latest)](https://temporal-networks.readthedocs.io)
[![Python 3.11–3.14](https://img.shields.io/badge/python-3.11%20%7C%203.12%20%7C%203.13%20%7C%203.14-blue.svg)](https://github.com/cadrianas/temporal_networks/blob/main/pyproject.toml)
[![License: GPL v3](https://img.shields.io/badge/License-GPLv3-blue.svg)](https://www.gnu.org/licenses/gpl-3.0)

A Python package for analyzing temporal network evolution with automatic
gap detection.

`temporal_networks` is designed for researchers who need to understand how
network structure and properties change over time. Unlike general-purpose
graph libraries such as [`networkx`](https://networkx.org/) or
[`igraph`](https://igraph.org/), it treats the temporal dimension as a
first-class feature: it can ingest raw event streams directly into snapshots,
measure how much structure persists between time steps, and characterise
whether activations are bursty or regular — all with native support for
irregular time series and missing data periods.

Compared to other temporal network packages such as
[`teneto`](https://teneto.readthedocs.io/) and
[`dynetx`](https://dynetx.readthedocs.io/), `temporal_networks` focuses
specifically on gap-aware analysis and visualization, automatically
detecting and correctly representing seasonal closures, maintenance windows,
or crisis-driven interruptions rather than drawing misleading continuous
lines across missing periods.

See the full documentation at
[temporal-networks.readthedocs.io](https://temporal-networks.readthedocs.io).

## Installation

```bash
pip install temporal_networks
```

Or install from source:

```bash
git clone https://github.com/cadrianas/temporal_networks
cd temporal_networks
pip install -e .
```

## Quick Start

The example below goes from a raw event table to three kinds of temporal
analysis in under 20 lines. The gap in May is detected automatically — no
special configuration needed.

```python
import random
import pandas as pd
import igraph as ig
from temporal_networks import (
    snapshots_from_events,
    snapshot_similarity,
    burstiness_coefficient,
)

# --- 1. Build snapshots from a raw event stream ---
events = pd.DataFrame({
    "time":   ["2024-01","2024-01","2024-02","2024-03",
               "2024-03","2024-04","2024-06","2024-06"],
    "source": ["A","B","A","B","A","A","B","A"],
    "target": ["B","C","C","C","C","B","C","C"],
})
# 2024-05 is absent from the data — gap is inferred automatically
graphs, labels = snapshots_from_events(
    events, time_col="time", source_col="source", target_col="target"
)
print(f"Snapshots: {labels}")
# ['2024-01', '2024-02', '2024-03', '2024-04', '2024-06']

# --- 2. How similar are consecutive snapshots? ---
sim = snapshot_similarity(graphs, graph_labels=labels, report_gaps=False)
print(sim[["Graph", "jaccard", "edge_persistence"]])
#      Graph  jaccard  edge_persistence
# 0  2024-02      0.0               0.0
# 1  2024-03      0.5               1.0
# 2  2024-04      0.0               0.0
# 3  2024-06      NaN               NaN   <- gap, not compared

# --- 3. Are edges bursty or regular? ---
bdf = burstiness_coefficient(
    graphs, graph_labels=labels, report_gaps=False
)
print(bdf[["entity", "n_events", "burstiness"]])
# Burstiness B: -1 = perfectly regular, 0 = Poisson-like, +1 = bursty
```

No files are written unless you pass `save_path` or `filename` (the one
exception is `plot_community_evolution()`, which always writes its HTML file).

## What's in the package

### Data ingestion

| Function | Description |
|---|---|
| `snapshots_from_events()` | Build igraph snapshots from a long-form event DataFrame |
| `snapshots_from_edgelist()` | Load a timestamped CSV edge list into snapshots |

### Snapshot-level analysis

| Function | Description |
|---|---|
| `network_properties()` | Structural metrics (density, diameter, clustering, …) per snapshot |
| `calculate_centralities()` | 10 node centrality measures tracked over time |
| `communities_measures()` | 7 community detection algorithms with evolution tracking |
| `vertex_properties()` | Single-node property trajectory |
| `compute_edge_dynamics()` | Formation and dissolution counts between consecutive snapshots |
| `edge_formation()` / `edge_dissolution()` | Edges gained or lost per step, with optional plot |

### Temporal structure

| Function | Description |
|---|---|
| `snapshot_similarity()` | Jaccard, edge/node persistence, topological overlap between pairs |
| `temporal_correlation_coefficient()` | Sequence-level average topological correlation |
| `inter_event_times()` | Inter-event intervals (in inferred time units) per edge or node |
| `burstiness_coefficient()` | Goh–Barabási B ∈ [−1, 1] per edge or node |

### Time-respecting paths

Paths may use at most one edge per snapshot and, by default, cannot cross a
detected gap (`cross_gaps=False`).

| Function | Description |
|---|---|
| `temporal_reachability()` | Which node pairs are reachable, and the first arrival |
| `temporal_distances()` | Time-respecting latency (in snapshot steps) for every pair |
| `temporal_closeness()` | Harmonic temporal closeness per node |
| `temporal_efficiency()` | Global temporal efficiency of the sequence |
| `temporal_betweenness()` | Per-node betweenness over time-respecting paths |

### Change points and communities over time

| Function | Description |
|---|---|
| `detect_change_points()` | Change points in metric time series (`zscore`, `diff`, or `pelt` via `ruptures`); pass `gap_info` to keep each continuous segment separate |
| `flag_anomalous_snapshots()` | Structurally anomalous snapshots in a graph sequence |
| `track_communities()` | Match communities across snapshots; label birth, death, merge and split |

### Utilities

| Function | Description |
|---|---|
| `detect_temporal_gaps()` | Standalone gap analysis and reporting |

### Plotting

| Function | Description |
|---|---|
| `plot_edge_dynamics()` | Gap-aware line plot of edge formation or dissolution |
| `plot_community_lineage()` | Timeline of community lineages across snapshots |
| `plot_community_evolution()` | Interactive Plotly animation of communities per snapshot |

See the [API reference](https://temporal-networks.readthedocs.io/en/latest/api.html) for
full parameter documentation.

## Gap handling

All analysis functions accept a `graph_labels` list of date strings
(`"YYYY-MM"`, `"YYYY-MM-DD"`, `"YYYY-W##"`, `"YYYY-Q#"`, or `"YYYY"`).
The package infers the natural cadence from the label format and flags any
skipped period as a gap. Gap-straddling results are reported as `NaN` rather
than computed across missing data, and plots break the line at each gap so
no false continuity is implied.

The cadence comes from the label *format*, not from the spacing of your data:
weekly snapshots labelled `2024-01-01`, `2024-01-08`, … are read as daily data
with a gap at every step (a warning says so). To set the time step yourself,
pass `gap_info` to any analysis function:

```python
gaps = detect_temporal_gaps(labels, gap_threshold=7)
snapshot_similarity(graphs, graph_labels=labels, gap_info=gaps)
```

## Limits to keep in mind

- **Edge weights** are used only by `communities_measures()` and, with
  `use_weights=True`, `track_communities()`. Every other measure counts each
  edge the same.
- **Inactive nodes stay in the snapshot.** Ingested snapshots share one vertex
  set, so nodes without contacts in a period lower the density, make the
  snapshot disconnected, and count as communities of size 1.
- **An empty period and an unobserved period look the same** in an event
  table: both are reported as gaps.
- **Burstiness needs several events.** An edge seen only twice has one interval
  and always gets B = −1.

[Conventions and limits](https://temporal-networks.readthedocs.io/en/latest/conventions.html)
explains these and the exact path definitions.

## Tutorials

Two domain walkthroughs show the package on a complete dataset:

- [Face-to-face contacts in a school](https://github.com/cadrianas/temporal_networks/blob/main/examples/example_social_contacts.py)
  ([docs](https://temporal-networks.readthedocs.io/en/latest/social_contacts.html))
  — a proximity study with an unobserved holiday break: ingestion from a
  contact log, community tracking across the break, and burstiness of ties
- [Agent-based epidemic modelling](https://github.com/cadrianas/temporal_networks/blob/main/examples/example_epidemic_abm.py)
  ([docs](https://temporal-networks.readthedocs.io/en/latest/epidemic_abm.html))
  — contact data from an SIR agent-based model whose tracing programme is
  suspended for fifteen days: change-point detection around an
  intervention, and time-respecting paths that do not assume the
  unobserved period away

Reference walkthroughs covering the API surface:

- [Full integration walkthrough](https://github.com/cadrianas/temporal_networks/blob/main/examples/example_full_integration.py) —
  one non-trivial temporal network (two communities, a broker snapshot, an
  anomaly, and a gap) threaded through **every** public function, with
  asserted invariants
- [New features walkthrough](https://github.com/cadrianas/temporal_networks/blob/main/examples/example_specs_01_02_03.py) —
  ingestion, snapshot stability, and burstiness on a named-node sequence
  with a deliberate gap
- [Synthetic data walkthrough](https://github.com/cadrianas/temporal_networks/blob/main/examples/example_1_synthetic.py) —
  gap-aware analysis comparing continuous and seasonal datasets

## Reproducibility

The example scripts are in the repository, not in the PyPI package, so clone
it first. To reproduce the synthetic results and gap-aware visualizations:

```bash
git clone https://github.com/cadrianas/temporal_networks
cd temporal_networks
pip install -e .
python examples/example_social_contacts.py
python examples/example_epidemic_abm.py
python examples/example_full_integration.py
python examples/example_specs_01_02_03.py
python examples/example_1_synthetic.py
```

`example_social_contacts.py` and `example_epidemic_abm.py` are seeded and
self-checking: each asserts the substantive claims made in its
documentation page (that the pair straddling the break is `NaN`, that the
reshuffled students are detected in their new class, that an intervention
is flagged as a change point while the resumption of data collection is
not, and that allowing paths to cross a gap strictly increases
reachability).

Every example is executed by the test suite (`tests/test_examples.py`), so
a change that breaks one of these walkthroughs fails CI rather than going
unnoticed. The two domain walkthroughs are additionally checked for
reproducibility: each is run twice and its output compared, which is what
keeps the numbers quoted in the documentation honest.

`example_full_integration.py` runs every public function on one shared
synthetic dataset and asserts hand-checkable invariants (the gap pair is
`NaN`, the known broker has the highest temporal betweenness, the injected
anomaly is flagged). `example_specs_01_02_03.py` exercises the ingestion,
stability, and
burstiness modules on a small reproducible dataset and prints all results
to stdout. `example_1_synthetic.py` runs the full suite of analyses on
hub-and-spoke networks and saves comparative visualizations to `plots/`.

## Citation

If you use `temporal_networks` in your research, please cite:

```bibtex
@software{ciupeanu_arino_temporal_networks,
  author    = {Ciupeanu, Adriana-Stefania and Arino, Julien},
  title     = {temporal\_networks: A Python package for analyzing
               temporal network evolution with automatic gap detection},
  year      = {2026},
  publisher = {GitHub},
  url       = {https://github.com/cadrianas/temporal_networks},
  note      = {Version 0.1.0}
}
```

## Contributing

Contributions are welcome. See [CONTRIBUTING.md](https://github.com/cadrianas/temporal_networks/blob/main/CONTRIBUTING.md) for
instructions on setting up a development environment and running the test
suite locally. Everyone taking part is expected to follow the
[Code of Conduct](https://github.com/cadrianas/temporal_networks/blob/main/CODE_OF_CONDUCT.md).
Changes are listed in the
[changelog](https://github.com/cadrianas/temporal_networks/blob/main/CHANGELOG.md).

The test suite covers 90% of the package's statements; CI fails if coverage
drops below 80%.

## License

GPL-3.0. See [LICENSE](https://github.com/cadrianas/temporal_networks/blob/main/LICENSE) for details.
