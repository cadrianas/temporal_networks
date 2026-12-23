# Changelog

## Unreleased

### Results that change

If you used 0.1.0, check whether any of these apply to your analysis.

- **Leiden** now optimises modularity. It used igraph's default objective,
  which puts every node in its own community on unweighted graphs.
- **`communities_measures()`** keeps edge weights when a directed graph is
  converted to undirected. They were discarded.
- **`temporal_reachability()` and `temporal_distances()` with
  `allow_wait=False`** missed paths that pass through a node reached more than
  once. The default (`allow_wait=True`) was correct and is unchanged.
- **`detect_change_points(method="pelt")`** returned arbitrary change points
  when a column contained missing values. Missing values are now left out.
- **`detect_change_points(method="diff")`** missed a single clear step in a
  flat series of up to about 20 points at the default threshold.
- **`detect_change_points(method="zscore")`** skipped a whole segment if it
  contained one infinite value (such as the girth of a tree), and could flag
  floating-point rounding error.
- **`compute_edge_dynamics()`** reports percentages as `NaN`, not 0, when the
  previous snapshot has no edges.
- **`snapshots_from_events()`** bins time-zone-aware timestamps by local time.
  They were converted to UTC, which moved events near midnight.

### Input that is now rejected

`snapshots_from_events()` raises a `ValueError` instead of returning wrong
snapshots for:

- numeric time columns (a column of years became a single 1970 snapshot);
- missing endpoints (they created a node called `nan`);
- missing weights (they counted as 0);
- bins shorter than a day.

### Added

- `gap_info` argument for every analysis function, to set the time step
  yourself (for example weekly data labelled by date) instead of having it
  inferred from the label format. `detect_temporal_gaps()` also returns the
  `unit` it used.
- `seed` argument for `communities_measures()` and `track_communities()`.
- `use_weights` argument for `track_communities()` (off by default).
- Warnings when labels are repeated or out of order, when every step is
  detected as a gap, and when a centrality measure fails.
- Python 3.13 and 3.14 support, a "Conventions and limits" documentation page,
  `CITATION.cff` and this changelog.

### Fixed

- Integer labels (`[2019, 2020]`) and node ids that mix integers and floats
  no longer crash.
- Folders for CSV and HTML output are created; before, `vertex_properties()`
  could lose its CSV with only a warning.
- `plot_community_evolution()` shows node names and keeps each node in the same
  position in every frame.
- Printed gap reports are plain ASCII, so they no longer crash Windows
  consoles.
- Plots for nodes with characters such as `/` in their name are saved.

### Removed

- The `benchmarks/` scripts, most of which only timed simulated errors.
- Support for Python 3.9 and 3.10, which have reached end of life.

## 0.1.0 (2026-10-28)

First release on PyPI.
