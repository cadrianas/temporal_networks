import os
import tempfile
import unittest
import igraph as ig
from unittest.mock import patch
from temporal_networks.plot_community_evolution import plot_community_evolution

class TestPlotCommunityEvolution(unittest.TestCase):
    def setUp(self):
        # A private folder, so parallel test runs cannot delete each
        # other's file and nothing lands in the repository.
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.output_file = os.path.join(folder.name, "evolution.html")

    def test_plot_community_evolution_success(self):
        # Create a small list of graphs
        graphs = [ig.Graph.Barabasi(n=10, m=2) for _ in range(3)]

        # Test that the function does not raise any exceptions
        try:
            plot_community_evolution(graphs, community_algorithm="louvain", output_file=self.output_file)
        except Exception as e:
            self.fail(f"plot_community_evolution raised Exception unexpectedly: {e}")

        # Test that the output file is created
        self.assertTrue(os.path.exists(self.output_file))

    def test_plot_community_evolution_empty_graphs(self):
        with self.assertRaises(ValueError):
            plot_community_evolution([], community_algorithm="louvain", output_file=self.output_file)

    def test_plot_community_evolution_invalid_algorithm(self):
        graphs = [ig.Graph.Barabasi(n=10, m=2) for _ in range(3)]
        with self.assertRaises(ValueError):
            plot_community_evolution(graphs, community_algorithm="invalid_algo", output_file=self.output_file)

    def test_louvain_on_directed_graphs(self):
        """Regression (bug #2): louvain must be converted to undirected, not crash."""
        graphs = [ig.Graph.Barabasi(n=20, m=2, directed=True) for _ in range(3)]
        plot_community_evolution(graphs, community_algorithm="louvain",
                                 output_file=self.output_file)
        self.assertTrue(os.path.exists(self.output_file))

    def test_edge_betweenness_on_directed_graphs(self):
        """Regression (bug #3): edge_betweenness dendrogram needs as_clustering()."""
        graphs = [ig.Graph.Barabasi(n=20, m=2, directed=True) for _ in range(3)]
        plot_community_evolution(graphs, community_algorithm="edge_betweenness",
                                 output_file=self.output_file)
        self.assertTrue(os.path.exists(self.output_file))

    def test_positions_use_local_rng(self):
        """Fallback node positions must not consume global random state.

        fast_greedy is deterministic (no RNG), so any change to the global
        random state would come from position generation — which now uses
        a local seeded RNG. (Louvain would consume global random via
        igraph's default generator, unrelated to positions.)
        """
        import random
        graphs = [ig.Graph.Ring(n=10) for _ in range(2)]  # no x/y attributes
        random.seed(123)
        state_before = random.getstate()
        plot_community_evolution(graphs, community_algorithm="fast_greedy",
                                 output_file=self.output_file, seed=42)
        self.assertEqual(random.getstate(), state_before)
        self.assertTrue(os.path.exists(self.output_file))

if __name__ == '__main__':
    unittest.main()
