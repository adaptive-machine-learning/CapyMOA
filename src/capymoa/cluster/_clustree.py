from moa.clusterers.clustree import ClusTree as _MOA_ClusTree

from capymoa._utils import build_cli_str_from_mapping_and_locals
from capymoa.base import ClusteringResult, MOAClusterer
from capymoa.stream import Schema

# import numpy as np


class ClusTree(MOAClusterer):
    """
    ClusTree clustering algorithm without Macro-clustering.
    """

    def __init__(
        self,
        schema: Schema,
        horizon: int = 1000,
        max_height: int = 8,
        breadth_first_strategy: bool = False,
    ) -> None:
        """Clustream clusterer.

        :param schema: Describes the stream's structure and types.
        :param horizon: The size of the time window
        :param max_height: The maximum height of the tree
        :param breadth_first_strategy: Whether to use breadth-first strategy
        """

        mapping = {"horizon": "-h", "max_height": "-H", "breadth_first_strategy": "-B"}

        config_str = build_cli_str_from_mapping_and_locals(mapping, locals())
        self.moa_learner = _MOA_ClusTree()
        super().__init__(schema=schema, CLI=config_str, moa_learner=self.moa_learner)

    def implements_micro_clusters(self) -> bool:
        return True

    def implements_macro_clusters(self) -> bool:
        return False

    def get_micro_clustering_result(self) -> ClusteringResult:
        # MOA ages the tree when it reads the clusters, which changes later
        # training. Read a copy, so the learner stays the same.
        clusters = self.moa_learner.copy().getMicroClusteringResult().getClustering()
        return ClusteringResult(
            [list(c.getCenter()[:-1]) for c in clusters],
            [c.getWeight() for c in clusters],
            [c.getRadius() for c in clusters],
            [],
        )

    # def predict(self, X):
    #     clusters = self.get_micro_clustering_result()
    #     min_dist = np.inf
    #     closest_center = None
    #     for center in clusters.get_centers():
    #         if np.linalg.norm(center - X) < min_dist:
    #             min_dist = np.linalg.norm(center - X)
    #             closest_center = center
    #     print(closest_center)
    #     return closest_center
