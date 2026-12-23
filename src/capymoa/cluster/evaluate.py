"""Evaluator and result types for clustering.

:func:`~capymoa.cluster.evaluate_cluster` returns a :class:`ClusterResults`. You can
also use :class:`ClusteringEvaluator` in your own training loop.
"""

from copy import deepcopy

from capymoa.base import Clusterer, ClusteringResult
from capymoa.evaluation.results import RunInfo


class ClusterResults(RunInfo):
    """Results of evaluating a clusterer. See :func:`~capymoa.cluster.evaluate_cluster`.

    The snapshots are taken every ``update_interval`` instances, and once more at
    the end if the run does not end on an update. So snapshot ``i`` of both lists
    is taken after ``min((i + 1) * update_interval, instances)`` instances. A
    snapshot has no centers if the clusterer had no clusters yet. A list is empty
    if the clusterer does not implement that kind of clusters.
    """

    #: Macro-cluster snapshots, one per update.
    macro: list[ClusteringResult]
    #: Micro-cluster snapshots, one per update.
    micro: list[ClusteringResult]


class ClusteringEvaluator:
    """
    Abstract clustering evaluator for CapyMOA.
    It is slightly different from the other evaluators because it does not have a moa_evaluator object.
    Clustering evaluation at this point is very simple and only uses the unsupervised metrics.
    """

    def __init__(self, update_interval=1000):
        """
        Only the update_interval is set here.
        :param update_interval: The interval at which the evaluator should update the measurements
        """
        self.instances_seen = 0
        self.update_interval = update_interval
        self.measurements = {name: [] for name in self.metrics_header()}
        self.clusterer_name = None

    def __str__(self):
        return str(self.metrics_dict())

    def get_instances_seen(self):
        return self.instances_seen

    def get_update_interval(self):
        return self.update_interval

    def get_clusterer_name(self):
        return self.clusterer_name

    def update(self, clusterer: Clusterer):
        if self.clusterer_name is None:
            self.clusterer_name = str(clusterer)
        self.instances_seen += 1
        if self.instances_seen % self.update_interval == 0:
            self._update_measurements(clusterer)

    def _update_measurements(self, clusterer: Clusterer):
        # Keep empty snapshots, so that both lists line up with the stream. Copy
        # them, since a clusterer may reuse its result object.
        if clusterer.implements_macro_clusters():
            macro = clusterer.get_clustering_result()
            self.measurements["macro"].append(deepcopy(macro))

        if clusterer.implements_micro_clusters():
            micro = clusterer.get_micro_clustering_result()
            self.measurements["micro"].append(deepcopy(micro))

        # calculate silhouette score
        # TODO: delegate silhouette to moa
        # Check how it is done among different clusterers

    def metrics_header(self):
        performance_names = ["macro", "micro"]
        return performance_names

    def metrics(self):
        # using the static list to keep the order of the metrics
        return [self.measurements[key] for key in self.metrics_header()]

    def get_measurements(self):
        return self.measurements
