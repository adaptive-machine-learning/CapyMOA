import pytest

from capymoa.base import Clusterer, ClusteringResult
from capymoa.classifier import NaiveBayes
from capymoa.cluster import (
    Clustream,
    Clustream_with_kmeans,
    ClusTree,
    Denstream_with_dbscan,
    evaluate_cluster,
)
from capymoa.cluster.evaluate import ClusteringEvaluator
from capymoa.evaluation import prequential_evaluation
from capymoa.stream.drift import AbruptDrift, DriftStream, RecurrentConceptDriftStream
from capymoa.stream.generator import RandomRBFGeneratorDrift


def _stream():
    return RandomRBFGeneratorDrift(number_of_attributes=2)


def _values(result: ClusteringResult):
    return result.get_centers(), result.get_weights(), result.get_radii()


class _CountingClusterer(Clusterer):
    """Has one cluster, centered on the number of instances seen.

    Micro-clusters reuse one result object. There are no macro-clusters after
    ``no_macro_at`` instances.
    """

    def __init__(self, schema, no_macro_at=()):
        super().__init__(schema)
        self.no_macro_at = no_macro_at
        self.seen = 0
        self.micro = ClusteringResult([[0]], [1.0], [1.0], [])

    def __str__(self):
        return "CountingClusterer"

    def train(self, instance):
        self.seen += 1
        self.micro.get_centers()[0][0] = self.seen

    def implements_micro_clusters(self):
        return True

    def implements_macro_clusters(self):
        return True

    def get_micro_clustering_result(self):
        return self.micro

    def get_clustering_result(self):
        if self.seen in self.no_macro_at:
            return ClusteringResult([], [], [], [])
        return ClusteringResult([[self.seen]], [1.0], [1.0], [])

    def _unused(self):
        raise NotImplementedError

    _get_micro_clusters_centers = _unused
    _get_micro_clusters_radii = _unused
    _get_micro_clusters_weights = _unused
    _get_clusters_centers = _unused
    _get_clusters_radii = _unused
    _get_clusters_weights = _unused


def test_evaluate_cluster_keeps_warm_up_and_last_partial_interval():
    stream = _stream()
    clusterer = Clustream(schema=stream.get_schema())
    results = evaluate_cluster(
        stream, clusterer, max_instances=250, update_interval=100
    )
    assert results["instances"] == 250
    assert {"learner", "stream", "instances", "macro", "micro"} <= set(results)
    # Snapshots at 100, 200 and 250. Clustream has no clusters at 100 instances.
    assert [len(r.get_centers()) for r in results["micro"]] == [0, 100, 100]
    # Clustream does not implement macro clusters, so the list is empty
    assert results["macro"] == []


def test_evaluate_cluster_no_extra_snapshot_on_full_interval():
    stream = _stream()
    clusterer = _CountingClusterer(stream.get_schema())
    results = evaluate_cluster(stream, clusterer, max_instances=4, update_interval=2)
    assert [r.get_centers() for r in results["micro"]] == [[[2]], [[4]]]


def test_evaluate_cluster_snapshots_are_independent_and_aligned():
    stream = _stream()
    clusterer = _CountingClusterer(stream.get_schema(), no_macro_at=(4,))
    results = evaluate_cluster(stream, clusterer, max_instances=5, update_interval=2)
    clusterer.train(stream.next_instance())
    # The clusterer changes its result in place. The snapshots must not change.
    assert [r.get_centers() for r in results["micro"]] == [[[2]], [[4]], [[5]]]
    # The empty update in the middle keeps its place.
    assert [r.get_centers() for r in results["macro"]] == [[[2]], [], [[5]]]


@pytest.mark.parametrize(
    "make",
    [
        lambda schema: ClusTree(schema, horizon=100),
        lambda schema: Clustream(schema),
        lambda schema: Clustream_with_kmeans(schema, k_option=3),
        lambda schema: Denstream_with_dbscan(schema),
    ],
    ids=["ClusTree", "Clustream", "Clustream_with_kmeans", "Denstream_with_dbscan"],
)
def test_update_interval_does_not_change_training(make):
    def final_clusters(update_interval):
        stream = _stream()
        clusterer = make(stream.get_schema())
        results = evaluate_cluster(
            stream, clusterer, max_instances=1000, update_interval=update_interval
        )
        return _values(results["micro"][-1])

    expected = final_clusters(1000)
    assert len(expected[0]) > 0
    assert final_clusters(50) == expected


def test_evaluate_cluster_rejects_bad_interval():
    stream = _stream()
    clusterer = Clustream(schema=stream.get_schema())
    with pytest.raises(ValueError):
        evaluate_cluster(stream, clusterer, update_interval=0)


def test_evaluate_cluster_macro_snapshots():
    stream = _stream()
    clusterer = Clustream_with_kmeans(schema=stream.get_schema(), k_option=3)
    assert clusterer.implements_macro_clusters()
    results = evaluate_cluster(
        stream, clusterer, max_instances=300, update_interval=100
    )
    assert results["instances"] == 300
    assert len(results["macro"]) == len(results["micro"]) == 3
    assert len(results["macro"][-1].get_centers()) == 3


def test_clusterer_evaluator_records_snapshots():
    stream = _stream()
    clusterer = _CountingClusterer(stream.get_schema())
    evaluator = ClusteringEvaluator(update_interval=10)
    for _ in range(25):
        clusterer.train(stream.next_instance())
        evaluator.update(clusterer)
    assert evaluator.get_instances_seen() == 25
    micro = evaluator.get_measurements()["micro"]
    assert [r.get_centers() for r in micro] == [[[10]], [[20]]]


def test_prequential_dispatches_clusterer():
    stream = _stream()
    clusterer = Clustream(schema=stream.get_schema())
    assert isinstance(clusterer, Clusterer)
    results = prequential_evaluation(
        stream, clusterer, max_instances=100, update_interval=50
    )
    assert results["instances"] == 100
    assert "micro" in results


@pytest.mark.parametrize(
    "make_stream, keys",
    [
        (
            lambda: DriftStream(stream=[_stream(), AbruptDrift(25), _stream()]),
            {"drifts", "drift_widths"},
        ),
        (
            lambda: RecurrentConceptDriftStream(
                concept_list=[_stream(), _stream()],
                max_recurrences_per_concept=1,
                transition_type_template=AbruptDrift(position=25),
                concept_name_list=["a", "b"],
            ),
            {"drifts", "drift_widths", "concepts"},
        ),
    ],
    ids=["drift", "recurrent"],
)
def test_evaluate_cluster_reports_drifts_like_other_domains(make_stream, keys):
    stream = make_stream()
    schema = stream.get_schema()
    expected = prequential_evaluation(stream, NaiveBayes(schema), max_instances=50)
    results = prequential_evaluation(stream, ClusTree(schema), max_instances=50)
    assert keys <= set(results)
    assert {k: results[k] for k in keys} == {k: expected[k] for k in keys}
    assert results["drifts"] == [25]
