from types import SimpleNamespace

import numpy as np
import pytest
from moa.clusterers import CobWeb
from moa.clusterers.outliers.MCOD import MCOD

from capymoa.base import MOAClusterer
from capymoa.cluster import (
    Clustream,
    Clustream_with_kmeans,
    ClusTree,
    Denstream_with_dbscan,
)
from capymoa.core import Instance, LabeledInstance
from capymoa.stream import Schema

# The centres of three groups of points. The tests compare the clusters of two runs.
# They do not check that there is one cluster for each group, as k-means can miss one.
BLOB_CENTRES = np.array([[0.2, 0.2], [0.8, 0.2], [0.2, 0.8]])
CLUSTERERS = {
    "Clustream": lambda schema: Clustream(schema),
    "Clustream_with_kmeans": lambda schema: Clustream_with_kmeans(schema, k_option=3),
    "ClusTree": lambda schema: ClusTree(schema),
    "Denstream_with_dbscan": lambda schema: Denstream_with_dbscan(
        schema, epsilon=0.05, init_points=100
    ),
}
all_clusterers = pytest.mark.parametrize("name", CLUSTERERS)


def _schema(columns: list[str]) -> Schema:
    return Schema.from_custom(columns, target="class", categories={"class": ["a", "b"]})


def _points() -> np.ndarray:
    noise = np.random.default_rng(0).normal(0.0, 0.01, (1000, 2))
    return BLOB_CENTRES[np.arange(len(noise)) % len(BLOB_CENTRES)] + noise


def _centres(clusterer: MOAClusterer) -> np.ndarray:
    if clusterer.implements_macro_clusters():
        result = clusterer.get_clustering_result()
    else:
        result = clusterer.get_micro_clustering_result()
    centres = np.array(result.get_centers())
    assert len(centres) > 0
    return centres


@all_clusterers
def test_the_label_does_not_change_the_clusters(name: str):
    schema = _schema(["x", "y", "class"])
    one_label, two_labels, no_label = (CLUSTERERS[name](schema) for _ in range(3))
    for i, point in enumerate(_points()):
        one_label.train(LabeledInstance.from_array(schema, point, 0))
        two_labels.train(LabeledInstance.from_array(schema, point, i % 2))
        no_label.train(Instance.from_array(schema, point))
    np.testing.assert_allclose(_centres(two_labels), _centres(one_label))
    np.testing.assert_allclose(_centres(no_label), _centres(one_label))


@all_clusterers
def test_centres_do_not_depend_on_the_column_of_the_class(name: str):
    centres = []
    for columns in (["x", "y", "class"], ["class", "x", "y"]):
        schema = _schema(columns)
        clusterer = CLUSTERERS[name](schema)
        for x, y in _points():
            values = {"x": str(x), "y": str(y), "class": "b"}
            row = [values[column] for column in columns]
            clusterer.train(LabeledInstance.from_csv_row(schema, row))
        centres.append(_centres(clusterer))
    np.testing.assert_allclose(centres[1], centres[0])


@all_clusterers
def test_centres_have_all_features(name: str):
    schema = _schema(["x", "y", "class"])
    clusterer = CLUSTERERS[name](schema)
    for point in _points():
        clusterer.train(LabeledInstance.from_array(schema, point, 0))
    results = []
    if clusterer.implements_micro_clusters():
        results.append(clusterer.get_micro_clustering_result())
    if clusterer.implements_macro_clusters():
        results.append(clusterer.get_clustering_result())
    assert results
    for result in results:
        centres = result.get_centers()
        assert len(centres) > 0
        assert {len(centre) for centre in centres} == {schema.get_num_attributes()}


@all_clusterers
def test_training_keeps_the_label_of_the_instance(name: str):
    schema = _schema(["x", "y", "class"])
    instance = LabeledInstance.from_array(schema, BLOB_CENTRES[0], 1)
    CLUSTERERS[name](schema).train(instance)
    row = instance.java_instance.getData().toDoubleArray()
    np.testing.assert_array_equal(row, [*BLOB_CENTRES[0], 1])


class _OtherClusterer(MOAClusterer):
    def implements_micro_clusters(self) -> bool:
        return False

    def implements_macro_clusters(self) -> bool:
        return False


def test_a_clusterer_that_keeps_the_label_gets_all_features():
    """MCOD skips the last column itself, so it must get the label."""
    schema = _schema(["x", "y", "class"])
    clusterer = _OtherClusterer(MCOD, schema)
    # Only ``y`` separates the last point from the others.
    for y in [0.2] * 60 + [0.9]:
        clusterer.train(LabeledInstance.from_array(schema, np.array([0.5, y]), 0))
    assert len(clusterer.moa_learner.getOutliersResult()) == 1


@pytest.mark.parametrize("columns", [["x", "y", "class"], ["class", "x", "y"]])
def test_the_header_matches_the_values(columns: list[str]):
    """CobWeb reads the type of each value from the header."""
    schema = _schema(columns)
    clusterer = _OtherClusterer(CobWeb, schema)
    # Large values, so that CobWeb fails if it reads ``x`` as one of the two classes.
    for x, y in 10 * _points()[:100]:
        values = {"x": str(x), "y": str(y), "class": "b"}
        row = [values[column] for column in columns]
        clusterer.train(LabeledInstance.from_csv_row(schema, row))

    seen = []
    clusterer.moa_learner = SimpleNamespace(
        keepClassLabel=lambda: False, trainOnInstance=seen.append
    )
    row = [{"x": "0.25", "y": "0.75", "class": "b"}[column] for column in columns]
    clusterer.train(LabeledInstance.from_csv_row(schema, row))
    (data,) = seen
    assert list(data.toDoubleArray()) == [0.25, 0.75]
    assert [str(data.attribute(i).name()) for i in range(2)] == ["x", "y"]
    # MOA reads a class index after the last value as "no class".
    assert data.classIndex() == data.numAttributes()
