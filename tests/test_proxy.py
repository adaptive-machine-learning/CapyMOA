import jpype
import numpy as np
import pytest
from com.yahoo.labs.samoa.instances import (
    Attribute,
    DenseInstance,
    Instances,
    InstancesHeader,
)
from java.util import ArrayList
from moa.classifiers.core.driftdetection import ChangeDetector as JavaChangeDetector
from moa.learners.featureanalysis import (
    FeatureImportanceClassifier as JavaFeatureImportanceClassifier,
)

from capymoa.anomaly import evaluate_anomaly
from capymoa.base import (
    ClusteringResult,
    MOAAnomalyDetector,
    MOAClassifierSSL,
    MOAClusterer,
    MOAPredictionIntervalLearner,
)
from capymoa.cluster import ClusTree
from capymoa.core import LabeledInstance
from capymoa.core.moa.proxy import (
    ProxyJavaAnomalyDetector,
    ProxyJavaClassifier,
    ProxyJavaClassifierSSL,
    ProxyJavaClusterer,
    ProxyJavaDriftDetector,
    ProxyJavaFeatureImportanceClassifier,
    ProxyJavaPredictionIntervalLearner,
)
from capymoa.datasets import ElectricityTiny, FriedTiny
from capymoa.drift.detectors import ADWIN
from capymoa.feature import MOAFeatureImportanceClassifier
from capymoa.ssl import evaluate_ssl
from capymoa.stream import Schema
from capymoa.uncertainty import evaluate_prediction_interval


class _ProxyClusterer(MOAClusterer):
    def implements_micro_clusters(self) -> bool:
        return bool(self.moa_learner.implementsMicroClusterer())

    def implements_macro_clusters(self) -> bool:
        return False


def test_proxy_java_clusterer():
    """The proxy gives the same micro-clusters as the python clusterer."""
    stream = ElectricityTiny()
    proxy = _ProxyClusterer(
        ProxyJavaClusterer({"learner": "capymoa.cluster.ClusTree"}), stream.schema
    )
    clusterer = ClusTree(stream.schema)
    for _ in range(500):
        instance = stream.next_instance()
        proxy.train(instance)
        clusterer.train(instance)

    expected = clusterer.get_micro_clustering_result()
    actual = proxy.get_micro_clustering_result()
    assert len(expected.get_centers()) > 0
    assert actual.get_centers() == expected.get_centers()
    assert actual.get_weights() == expected.get_weights()
    assert actual.get_radii() == expected.get_radii()
    assert str(proxy) == "ClusTree"


@pytest.mark.parametrize("columns", [["x", "y", "class"], ["class", "x", "y"]])
def test_proxy_java_clusterer_gives_the_features_without_the_label(columns):
    schema = Schema.from_custom(
        columns, target="class", categories={"class": ["a", "b"]}
    )
    proxy = ProxyJavaClusterer({"learner": "capymoa.cluster.ClusTree"})
    clusterer = _ProxyClusterer(proxy, schema)
    trained = []
    proxy._py_learner.train = trained.append
    values = {"x": "0.25", "y": "0.75", "class": "b"}
    instance = LabeledInstance.from_csv_row(schema, [values[c] for c in columns])

    clusterer.train(instance)
    assert [list(i.x) for i in trained] == [[0.25, 0.75]]

    # The proxy rejects an instance that still has its label.
    with pytest.raises(AssertionError, match="without the target"):
        proxy.trainOnInstance(instance.java_instance.getData())
    assert len(trained) == 1


@pytest.mark.parametrize("columns", [["x", "y", "class"], ["class", "x", "y"]])
@pytest.mark.parametrize("has_header", [True, False])
def test_proxy_java_clusterer_accepts_rows_without_a_target_header(columns, has_header):
    """MOA can give rows with a header of only the features, or with no header."""
    schema = Schema.from_custom(
        columns, target="class", categories={"class": ["a", "b"]}
    )
    proxy = ProxyJavaClusterer({"learner": "capymoa.cluster.ClusTree"})
    proxy.setModelContext(schema.get_moa_header())
    proxy.prepareForUse()
    trained = []
    proxy._py_learner.train = trained.append
    row = DenseInstance(1.0, jpype.JArray(jpype.JDouble)([0.25, 0.75]))
    if has_header:
        attributes = ArrayList([Attribute("x"), Attribute("y")])
        row.setDataset(InstancesHeader(Instances("features", attributes, 0)))

    proxy.trainOnInstance(row)
    (instance,) = trained
    assert list(instance.x) == [0.25, 0.75]
    assert np.isnan(instance.java_instance.getData().classValue())


def _tensor(values):
    return pytest.importorskip("torch").tensor(values)


@pytest.mark.parametrize(
    "to_center",
    [
        pytest.param(list, id="list"),
        pytest.param(np.array, id="array"),
        pytest.param(lambda v: np.array(v, dtype=object), id="object_array"),
        pytest.param(_tensor, id="tensor", marks=pytest.mark.torch),
    ],
)
def test_proxy_java_clusterer_accepts_any_sequence_as_a_center(to_center):
    proxy = ProxyJavaClusterer({"learner": "capymoa.cluster.ClusTree"})
    proxy.setModelContext(ElectricityTiny().schema.get_moa_header())
    proxy.prepareForUse()
    result = ClusteringResult([to_center([1.0, 2.0])], [3.0], [4.0], [])
    proxy._py_learner.get_micro_clustering_result = lambda: result

    (cluster,) = proxy.getMicroClusteringResult().getClustering()
    assert list(cluster.getCenter()) == [1.0, 2.0]


def test_proxy_java_drift_detector():
    """The proxy detects the same drifts as the python detector."""
    spec = {"learner": "capymoa.drift.detectors.adwin.ADWIN"}
    proxy = jpype.JObject(ProxyJavaDriftDetector(spec), JavaChangeDetector)
    proxy.prepareForUse()
    detector = ADWIN()

    data = [0.0] * 1000 + [1.0] * 1000
    proxy_changes, py_changes = [], []
    for i, x in enumerate(data):
        proxy.input(x)
        detector.add_element(x)
        if proxy.getChange():
            proxy_changes.append(i)
        if detector.detected_change():
            py_changes.append(i)

    assert len(py_changes) > 0
    assert proxy_changes == py_changes
    assert proxy.copy() is not None


def test_proxy_java_anomaly_detector():
    stream = ElectricityTiny()
    proxy = MOAAnomalyDetector(
        stream.schema,
        moa_learner=ProxyJavaAnomalyDetector({"learner": "capymoa.anomaly.Loda"}),
        random_seed=1,
    )
    evaluate_anomaly(stream, proxy, optimise=False)


def test_proxy_java_classifier_ssl():
    stream = ElectricityTiny()
    proxy = MOAClassifierSSL(
        ProxyJavaClassifierSSL({"learner": "capymoa.ssl.SLEADE"}),
        stream.schema,
    )
    evaluate_ssl(stream, proxy, label_probability=0.5, optimise=False)


def test_proxy_java_prediction_interval_learner():
    stream = FriedTiny()
    proxy = MOAPredictionIntervalLearner(
        stream.schema,
        moa_learner=ProxyJavaPredictionIntervalLearner(
            {"learner": "capymoa.uncertainty.MVE"}
        ),
    )
    evaluate_prediction_interval(stream, proxy, optimise=False)
    stream.restart()
    lower, mean, upper = proxy.predict(stream.next_instance())
    assert lower <= mean <= upper


def test_proxy_java_feature_importance_classifier():
    """The proxy gives the same importances as the python classifier."""
    stream = ElectricityTiny()
    spec = {"learner": "capymoa.feature.MOAFeatureImportanceClassifier"}
    proxy = jpype.JObject(
        ProxyJavaFeatureImportanceClassifier(spec), JavaFeatureImportanceClassifier
    )
    proxy.setModelContext(stream.schema.get_moa_header())
    proxy.prepareForUse()
    classifier = MOAFeatureImportanceClassifier(stream.schema)
    for _ in range(500):
        instance = stream.next_instance()
        proxy.trainOnInstance(instance.java_instance)
        classifier.train(instance)

    expected = classifier.get_feature_importances()
    assert sum(expected) > 0
    assert list(proxy.getFeatureImportances(True)) == expected
    assert list(proxy.getTopKFeatures(2, True)) == classifier.get_top_k_features(2)


def _sgd_proxy(schema) -> ProxyJavaClassifier:
    proxy = ProxyJavaClassifier({"learner": "capymoa.classifier.SGDClassifier"})
    proxy.setModelContext(schema.get_moa_header())
    proxy.prepareForUse()
    return proxy


@pytest.mark.parametrize("weight, n_train", [(0.0, 0), (1.0, 1), (3.0, 3)])
def test_proxy_java_classifier_trains_weight_times(weight, n_train):
    """Python learners take no weights, so the proxy repeats training."""
    stream = ElectricityTiny()
    proxy = _sgd_proxy(stream.schema)
    instance = stream.next_instance().java_instance.getData()
    instance.setWeight(weight)
    trained = []
    proxy._py_learner.train = trained.append
    proxy.trainOnInstance(instance)
    assert len(trained) == n_train
