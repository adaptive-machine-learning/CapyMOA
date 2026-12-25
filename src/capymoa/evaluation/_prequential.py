from typing import TYPE_CHECKING, Any, overload

from capymoa.base import (
    AnomalyDetector,
    Classifier,
    Clusterer,
    PredictionIntervalLearner,
    Regressor,
)
from capymoa.stream import Stream

if TYPE_CHECKING:
    from capymoa.anomaly.evaluate import AnomalyResults
    from capymoa.classifier.evaluate import ClassifierResults
    from capymoa.cluster.evaluate import ClusterResults
    from capymoa.regressor.evaluate import RegressorResults
    from capymoa.uncertainty.evaluate import UncertaintyResults


@overload
def prequential_evaluation(
    stream: Stream, learner: PredictionIntervalLearner, **kwargs: Any
) -> "UncertaintyResults": ...
@overload
def prequential_evaluation(
    stream: Stream, learner: Classifier, **kwargs: Any
) -> "ClassifierResults": ...
@overload
def prequential_evaluation(
    stream: Stream, learner: Regressor, **kwargs: Any
) -> "RegressorResults": ...
@overload
def prequential_evaluation(
    stream: Stream, learner: AnomalyDetector, **kwargs: Any
) -> "AnomalyResults": ...
@overload
def prequential_evaluation(
    stream: Stream, learner: Clusterer, **kwargs: Any
) -> "ClusterResults": ...
def prequential_evaluation(stream: Stream, learner: Any, **kwargs: Any):
    """Evaluate a learner on a stream, whatever its type.

    Calls the ``evaluate_*`` function of the learner's domain:
    :func:`~capymoa.classifier.evaluate_classifier`,
    :func:`~capymoa.regressor.evaluate_regressor`,
    :func:`~capymoa.uncertainty.evaluate_uncertainty`,
    :func:`~capymoa.anomaly.evaluate_anomaly` or
    :func:`~capymoa.cluster.evaluate_cluster`. Keyword arguments go to that
    function. See it for the parameters and the results.

    All of them test then train the learner, except
    :func:`~capymoa.cluster.evaluate_cluster`, which trains one clusterer and
    saves snapshots of its clusters. To compare many learners of the other
    domains, pass a mapping to the domain function.

    :raises TypeError: If the learner is not a known type.
    """
    if isinstance(learner, PredictionIntervalLearner):
        from capymoa.uncertainty import evaluate_uncertainty

        function = evaluate_uncertainty
    elif isinstance(learner, Classifier):
        from capymoa.classifier import evaluate_classifier

        function = evaluate_classifier
    elif isinstance(learner, Regressor):
        from capymoa.regressor import evaluate_regressor

        function = evaluate_regressor
    elif isinstance(learner, AnomalyDetector):
        from capymoa.anomaly import evaluate_anomaly

        function = evaluate_anomaly
    elif isinstance(learner, Clusterer):
        from capymoa.cluster import evaluate_cluster

        function = evaluate_cluster
    else:
        raise TypeError(f"Cannot evaluate a learner of type {type(learner).__name__}")
    return function(stream, learner, **kwargs)
