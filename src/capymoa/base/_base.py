from abc import ABC, abstractmethod
from collections.abc import Mapping
from typing import Any, overload

import jpype
from com.yahoo.labs.samoa.instances import Instances, InstancesHeader
from java.util import ArrayList
from jpype import _jpype
from moa.core import Utils

from capymoa.base._learner_params import LearnerParamsMixin
from capymoa.base._regressor import MOARegressor, Regressor
from capymoa.base._seed import _SeededMixin
from capymoa.core import Instance, LabelIndex
from capymoa.core.moa._options import set_moa_options
from capymoa.stream._stream import Schema

##############################################################
######################### REGRESSORS #########################
##############################################################


### Prediction Interval Learner ###
class PredictionIntervalLearner(Regressor):
    def __init__(self, schema=None, random_seed: int | None = None):
        super().__init__(schema=schema, random_seed=random_seed)

    @abstractmethod
    def train(self, instance):
        pass

    @abstractmethod
    def predict(self, instance):
        pass


class MOAPredictionIntervalLearner(MOARegressor, PredictionIntervalLearner):
    def train(self, instance):
        self.moa_learner.trainOnInstance(instance.java_instance)

    def predict(self, instance):
        prediction_PI = self.moa_learner.getVotesForInstance(instance.java_instance)
        if len(prediction_PI) != 3:
            return [0.0, 0.0, 0.0]
        # A plain list, not a Java array, so results can be pickled.
        return [float(v) for v in prediction_PI]


class AnomalyDetector(_SeededMixin, LearnerParamsMixin, ABC):
    """Abstract base class for anomaly detectors."""

    def __init__(self, schema: Schema, random_seed: int | None = None):
        self._init_seed(random_seed)
        self.schema = schema
        if self.schema is None:
            raise ValueError("Schema must be initialised")

    def __str__(self):
        return str(self.__class__.__name__)

    @abstractmethod
    def train(self, instance: Instance):
        pass

    @abstractmethod
    def predict(self, instance: Instance) -> LabelIndex:
        """Return the predicted label for the instance."""

    @abstractmethod
    def score_instance(self, instance: Instance) -> float:
        """Returns the anomaly score for the instance.

        A high score is indicative of an anomaly.

        :param instance: The instance for which the anomaly score is calculated.
        :return: The anomaly score for the instance.
        """


class MOAAnomalyDetector(AnomalyDetector):
    @overload
    def __init__(
        self,
        schema=None,
        CLI: str | None = None,
        random_seed=None,
        moa_learner=None,
    ): ...

    @overload
    def __init__(
        self,
        schema=None,
        CLI: None = None,
        random_seed=None,
        moa_learner=None,
        *,
        options: Mapping[str, Any],
    ): ...

    def __init__(
        self,
        schema=None,
        CLI=None,
        random_seed=None,
        moa_learner=None,
        options: Mapping[str, Any] | None = None,
    ):
        """
        :param options: MOA option names mapped to values. Use instead of CLI for values
            with no CLI string, such as Java objects.
        """
        super().__init__(schema=schema, random_seed=random_seed)
        self.CLI = CLI
        self.moa_learner = moa_learner

        self.moa_learner.setRandomSeed(self.random_seed)

        if self.schema is not None:
            self.moa_learner.setModelContext(self.schema.get_moa_header())

        set_moa_options(self.moa_learner, self.CLI, options)

        self.moa_learner.prepareForUse()
        self.moa_learner.resetLearning()
        self.moa_learner.setModelContext(self.schema.get_moa_header())

    def __str__(self):
        if isinstance(self.moa_learner, jpype.JObject):
            full_name = str(self.moa_learner.getClass().getCanonicalName())
            return full_name.rsplit(".", 1)[1] if "." in full_name else full_name
        return str(self.moa_learner)

    def cli_help(self):
        return self.moa_learner.getOptions().getHelpString()

    def train(self, instance):
        self.moa_learner.trainOnInstance(instance.java_instance)

    def predict(self, instance):
        return Utils.maxIndex(
            self.moa_learner.getVotesForInstance(instance.java_instance)
        )

    def score_instance(self, instance):
        # Get the anomaly score from the MOA learner
        # We assume that the MOA learner has a method getAnomalyScore
        # We convert it to float for consistency

        s = self.moa_learner.getAnomalyScore(instance.java_instance.getData())
        return float(s)


##############################################################
######################### Clustering #########################
##############################################################
class ClusteringResult:
    """Abstract clustering result class that has the structure of clusters: centers, weights, radii, and ids.

    IDs might not be available for most MOA implementations."""

    def __init__(self, centers, weights, radii, ids):
        self._centers = centers
        self._weights = weights
        self._radii = radii
        self._ids = ids

    def get_centers(self):
        return self._centers

    def get_weights(self):
        return self._weights

    def get_radii(self):
        return self._radii

    def get_ids(self):
        return self._ids

    def __str__(self) -> str:
        return f"Centers: {self._centers}, Weights: {self._weights}, Radii: {self._radii}, IDs: {self._ids}"


class Clusterer(_SeededMixin, LearnerParamsMixin, ABC):
    def __init__(self, schema: Schema, random_seed: int | None = None):
        self._init_seed(random_seed)
        self.schema = schema
        if self.schema is None:
            raise ValueError("Schema must be initialised")

    @abstractmethod
    def __str__(self):
        pass

    @abstractmethod
    def train(self, instance: Instance):
        pass

    @abstractmethod
    def implements_micro_clusters(self) -> bool:
        pass

    @abstractmethod
    def implements_macro_clusters(self) -> bool:
        pass

    @abstractmethod
    def _get_micro_clusters_centers(self):
        pass

    @abstractmethod
    def _get_micro_clusters_radii(self):
        pass

    @abstractmethod
    def _get_micro_clusters_weights(self):
        pass

    @abstractmethod
    def _get_clusters_centers(self):
        pass

    @abstractmethod
    def _get_clusters_radii(self):
        pass

    @abstractmethod
    def _get_clusters_weights(self):
        pass

    @abstractmethod
    def get_clustering_result(self):
        pass

    @abstractmethod
    def get_micro_clustering_result(self):
        pass

    # @abstractmethod
    # def predict(self, instance: Instance) -> Optional[LabelIndex]:
    #     pass

    # @abstractmethod
    # def predict_proba(self, instance: Instance) -> LabelProbabilities:
    #     pass


class MOAClusterer(Clusterer):
    """
    A wrapper class for using MOA (Massive Online Analysis) clusterers in CapyMOA.

    Attributes:
    - schema: The schema representing the instances. Defaults to None.
    - CLI: The command-line interface (CLI) configuration for the MOA learner.
    - moa_learner: The MOA learner object or class identifier.

    Note: none of the wrapped MOA clusterers consume a random seed, so no
    ``random_seed`` is accepted.
    """

    @overload
    def __init__(
        self,
        moa_learner,
        schema=None,
        CLI: str | None = None,
    ): ...

    @overload
    def __init__(
        self,
        moa_learner,
        schema=None,
        CLI: None = None,
        *,
        options: Mapping[str, Any],
    ): ...

    def __init__(
        self,
        moa_learner,
        schema=None,
        CLI=None,
        options: Mapping[str, Any] | None = None,
    ):
        """
        :param options: MOA option names mapped to values. Use instead of CLI for values
            with no CLI string, such as Java objects.
        """
        super().__init__(schema=schema)
        self.CLI = CLI
        # If moa_learner is a class identifier instead of an object
        if isinstance(moa_learner, type):
            if isinstance(moa_learner, _jpype._JClass):
                moa_learner = moa_learner()
            else:  # this is not a Java object, thus it certainly isn't a MOA learner
                raise TypeError("Invalid MOA clusterer provided.")
        self.moa_learner = moa_learner

        if self.schema is not None:
            self.moa_learner.setModelContext(self.schema.get_moa_header())

        set_moa_options(self.moa_learner, self.CLI, options)

        self.moa_learner.prepareForUse()
        self.moa_learner.resetLearningImpl()
        self.moa_learner.setModelContext(schema.get_moa_header())
        self._unlabelled_header = self._move_class_to_end(schema.get_moa_header())

    def __str__(self):
        # Removes the package information from the name of the learner.
        if isinstance(self.moa_learner, jpype.JObject):
            full_name = str(self.moa_learner.getClass().getCanonicalName())
            return full_name.rsplit(".", 1)[1] if "." in full_name else full_name
        return str(self.moa_learner)

    def cli_help(self):
        return str(self.moa_learner.getOptions().getHelpString())

    @staticmethod
    def _move_class_to_end(header: InstancesHeader) -> InstancesHeader:
        """Return a header that matches an instance with its label removed.

        The class is after the last value. MOA reads this as "no class".
        """
        class_index = header.classIndex()
        order = [i for i in range(header.numAttributes()) if i != class_index]
        attributes = ArrayList([header.attribute(i) for i in [*order, class_index]])
        moved = InstancesHeader(Instances(header.getRelationName(), attributes, 0))
        moved.setClassIndex(len(order))
        return moved

    def train(self, instance):
        # Every instance has a target column in MOA, which is NaN if there is no label.
        # MOA expects its caller to remove it, or a clusterer would use it as a feature.
        # A few clusterers, such as MCOD, keep the column and skip it themselves.
        data = instance.java_instance.getData()
        if not self.moa_learner.keepClassLabel():
            data = data.copy()  # The instance of the caller keeps its label.
            data.deleteAttributeAt(data.classIndex())
            data.setDataset(self._unlabelled_header)
        self.moa_learner.trainOnInstance(data)

    def _get_micro_clusters_centers(self):
        ret = []
        for c in self.moa_learner.getMicroClusteringResult().getClustering():
            java_array = c.getCenter()
            python_array = [
                java_array[i] for i in range(len(java_array))
            ]  # Convert to Python list
            ret.append(python_array)
        return ret

    def _get_micro_clusters_radii(self):
        ret = []
        for c in self.moa_learner.getMicroClusteringResult().getClustering():
            ret.append(c.getRadius())
        return ret

    def _get_micro_clusters_weights(self):
        ret = []
        for c in self.moa_learner.getMicroClusteringResult().getClustering():
            ret.append(c.getWeight())
        return ret

    def _get_clusters_centers(self):
        ret = []
        for c in self.moa_learner.getClusteringResult().getClustering():
            java_array = c.getCenter()
            python_array = [
                java_array[i] for i in range(len(java_array))
            ]  # Convert to Python list
            ret.append(python_array)
        return ret

    def _get_clusters_radii(self):
        ret = []
        for c in self.moa_learner.getClusteringResult().getClustering():
            ret.append(c.getRadius())
        return ret

    def _get_clusters_weights(self):
        ret = []
        for c in self.moa_learner.getClusteringResult().getClustering():
            ret.append(c.getWeight())
        return ret

    def get_clustering_result(self):
        if self.implements_macro_clusters():
            # raise ValueError("This clusterer does not implement macro-clusters.")
            return ClusteringResult(
                self._get_clusters_centers(),
                self._get_clusters_weights(),
                self._get_clusters_radii(),
                [],
            )
        else:
            return ClusteringResult([], [], [], [])

    def get_micro_clustering_result(self):
        if self.implements_micro_clusters():
            return ClusteringResult(
                self._get_micro_clusters_centers(),
                self._get_micro_clusters_weights(),
                self._get_micro_clusters_radii(),
                [],
            )
        else:
            return ClusteringResult([], [], [], [])

    # def predict(self, instance):
    #     return Utils.maxIndex(
    #         self.moa_learner.getVotesForInstance(instance.java_instance)
    #     )

    # def predict_proba(self, instance):
    #     return self.moa_learner.getVotesForInstance(instance.java_instance)
