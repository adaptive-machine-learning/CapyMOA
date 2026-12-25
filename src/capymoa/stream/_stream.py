from abc import ABC, abstractmethod
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Generic, Literal, Self

import numpy as np
from com.yahoo.labs.samoa.instances import (
    Attribute,
    Instances,
    InstancesHeader,
)
from moa.core import FastVector
from moa.streams import ArffFileStream, InstanceStream

from capymoa.core import (
    LabeledInstance,
    RegressionInstance,
    _AnyInstance,
)
from capymoa.exception import StreamTypeError


class Schema:
    """Schema describes the structure of a stream.

    It contains the attribute names, datatype, and the possible values for nominal attributes.
    The schema is crucial for a learner to know how to interpret instances correctly.

    When working with datasets built into CapyMOA (see :mod:`capymoa.datasets`)
    and ARFF files, the schema is automatically created. However, in some cases
    you might want to create a schema manually. This can be done using the
    :meth:`from_custom` method.
    """

    # Caches used to check instances. They are filled on first use. The defaults
    # are on the class so that a schema pickled by an older version still works.
    _num_features: int | None = None
    _nominal_indexes: dict[int, dict[str, int]] | None = None

    def __init__(self, moa_header: InstancesHeader):
        """Construct a schema by wrapping a ``InstancesHeader``.

        To create a schema without an ``InstancesHeader`` use
        :meth:`from_custom` method.

        :param moa_header: A Java MOA header object.
        """
        assert moa_header.numOutputAttributes() == 1, (
            "Only one output attribute is supported."
        )

        self._moa_header = moa_header
        # Internally, we store the number of attributes + the class/target.
        # This is because MOA methods expect the numAttributes to also account for the class/target.
        self._regression = not self._moa_header.outputAttribute(1).isNominal()
        self._shape = (self.get_num_attributes(),)
        self._label_values: Sequence[str] | None = None
        self._label_index_map: dict[str, int] | None = None

        if not self._regression:
            values = self._moa_header.outputAttribute(1).getAttributeValues()
            self._label_values = list(map(str, values))
            self._label_index_map = {
                label: i for i, label in enumerate(self._label_values)
            }

        # TODO: iterate over the attributes and create a dictionary representation for the nominal attributes.
        # There should be a way to configure that manually like setting the self.labels instead of using a MOA header.

    def _assert_classification(self):
        if not self.is_classification():
            raise StreamTypeError("Schema is not for a classification task.")

    def get_label_values(self) -> Sequence[str]:
        """Return the possible values for the class label."""
        self._assert_classification()
        return self._label_values

    def get_label_indexes(self) -> Sequence[int]:
        """Return the possible indexes for the class label."""
        self._assert_classification()
        return list(range(self.get_num_classes()))

    def get_value_for_index(self, y_index: int | None) -> str | None:
        """Return the value for the class label index y_index."""
        self._assert_classification()
        if y_index is None or y_index < 0:
            return None
        return self._label_values[y_index]

    def get_index_for_label(self, y: str):
        """Return the index for the class label y."""
        self._assert_classification()
        return self._label_index_map[y]

    def get_moa_header(self) -> InstancesHeader:
        """Get the JAVA MOA header. Useful for advanced users.

        This is needed for advanced operations that are not supported by the
        Python wrappers (yet).
        """
        return self._moa_header

    def get_num_attributes(self) -> int:
        """Return the number of attributes excluding the target attribute."""
        return self._moa_header.numAttributes() - self._moa_header.numOutputAttributes()

    def _check_features(self, x: np.ndarray) -> None:
        """Raise a ``ValueError`` if ``x`` is not a vector with one value per feature.

        The number of features is cached, so that callers can compare shapes
        without a call to Java.
        """
        if self._num_features is None:
            self._num_features = int(self.get_num_attributes())
        if x.shape != (self._num_features,):
            raise ValueError(
                f"Expected a feature vector with {self._num_features} values, "
                f"got an array with shape {x.shape}."
            )

    def _get_nominal_indexes(self, attr_index: int) -> dict[str, int]:
        """Return a map from CSV text to index for the nominal attribute ``attr_index``.

        The text is a value of the attribute. If no value is a number, the text can
        also be an index. Otherwise ``1`` could be a value or an index, and an index
        would give a wrong value without an error.

        ``attr_index`` counts the target, as in the MOA header. Use this instead
        of the Java ``Attribute.indexOfValue``, which adds an unknown value to
        the attribute.
        """
        if self._nominal_indexes is None:
            self._nominal_indexes = {}
        indexes = self._nominal_indexes.get(attr_index)
        if indexes is None:
            values = self._moa_header.attribute(attr_index).getAttributeValues()
            indexes = {str(value): i for i, value in enumerate(values)}
            if not any(_is_number(value) for value in indexes):
                indexes |= {str(i): i for i in range(len(indexes))}
            self._nominal_indexes[attr_index] = indexes
        return indexes

    def get_num_nominal_attributes(self) -> int:
        """Return the number of nominal attributes."""
        return sum(
            1
            for i in range(self._moa_header.numAttributes())
            if self._moa_header.attribute(i).isNominal()
            and self._moa_header.classIndex() != i
        )

    def get_num_numeric_attributes(self) -> int:
        """Return the number of numeric attributes."""
        return sum(
            1
            for i in range(self._moa_header.numAttributes())
            if self._moa_header.attribute(i).isNumeric()
            and self._moa_header.classIndex() != i
        )

    def get_nominal_attributes(self) -> dict[str, Sequence[str]]:
        """Return a dict of nominal attributes."""
        nominal_attributes = {}
        for i in range(self._moa_header.numAttributes()):
            attr = self._moa_header.attribute(i)
            if attr.isNominal() and self._moa_header.classIndex() != i:
                values = attr.getAttributeValues()
                nominal_attributes[attr.name()] = list(map(str, values))
        return nominal_attributes

    def get_numeric_attributes(self) -> Sequence[str]:
        """Return a list of numeric attribute names."""
        numeric_attributes = []
        for i in range(self._moa_header.numAttributes()):
            attr = self._moa_header.attribute(i)
            if attr.isNumeric() and self._moa_header.classIndex() != i:
                numeric_attributes.append(attr.name())
        return numeric_attributes

    def get_num_classes(self) -> int:
        """Return the number of possible classes. If regression, returns 1."""
        if self._regression:
            return 1
        return len(self._label_values)

    def is_regression(self) -> bool:
        """Return True if the problem is a regression problem."""
        return self._regression

    def is_classification(self) -> bool:
        """Return True if the problem is a classification problem."""
        return not self._regression

    def is_y_index_in_range(self, y_index: int) -> bool:
        """Return True if the y_index is in the range of the class label indexes."""
        self._assert_classification()
        return 0 <= y_index < self.get_num_classes()

    def describe_difference(self, other: "Schema") -> list[str]:
        """Describe how this schema differs from ``other``.

        :param other: The schema to compare against.
        :return: A list of human-readable differences, empty if the two schemas
            are compatible.

        >>> from capymoa.datasets import ElectricityTiny, FriedTiny
        >>> ElectricityTiny().get_schema().describe_difference(
        ...     ElectricityTiny().get_schema()
        ... )
        []
        >>> for line in ElectricityTiny().get_schema().describe_difference(
        ...     FriedTiny().get_schema()
        ... ):
        ...     print(line)
        number of attributes: 6 != 10
        numeric attribute names differ
        task: classification != regression
        """
        differences = []
        if self.get_num_attributes() != other.get_num_attributes():
            differences.append(
                f"number of attributes: {self.get_num_attributes()} "
                f"!= {other.get_num_attributes()}"
            )
        if tuple(self.get_numeric_attributes()) != tuple(
            other.get_numeric_attributes()
        ):
            differences.append("numeric attribute names differ")
        if self.get_nominal_attributes() != other.get_nominal_attributes():
            differences.append("nominal attributes or their values differ")
        if self.is_regression() != other.is_regression():
            this = "regression" if self.is_regression() else "classification"
            that = "regression" if other.is_regression() else "classification"
            differences.append(f"task: {this} != {that}")
        elif self.is_classification() and tuple(self.get_label_values()) != tuple(
            other.get_label_values()
        ):
            differences.append(
                f"class labels: {list(self.get_label_values())} "
                f"!= {list(other.get_label_values())}"
            )
        return differences

    def is_compatible_with(self, other: "Schema") -> bool:
        """Return True if instances of ``other`` can be consumed where this schema is expected.

        Compares attribute structure and target, ignoring the dataset name. Use
        :meth:`describe_difference` to find out *what* differs.

        :param other: The schema to compare against.

        >>> from capymoa.datasets import ElectricityTiny, FriedTiny
        >>> ElectricityTiny().get_schema().is_compatible_with(
        ...     ElectricityTiny().get_schema()
        ... )
        True
        >>> ElectricityTiny().get_schema().is_compatible_with(
        ...     FriedTiny().get_schema()
        ... )
        False
        """
        return not self.describe_difference(other)

    @property
    def dataset_name(self) -> str:
        """Returns the name of the dataset."""
        return self._moa_header.getRelationName()

    @property
    def shape(self) -> Sequence[int]:
        """The shape of the input ``x`` instances.

        Usually :py:attr:`capymoa.core.Instance.x` is a vector but some learners
        need to know the shape of the input. For example, a CNN needs to know the height
        and width of an image.
        """
        return self._shape

    @staticmethod
    def from_custom(
        features: Sequence[str],
        target: str,
        categories: dict[str, Sequence[str]] | None = None,
        name: str = "unnamed",
    ):
        """Create a CapyMOA Schema that defines each attribute in the stream.

        The following example shows how to use this method to create a classification
        schema:

        >>> from capymoa.stream import Schema
        >>> schema = Schema.from_custom(
        ...     features=["f1", "f2", "class"],
        ...     target="class",
        ...     categories={"class": ["yes", "no"], "f1": ["low", "medium", "high"]},
        ...     name="classification-example"
        ... )
        >>> print(schema)
        @relation classification-example
        <BLANKLINE>
        @attribute f1 {low,medium,high}
        @attribute f2 numeric
        @attribute class {yes,no}
        <BLANKLINE>
        @data
        >>> print(schema.is_classification())
        True

        The following example shows how to use this method to create a regression
        schema:

        >>> schema = Schema.from_custom(
        ...     features=["f1", "f2", "target"],
        ...     target="target",
        ...     categories={"f1": ["A", "B", "C"]},
        ...     name="regression-example"
        ... )
        >>> print(schema)
        @relation regression-example
        <BLANKLINE>
        @attribute f1 {A,B,C}
        @attribute f2 numeric
        @attribute target numeric
        <BLANKLINE>
        @data
        >>> print(schema.is_regression())
        True

        :param features: A list of feature names.
        :param target: The name of the target attribute. Must be in features as well.
        :param categories: A dictionary mapping feature names to their possible values.
            When the target attribute is included in this dictionary the task is
            considered classification.
        :param name: The name of the dataset.
        :return: A CapyMOA Schema object.
        """
        return Schema(
            _new_instances_header(
                relation=name,
                target=target,
                attributes=features,
                nominals=categories or {},
            )
        )

    def __repr__(self) -> str:
        """Return a string representation of the schema as an ARFF header."""
        return str(self)

    def __str__(self):
        """Return a string representation of the schema as an ARFF header."""
        return str(self._moa_header.toString()).strip()


class Stream(ABC, Iterator[_AnyInstance], Generic[_AnyInstance]):
    """A datastream that can be learnt instance by instance."""

    def __iter__(self) -> Self:
        """Get an iterator over the stream.

        This will NOT restart the stream if it has already been iterated over.
        Please use the :meth:`restart` method to restart the stream.

        :yield: An iterator over the stream.
        """
        return self

    def __next__(self) -> _AnyInstance:
        """Get the next instance in the stream.

        :return: The next instance in the stream.
        """
        return self.next_instance()

    def __str__(self):
        """Return the name of the datastream from the schema."""
        if moa_stream := self.get_moa_stream():
            return str(moa_stream.getHeader().getRelationName()).replace(" ", "")
        return object.__str__(self)

    def cli_help(self) -> str:
        """Return a help message"""
        if moa_stream := self.get_moa_stream():
            return str(moa_stream.getOptions().getHelpString())
        return "No CLI help available."

    @abstractmethod
    def has_more_instances(self) -> bool:
        """Return ``True`` if the stream have more instances to read."""

    @abstractmethod
    def next_instance(self) -> _AnyInstance:
        """Return the next instance in the stream.

        :raises ValueError: If the machine learning task is neither a regression
            nor a classification task.
        :return: A labeled instances or a regression depending on the schema.
        """

    @abstractmethod
    def get_schema(self) -> Schema:
        """Return the schema of the stream."""

    def get_moa_stream(self) -> InstanceStream | None:
        """Get the MOA stream object if it exists."""
        return None

    @abstractmethod
    def restart(self):
        """Restart the stream to read instances from the beginning."""


class MOAStream(Stream[_AnyInstance]):
    """A datastream that can be learnt instance by instance."""

    # TODO: A problem in stream is that it has lots of conditional logic to
    # support a variety of ways to create a Stream object. This makes the code
    # harder to understand and maintain. We should consider refactoring this
    # with a abstract base class and subclasses for each type of stream.
    # TODO (update): We have created an abstract base class for Stream but
    # we the rest of the refactor is still work in progress.

    def __init__(
        self,
        moa_stream: InstanceStream | None = None,
        schema: Schema | None = None,
        CLI: str | None = None,
    ):
        """Construct a Stream from a MOA stream object.

        Usually, you will want to construct a Stream using :class:`ARFFStream`,
        :class:`NumpyStream`, or :class:`CSVStream`.


        :param moa_stream: The MOA stream object to read instances from. Is None
            if the stream is created from a numpy array.
        :param schema: The schema of the stream. If None, the schema is inferred
            from the moa_stream.
        :param CLI: Additional command line arguments to pass to the MOA stream.
        :raises ValueError: If no schema is provided and no moa_stream is provided.
        :raises ValueError: If command line arguments are provided without a moa_stream.
        """
        self.schema = schema
        self.moa_stream = moa_stream
        self._CLI = CLI

        # Set the CLI arguments if they are provided.
        if self._CLI is not None:
            if self.moa_stream is None:
                raise ValueError(
                    "Command line arguments cannot be used without a moa_stream"
                )
            self.moa_stream.getOptions().setViaCLIString(CLI)

        # Infer the schema from the moa_stream if it is not provided.
        if self.schema is None:
            if self.moa_stream is None:
                raise ValueError("Must provide a schema if no moa_stream is provided.")
            self.moa_stream.prepareForUse()  # This is necessary to get the header from the stream.
            self.schema = Schema(moa_header=self.moa_stream.getHeader())
        elif self.moa_stream is not None:
            self.moa_stream.prepareForUse()

    def __str__(self):
        """Return the name of the datastream from the schema."""
        return str(self.schema._moa_header.getRelationName()).replace(" ", "")

    def cli_help(self) -> str:
        """Return cli help string for the stream."""
        return str(
            self.moa_stream.getOptions().getHelpString()
            if self.moa_stream is not None
            else ""
        )

    def has_more_instances(self) -> bool:
        """Return `True` if the stream have more instances to read."""
        return self.moa_stream.hasMoreInstances()

    def next_instance(self) -> _AnyInstance:
        """Return the next instance in the stream.

        :raises ValueError: If the machine learning task is neither a regression
            nor a classification task.
        :return: A labeled instances or a regression depending on the schema.
        """
        if not self.has_more_instances():
            raise StopIteration()
        java_instance = self.moa_stream.nextInstance()
        if self.schema.is_regression():
            return RegressionInstance.from_java_instance(self.schema, java_instance)
        elif self.schema.is_classification():
            return LabeledInstance.from_java_instance(self.schema, java_instance)
        else:
            raise ValueError(
                "Unknown machine learning task must be a regression "
                "or classification task"
            )

    def get_schema(self) -> Schema:
        """Return the schema of the stream."""
        return self.schema

    def get_moa_stream(self) -> InstanceStream | None:
        """Get the MOA stream object if it exists."""
        return self.moa_stream

    def restart(self):
        """Restart the stream to read instances from the beginning."""
        self.moa_stream.restart()


class ARFFStream(MOAStream[_AnyInstance]):
    """A datastream originating from an ARFF file."""

    def __init__(self, path: str | Path, CLI: str | None = None, class_index: int = -1):
        """Construct an ARFFStream object from a file path.

        :param path: A filepath
        :param CLI: Additional command line arguments to pass to the MOA stream.
        """
        # convert 0-based index to 1-based index for MOA
        if class_index >= 0:
            class_index += 1
        elif class_index != -1:
            raise ValueError("class_index must be -1 (last attribute) or >= 0")

        moa_stream = ArffFileStream(str(path), class_index)
        super().__init__(moa_stream=moa_stream, CLI=CLI)


def _is_number(text: str) -> bool:
    try:
        float(text)
    except ValueError:
        return False
    return True


def _check_label_indexes(labels: np.ndarray) -> None:
    """Raise a ``ValueError`` if the class labels are not indexes from 0.

    :param labels: The different labels in the data, without missing labels.
    """
    for label in labels.tolist():
        if not np.isfinite(label) or label != int(label):
            raise ValueError(
                f"Class labels must be whole numbers, but got {label}. "
                "For regression, use target_type='numeric'."
            )
    last = len(labels) - 1
    wrong = [label for label in labels.tolist() if not 0 <= label <= last]
    if wrong:
        raise ValueError(
            f"NumpyStream uses class labels as indexes. With {len(labels)} different "
            f"labels they must be from 0 to {last}, but got {wrong[0]}. Before "
            "CapyMOA 0.16 this was not checked, and the instances had a wrong class "
            "index. If no label is missing, `y = np.unique(y, return_inverse=True)[1]` "
            "converts the labels. For regression, use target_type='numeric'."
        )


class NumpyStream(Stream[_AnyInstance]):
    """A datastream originating from a numpy array.

    >>> from capymoa.stream import NumpyStream
    >>> import numpy as np
    >>> X = np.array([[1, 2, 3], [4, 5, 6]])
    >>> y = np.array([0, 1])
    >>> stream: NumpyStream[LabeledInstance] = NumpyStream(X, y, dataset_name="MyDataset")
    >>> for instance in stream:
    ...     print(instance)
    LabeledInstance(
        Schema(MyDataset),
        x=[1. 2. 3.],
        y_index=0,
        y_label='0'
    )
    LabeledInstance(
        Schema(MyDataset),
        x=[4. 5. 6.],
        y_index=1,
        y_label='1'
    )
    """

    # This class is more complex than ARFFStream because it needs to read and convert the CSV to an ARFF in memory.
    # target_type to specify the target as 'categorical' or 'numeric', None for detecting automatically.

    def __init__(
        self,
        X: np.ndarray,
        y: np.ndarray,
        dataset_name: str = "No_Name",
        feature_names: Sequence[str] | None = None,
        target_name: str | None = None,
        target_type: Literal["numeric", "categorical"] = "categorical",
    ):
        """Construct a NumpyStream object from a numpy array.

        :param X: Numpy array of shape (n_samples, n_features) with the feature values
        :param y: Numpy array of shape (n_samples,) with the target values. Class
            labels are used as indexes, so they must go from 0 to the number of
            classes minus 1. -1 or NaN is a missing label.
        :param dataset_name: The name to give to the datastream, defaults to "No_Name"
        :param feature_names: The names given to the features, defaults to None
        :param target_name: The name given to target values, defaults to None
        :param target_type: 'categorical' or 'numeric' target, defaults to None
        :raises ValueError: If the target is categorical and a label is out of range
            or is not a whole number.
        """

        features = []
        if feature_names is None:
            features = [f"{i}" for i in range(X.shape[1])]
        else:
            features = list(feature_names)

        if target_name is None:
            target_name = "target"
        features.append(target_name)

        categories: dict[str, Sequence[str]] = {}
        if target_type == "categorical":
            labels = np.unique(y)
            labels = labels[~np.isnan(labels) & (labels != -1)]
            n_classes = len(labels)
            _check_label_indexes(labels)
            categories[target_name] = [str(i) for i in range(n_classes)]

        self.schema = Schema.from_custom(
            features=features,
            target=target_name,
            categories=categories,
            name=dataset_name,
        )
        self._index = 0
        self._len = X.shape[0]
        self._x_data = X
        self._y_data = y

    def has_more_instances(self):
        return self._len > self._index

    def next_instance(self) -> _AnyInstance:
        # Raise StopIteration if there are no more instances
        if not self.has_more_instances():
            raise StopIteration()

        # Get the next instance
        x = self._x_data[self._index]
        y = self._y_data[self._index]
        self._index += 1

        if self.schema.is_classification():
            return LabeledInstance.from_array(self.schema, x, y)  # type: ignore
        elif self.schema.is_regression():
            return RegressionInstance.from_array(self.schema, x, y)  # type: ignore
        else:
            raise ValueError(
                "Unknown machine learning task must be a regression or "
                "classification task"
            )

    def get_schema(self):
        return self.schema

    def restart(self):
        self._index = 0

    def __len__(self) -> int:
        return self._len


def _create_nominal_attribute(name: str, values: Sequence[str]):
    value_list = FastVector()
    for value in values:
        value_list.addElement(str(value))
    return Attribute(name, value_list)


def _new_instances_header(
    relation: str,
    target: str,
    attributes: Sequence[str],
    nominals: dict[str, Sequence[str]],
) -> InstancesHeader:
    attributes_ = FastVector()
    for attribute in attributes:
        if attribute in nominals:
            attr = _create_nominal_attribute(attribute, nominals[attribute])
        else:
            attr = Attribute(attribute)
        attributes_.addElement(attr)

    moa_stream = Instances(relation, attributes_, 0)
    moa_stream.setClassIndex(attributes.index(target))
    return InstancesHeader(moa_stream)
