from collections.abc import Sequence
from math import isfinite
from typing import TYPE_CHECKING, TypeVar

import numpy as np
from com.yahoo.labs.samoa.instances import DenseInstance, InstancesHeader
from jpype import JArray, JDouble
from moa.core import InstanceExample
from numpy import double
from numpy.typing import NDArray

# Schema is only imported for type hinting. If we were to import Schema directly
# in this file, it would create a circular import.
if TYPE_CHECKING:
    from capymoa.stream import Schema

FeatureVector = NDArray[double]
"""
Type definition for a feature vector, which is represented as a one dimensional
NumPy array of double precision floating-point numbers.
"""

LabelIndex = int
"""
Type definition for a class-label index, which is a non-negative integer that is
the index of the label in a list of labels.
"""

LabelProbabilities = NDArray[double]
"""
Type definition for a prediction probability, which is represented as a one
dimensional NumPy array of double precision floating-point numbers.
"""

Label = str
"""
Type definition for a class label.
"""

TargetValue = double
"""
Alias for a dependent variable in a regression task.
"""

# What ``pandas.read_csv`` reads as missing. ``stream_from_file`` uses pandas to
# find the values of a nominal column, so these are never in its schema.
_MISSING_NOMINAL_VALUES = frozenset(
    ["", "#N/A", "#N/A N/A", "#NA", "-1.#IND", "-1.#QNAN", "-NaN", "-nan"]
    + ["1.#IND", "1.#QNAN", "<NA>", "N/A", "NA", "NULL", "NaN", "None"]
    + ["n/a", "nan", "null"]
)


def _features_to_string(
    x: np.ndarray, prefix: str = "\n    x=", suffix: str = ","
) -> str:
    """Return an array as a pretty string that shortens and wraps them.

    Used for the ``__repr__`` methods of instances.
    """
    return (
        prefix
        + np.array2string(
            x,
            max_line_width=80,
            threshold=10,
            prefix=prefix,
            suffix=suffix,
            precision=3,
        )
        + suffix
    )


def _java_to_x(moa_instance) -> FeatureVector:
    """Copy the features of a MOA instance into a NumPy array, skipping the target.

    One ``toDoubleArray`` call is much faster than one JPype call per attribute.
    This will need to change if we ever support multi-target instances.
    """
    # ``np.asarray`` would give a read-only view and save ~0.1us, but read-only
    # arrays break in-place edits and make ``torch.from_numpy`` warn.
    values = np.array(moa_instance.toDoubleArray())
    target = moa_instance.classIndex()
    last = len(values) - 1
    if target == last:
        # Most common case. A slice is much faster than ``np.delete``.
        return values[:last]
    elif 0 <= target < last:
        return np.concatenate((values[:target], values[target + 1 :]))
    return values


class Instance:
    """An instance is a single data point in a stream. It contains a feature vector
    and a schema that describes the datastream it belongs to.

    In supervised learning, your more likely to encounter :class:`LabeledInstance`
    or :class:`RegressionInstance` which are subclasses of :class:`Instance` with
    a class label or target value respectively.
    """

    def __init__(
        self, schema: "Schema", instance: InstanceExample | FeatureVector
    ) -> None:
        """Creates a new instance.

        Its recommended that you prefer using :meth:`from_array` or
        :meth:`from_java_instance` to create instances, as they provide a more
        user-friendly interface.

        :param schema: A schema that describes the datastream the instance belongs to.
        :param instance: A vector of features (float values) or a Java instance.
        :raises TypeError: If the given instance type is of an unsupported type.
        :raises ValueError: If the feature vector does not have one value for each
            feature in the schema.
        """
        self._schema: Schema = schema
        self._java_instance: InstanceExample | None = None
        self._x: FeatureVector | None = None

        if isinstance(instance, InstanceExample):
            self._java_instance = instance
        elif isinstance(instance, np.ndarray):
            # Compare inline: this runs for every instance made from an array.
            if instance.shape != (schema._num_features,):
                schema._check_features(instance)
            self._x = instance.astype(np.double)
        else:
            raise TypeError(f"Given instance type unsupported: {type(instance)}")

    @classmethod
    def from_java_instance(
        cls, schema: "Schema", java_instance: InstanceExample
    ) -> "Instance":
        return cls(schema, java_instance)

    @classmethod
    def from_array(cls, schema: "Schema", instance: FeatureVector) -> "Instance":
        """A class constructor to create an instance from a schema and a vector of features.

        This is useful in the rare cases you need to create custom unlabeled instances
        from scratch. In most cases, your datastream will automatically create
        instances for you.

        >>> from capymoa.stream import Schema
        ...
        >>> from capymoa.core import Instance
        >>> import numpy as np
        >>> schema = Schema.from_custom(["f1", "f2", "target"], "target")
        >>> x = np.array([0.1, 0.2])
        >>> instance = Instance.from_array(schema, x)
        >>> instance
        Instance(
            Schema(unnamed),
            x=[0.1 0.2],
        )

        :param schema: A schema that describes the datastream the instance belongs to.
        :param instance: A vector (:class:`numpy.ndarray`) of features (float values).
            The values of nominal features are not checked.
        :raises ValueError: If the vector does not have one value for each feature
            in the schema.
        :return: A new :class:`Instance` object
        """
        return cls(schema, instance)

    @classmethod
    def from_csv_row(cls, schema: "Schema", row: Sequence[str]) -> "Instance":
        """Create an instance from a CSV row.

        A nominal value is one of the values declared in the schema. If none of
        them is a number, it can also be the index of a value, such as ``0``.
        ``?`` is a missing value. An empty cell, ``NA``, or another marker that
        pandas reads as missing is also a missing value in a nominal column, unless
        the schema declares it. An error does not change the schema.

        >>> from capymoa.stream import Schema
        >>> from capymoa.core import Instance, LabeledInstance
        >>> schema = Schema.from_custom(
        ...     ["feature1", "feature2", "target"],
        ...     target="target",
        ...     categories={"feature2": ["A", "B"], "target": ["yes", "no"]},
        ...     name="classification-example"
        ... )
        >>> row = ["1.0", "A", "yes"]
        >>> instance = Instance.from_csv_row(schema, row)
        >>> instance
        Instance(
            Schema(classification-example),
            x=[1. 0.],
        )
        >>> instance.x
        array([1., 0.])

        The index ``1`` is the value ``B``, but the class ``1`` is the class with
        that name:

        >>> schema = Schema.from_custom(
        ...     ["feature", "target"],
        ...     target="target",
        ...     categories={"feature": ["A", "B"], "target": ["1", "2"]},
        ... )
        >>> instance = LabeledInstance.from_csv_row(schema, ["1", "1"])
        >>> instance.x, instance.y_index, instance.y_label
        (array([1.]), 0, '1')

        :param schema: A schema providing the structure of each row. Like the header of the CSV.
        :param row: A sequence of strings representing a CSV row.
        :raises ValueError: If the row has the wrong number of values, a numeric or
            nominal value is not valid, or an attribute type is unsupported.
        :return: A new :class:`Instance` object.
        """
        header: InstancesHeader = schema.get_moa_header()

        num_values = header.numAttributes()
        if len(row) != num_values:
            raise ValueError(
                f"Expected {num_values} values in the CSV row (features and target), "
                f"got {len(row)}."
            )

        instance = DenseInstance(num_values)
        instance.setDataset(header)

        for attr_idx, value in enumerate(row):
            attr = header.attribute(attr_idx)

            if value == "?":
                instance.setMissing(attr_idx)
                instance.setValue(attr_idx, np.nan)
            elif attr.isNumeric():
                try:
                    instance.setValue(attr_idx, float(value))
                except ValueError as e:
                    raise ValueError(
                        f"Expected numeric value for attribute '{attr.name()}', got '{value}'."
                    ) from e
            elif attr.isNominal():
                indexes = schema._get_nominal_indexes(attr_idx)
                index = indexes.get(value)
                if index is None and value in _MISSING_NOMINAL_VALUES:
                    instance.setMissing(attr_idx)
                    continue
                if index is None:
                    values = [str(v) for v in attr.getAttributeValues()]
                    valid = ", ".join(repr(v) for v in values)
                    if len(indexes) > len(values):
                        last = len(values) - 1
                        expected = f"'?', one of {valid}, or an index from 0 to {last}"
                    else:
                        expected = f"'?' or one of {valid}"
                    raise ValueError(
                        f"Unknown value {value!r} for attribute '{attr.name()}'. "
                        f"Expected {expected}."
                    )
                instance.setValue(attr_idx, index)
            else:
                raise ValueError(
                    f"Unsupported attribute type for attribute '{attr.name()}'."
                )

        return cls.from_java_instance(schema, InstanceExample(instance))

    @property
    def schema(self) -> "Schema":
        """Returns the schema of the instance and the stream it belongs to."""
        return self._schema

    @property
    def x(self) -> FeatureVector:
        """Returns a feature vector containing float values for the instance.

        * NaN values indicate missing features.
        """
        if self._x is not None:
            return self._x
        elif self._java_instance is not None:
            self._x = _java_to_x(self._java_instance.getData())
            return self._x
        else:
            raise ValueError("Instance has no feature vector")

    def _set_y(self, instance: DenseInstance) -> DenseInstance:
        """Helper function to set the class label of an instance created in Python.
        It is overridden by :class:`LabeledInstance` and :class:`RegressionInstance`
        to change only the behavior of the target attribute.
        """
        instance.setMissing(instance.classIndex())
        return instance

    @property
    def java_instance(self) -> InstanceExample:
        """Returns a representation of the instance in Java for use in MOA. This
        method is for advanced users who want to directly interact with MOA's Java
        API.
        """
        if self._java_instance is not None:
            return self._java_instance
        elif self._x is not None:
            assert self._x.ndim == 1, "Feature vector must be 1D."
            # Allocate Array of doubles for the Java instance.
            # The number of attributes is the same as the number of features +
            # one for the target value regardless of if the instance type or
            # if it is labeled or not.
            jx = JArray(JDouble)(len(self.x) + 1)  # type: ignore
            # Set the values of the Java instance.
            jx[: len(self.x)] = self.x
            instance = DenseInstance(1.0, jx)
            instance.setDataset(self.schema.get_moa_header())
            self._java_instance = InstanceExample(self._set_y(instance))
            return self._java_instance

    def __repr__(self):
        return (
            f"{self.__class__.__name__}("
            + f"\n    Schema({self.schema.dataset_name}),"
            + _features_to_string(self.x)
            + "\n)"
        )


_AnyInstance = TypeVar("_AnyInstance", bound=Instance)  # noqa: PYI018
"""A generic type that is bound to an instance type.

Such as :class:`LabeledInstance` or :class:`RegressionInstance`.
"""


class LabeledInstance(Instance):
    """An :class:`Instance` with a class label.

    Most classification datastreams will automatically return instances for you
    with the class label and index. For example, the :class:`capymoa.datasets.ElectricityTiny`
    dataset:

    >>> from capymoa.datasets import ElectricityTiny
    ...
    >>> from capymoa.core import LabeledInstance
    >>> stream = ElectricityTiny()
    >>> instance: LabeledInstance = stream.next_instance()
    >>> instance.y_label
    '1'

    The label and index are NOT the same. One is a human-readable string
    and the other is a integer representation of the class label.
    >>> instance.y_index
    1
    >>> instance.x
    array([0.      , 0.056443, 0.439155, 0.003467, 0.422915, 0.414912])
    """

    def __init__(
        self,
        schema: "Schema",
        instance: InstanceExample | tuple[FeatureVector, LabelIndex],
    ) -> None:
        self._y_index: LabelIndex | None = None
        if isinstance(instance, tuple):
            instance, self._y_index = instance
        super().__init__(schema, instance)

    @classmethod
    def from_array(
        cls, schema: "Schema", x: FeatureVector, y_index: LabelIndex
    ) -> "LabeledInstance":
        """Creates a new labeled instance from a schema, feature vector, and class index.

        This is useful in the rare cases you need to create custom labeled instances
        from scratch. In most cases, your datastream will automatically create
        instances for you.

        >>> from capymoa.stream import Schema
        ...
        >>> from capymoa.core import LabeledInstance
        >>> import numpy as np
        >>> schema = Schema.from_custom(
        ...     ["f1", "f2", "class"],
        ...     target="class",
        ...     name="CustomDataset",
        ...     categories={"class": ["yes", "no"]}
        ... )
        >>> x = np.array([0.1, 0.2])
        >>> instance = LabeledInstance.from_array(schema, x, 0)
        >>> instance
        LabeledInstance(
            Schema(CustomDataset),
            x=[0.1 0.2],
            y_index=0,
            y_label='yes'
        )
        >>> instance.y_label
        'yes'
        >>> instance.java_instance.toString()
        '0.1,0.2,yes,'

        :param schema: A schema describing the datastream the instance belongs to.
        :param x: A vector of features :class:`numpy.ndarray` containing float values.
        :param y_index: The index of the class label. -1 or NaN is a missing label.
        :raises ValueError: If the vector does not have one value for each feature
            in the schema, or ``y_index`` is not a class of the schema or not a
            whole number.
        :return: A new :class:`LabeledInstance` object.
        """
        if np.isnan(y_index):
            y_index = -1
        elif not isfinite(y_index) or y_index != int(y_index):
            raise ValueError(f"A class index must be a whole number, got {y_index}.")
        y_index = int(y_index)
        labels = schema._label_values  # None for regression
        if labels is not None and not -1 <= y_index < len(labels):
            raise ValueError(
                f"Expected a class index from 0 to {len(labels) - 1}, "
                f"or -1 for a missing label, got {y_index}."
            )
        return cls(schema, (x, y_index))

    @property
    def y_label(self) -> Label:
        """Returns the class label of the instance as a string."""
        return self.schema.get_value_for_index(self.y_index)

    @property
    def y_index(self) -> LabelIndex:
        """Returns the index of the class. It is useful for classification
        tasks as it provides a numeric representation of the class label, ranging
        from zero to the number of classes.

        * Values of -1 indicate a missing class label.
        """
        if self._y_index is not None:
            return self._y_index
        elif self._java_instance is not None:
            class_value: float = self.java_instance.getData().classValue()
            if np.isnan(class_value):
                class_value = -1
            self._y_index = int(class_value)
            return self._y_index

        else:
            raise ValueError(f"{self.__class__.__name__} must have a y_index.")

    def _set_y(self, instance: DenseInstance) -> DenseInstance:
        instance.setClassValue(self.y_index)
        if self.y_index < 0:
            instance.setMissing(instance.classIndex())
        return instance

    def __repr__(self):
        return (
            f"{self.__class__.__name__}("
            + f"\n    Schema({self.schema.dataset_name}),"
            + _features_to_string(self.x)
            + f"\n    y_index={self.y_index},"
            + f"\n    y_label='{self.y_label}'"
            + "\n)"
        )


class RegressionInstance(Instance):
    """An :class:`Instance` with a continuous target value.

    Most of the time, regression datastreams will automatically return instances
    for you with the target value. For example, the :class:`capymoa.datasets.Fried`
    dataset:

    >>> from capymoa.datasets import Fried
    ...
    >>> from capymoa.core import RegressionInstance
    >>> stream = Fried()
    >>> instance: RegressionInstance = stream.next_instance()
    >>> instance.y_value
    17.949
    >>> instance.x
    array([0.487, 0.072, 0.004, 0.833, 0.765, 0.6  , 0.132, 0.886, 0.073,
           0.342])

    """

    def __init__(
        self,
        schema: "Schema",
        instance: InstanceExample | tuple[FeatureVector, TargetValue],
    ) -> None:
        self._y_value: TargetValue | None = None
        if isinstance(instance, tuple):
            instance, self._y_value = instance
        super().__init__(schema, instance)

    @classmethod
    def from_array(
        cls, schema: "Schema", x: FeatureVector, y_value: TargetValue
    ) -> "RegressionInstance":
        """Creates a new regression instance from a schema, feature vector, and target value.

        This is useful in the rare cases you need to create custom regression instances
        from scratch. In most cases, your datastream will automatically create
        these for you.

        >>> from capymoa.stream import Schema
        ...
        >>> from capymoa.core import LabeledInstance
        >>> import numpy as np
        >>> schema = Schema.from_custom(
        ...     ["f1", "f2", "target"],
        ...     target="target",
        ...     name="CustomDataset",
        ... )
        >>> x = np.array([0.1, 0.2])
        >>> instance = RegressionInstance.from_array(schema, x, 0.5)
        >>> instance
        RegressionInstance(
            Schema(CustomDataset),
            x=[0.1 0.2],
            y_value=0.5
        )
        >>> instance.y_value
        0.5
        >>> instance.java_instance.toString()
        '0.1,0.2,0.5,'

        :param schema: A schema describing the datastream the instance belongs to.
        :param x: A vector of features :class:`numpy.ndarray` containing float values.
        :param y_value: A float value representing the target value or dependent variable.
        :raises ValueError: If the vector does not have one value for each feature
            in the schema.
        :return: A new :class:`RegressionInstance` object.
        """
        return cls(schema, (x, y_value))

    @property
    def y_value(self) -> TargetValue:
        """Returns the target value of the instance."""
        if self._y_value is not None:
            return self._y_value
        elif self._java_instance is not None:
            self._y_value = float(self.java_instance.getData().classValue())
            return self._y_value
        else:
            raise ValueError(f"{self.__class__.__name__} must have a y_value.")

    def __repr__(self):
        return (
            f"{self.__class__.__name__}("
            + f"\n    Schema({self.schema.dataset_name}),"
            + _features_to_string(self.x)
            + f"\n    y_value={self.y_value}"
            + "\n)"
        )

    def _set_y(self, instance: DenseInstance) -> DenseInstance:
        instance.setClassValue(self._y_value)
        return instance
