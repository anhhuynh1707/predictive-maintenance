"""Build serializable Spark ML preprocessing from the approved sensor fields."""

from pyspark.ml.feature import (
    Imputer,
    OneHotEncoder,
    SQLTransformer,
    StandardScaler,
    StringIndexer,
    VectorAssembler,
)
from pyspark.sql.types import DoubleType, IntegerType, StringType, StructField, StructType


FEATURE_INPUT_SCHEMA = StructType([
    StructField("product_type", StringType()),
    StructField("air_temperature_k", DoubleType()),
    StructField("process_temperature_k", DoubleType()),
    StructField("rotational_speed_rpm", IntegerType()),
    StructField("torque_nm", DoubleType()),
    StructField("tool_wear_min", IntegerType()),
])
FEATURE_INPUTS = tuple(FEATURE_INPUT_SCHEMA.fieldNames())
FEATURE_VECTOR_COL = "features"

DERIVED_INPUTS = ("temperature_difference_k", "mechanical_power_w", "torque_wear_nm_min")
ENGINEERING_SQL = """
SELECT *,
    process_temperature_k - air_temperature_k AS temperature_difference_k,
    torque_nm * rotational_speed_rpm * 2.0 * PI() / 60.0 AS mechanical_power_w,
    torque_nm * tool_wear_min AS torque_wear_nm_min
FROM __THIS__
"""


FEATURE_SETS = {
    "raw": (),
    **{f"raw_plus_{name}": (name,) for name in DERIVED_INPUTS},
    "engineered": DERIVED_INPUTS,
}


def selected_numeric_inputs(feature_set="raw"):
    """Approved numeric fields in vector order, including only the selected derived fields."""
    if feature_set not in FEATURE_SETS:
        raise ValueError(f"Unknown feature_set {feature_set!r}; choose from {tuple(FEATURE_SETS)}")
    return (*FEATURE_INPUTS[1:], *FEATURE_SETS[feature_set])


def feature_stages(feature_set="raw", *, scale=False):
    """Return fresh Spark stages to fit within a training fold and persist with its model."""
    numeric_inputs = list(selected_numeric_inputs(feature_set))
    stages = []
    if FEATURE_SETS[feature_set]:
        stages.append(SQLTransformer(statement=ENGINEERING_SQL))

    imputed = [f"{name}_imputed" for name in numeric_inputs]
    vector = "unscaled_features" if scale else FEATURE_VECTOR_COL
    stages.extend([
        Imputer(strategy="median", inputCols=numeric_inputs, outputCols=imputed),
        StringIndexer(
            inputCol="product_type", outputCol="product_type_index", handleInvalid="keep",
            stringOrderType="alphabetAsc",
        ),
        OneHotEncoder(
            inputCols=["product_type_index"], outputCols=["product_type_vector"], dropLast=False,
        ),
        VectorAssembler(inputCols=[*imputed, "product_type_vector"], outputCol=vector),
    ])
    if scale:
        stages.append(StandardScaler(
            inputCol=vector, outputCol=FEATURE_VECTOR_COL, withMean=True, withStd=True,
        ))
    return stages
