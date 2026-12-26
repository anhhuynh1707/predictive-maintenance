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


def feature_stages(feature_set="raw", *, scale=False):
    """Return fresh Spark stages to fit within a training fold and persist with its model."""
    if feature_set not in {"raw", "engineered"}:
        raise ValueError("feature_set must be 'raw' or 'engineered'")

    numeric_inputs = list(FEATURE_INPUTS[1:])
    stages = []
    if feature_set == "engineered":
        numeric_inputs.extend(DERIVED_INPUTS)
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
