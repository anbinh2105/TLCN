"""ML V1 tabular preprocessing contracts and versioned Train-only fitted states.

--check verifies metadata, hashes and Parquet schema only; it never fits.
--prepare-development-fit opts into nine Train/Validation preprocessing fits only.
LSTM history/normalization remain fail-closed pending a verified source contract.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
import platform
import tempfile
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd

from common import (
    PROJECT_ROOT, EXPERIMENT_ID, FEATURE_SETS, METADATA_COLUMNS,
    FEATURE_TIMESTAMP_REPRESENTATION, assert_train_only, get_feature_names,
    load_experiment, load_feature_selection, load_candidate_schema,
    require_split_access, validate_feature_names, validate_split_frame,
)

SAMPLE_COLUMNS = ["location_id", "forecast_origin", "horizon_hours",
                  "feature_cutoff_time", "target_time", "target_water_level",
                  "target_usable", "target_is_valid", "experiment_id", "split"]
KEYS = ["location_id", "forecast_origin", "horizon_hours"]
STEP6B_SPLIT_MANIFEST_SHA256 = "9ea34b2fdc6b32437585859c81ad6db5bbd6df6dab5381f5e65c213508d32cf0"
_ROW_VALIDATION_TOKEN = object()


def _scope(frame, *, fit=False):
    """Even direct low-level APIs reject Test/null/unknown scope before statistics."""
    if "split" not in frame.columns:
        raise ValueError("Preprocessing requires an explicit split column")
    if isinstance(frame, pd.DataFrame):
        if frame["split"].isna().any():
            raise ValueError("Null split cannot prove Train-only fitting/access")
        values = set(frame["split"].astype(str))
    else:
        values = {r["split"] for r in frame.select("split").distinct().collect()}
    if not values or None in values:
        raise ValueError("Empty/null preprocessing scope")
    if fit and values != {"train"}:
        raise ValueError(f"Fit requires Train only; got {values}")
    for split in values:
        require_split_access(split, purpose="preprocessing")
    if fit:
        return assert_train_only(frame)
    return None


def _target_guard(frame):
    """A target, when present, is checked but never used as an input or imputed."""
    if "target_water_level" not in frame.columns:
        return
    if isinstance(frame, pd.DataFrame):
        if not np.isfinite(pd.to_numeric(frame["target_water_level"], errors="raise").to_numpy(dtype=float)).all():
            raise ValueError("Target must already be finite; target imputation is prohibited")
        for name in ("target_usable", "target_is_valid"):
            if name in frame and not frame[name].eq(True).fillna(False).all():
                raise ValueError("Invalid target quality flag")
    else:
        from pyspark.sql import functions as F
        target = F.col("target_water_level").cast("double")
        bad = target.isNull() | F.isnan(target) | (F.abs(target) == F.lit(float("inf")))
        for name in ("target_usable", "target_is_valid"):
            if name in frame.columns:
                bad = bad | ~F.coalesce(F.col(name), F.lit(False))
        if frame.filter(bad).limit(1).count():
            raise ValueError("Target must already be valid and finite")


def _pandas_matrix(frame, names):
    validate_feature_names(names, frame.columns)
    matrix = frame.loc[:, names].to_numpy(dtype=np.float64, na_value=np.nan)
    if np.isinf(matrix).any():
        raise ValueError("Predictors contain +/-Infinity; only null/NaN are imputable")
    return matrix


def _train_columns(matrix, names):
    missing = np.isnan(matrix)
    all_null = [n for i,n in enumerate(names) if missing[:,i].all()]
    if all_null:
        raise ValueError(f"Cannot fit all-missing Train features: {all_null}")
    constants = [n for i,n in enumerate(names) if np.unique(matrix[~missing[:,i],i]).size == 1]
    return missing.sum(axis=0).tolist(), constants


def _indicator_features(names, counts):
    """Learned only from ordered Train missing counts, never transform input."""
    return [name for name,count in zip(names,counts) if count>0]


def _indicator_indices(names, selected):
    return [names.index(name) for name in selected]


def _validation_only_missing(matrix,names,selected,split):
    if split!="validation":return {"validation_only_missing_features":[],"validation_only_missing_cells":0}
    positions=[i for i,name in enumerate(names) if name not in selected]
    counts=np.isnan(matrix[:,positions]).sum(axis=0)
    return {"validation_only_missing_features":[names[i] for i,count in zip(positions,counts) if count>0],
            "validation_only_missing_cells":int(counts.sum())}


class MedianScalerPreprocessor:
    """Exact Train median; Train-selected indicators and numeric StandardScaler.

    Constant columns are retained (StandardScaler uses unit scale for them).
    Only predictors missing in Train receive indicators; schema stays frozen.
    """
    def __init__(self, feature_names: Iterable[str], *, scale: bool,
                 missing_indicators: bool = True):
        self.feature_names = validate_feature_names(feature_names)
        self.scale = bool(scale)
        self.missing_indicators = bool(missing_indicators)
        self._reset()

    def _reset(self):
        self.imputer = self.scaler = None
        self.fit_rows_ = self.fit_split_ = None
        self.missing_counts_ = self.constant_features_ = None
        self.indicator_feature_names_ = None
        self.feature_order_ = list(self.feature_names)

    def fit(self, train_frame):
        self._reset()
        rows = _scope(train_frame, fit=True)
        _target_guard(train_frame)
        matrix = _pandas_matrix(train_frame, self.feature_names)
        counts, constants = _train_columns(matrix, self.feature_names)
        from sklearn.impute import SimpleImputer
        from sklearn.preprocessing import StandardScaler
        imputer = SimpleImputer(strategy="median", add_indicator=False, keep_empty_features=True)
        values = imputer.fit_transform(matrix)
        scaler = StandardScaler().fit(values) if self.scale else None
        self.imputer, self.scaler = imputer, scaler
        self.fit_rows_, self.fit_split_ = rows, "train"
        self.missing_counts_, self.constant_features_ = counts, constants
        self.indicator_feature_names_ = _indicator_features(self.feature_names,counts) if self.missing_indicators else []
        self.feature_order_ = list(self.feature_names)+[f"{name}__missing" for name in self.indicator_feature_names_]
        return self

    def transform(self, frame):
        if self.imputer is None or self.fit_split_ != "train":
            raise RuntimeError("Fit safely on Train before transform")
        _scope(frame)
        _target_guard(frame)
        matrix = _pandas_matrix(frame, self.feature_names)
        values = self.imputer.transform(matrix)
        if self.scaler is not None:
            values = self.scaler.transform(values)
        if self.missing_indicators:
            positions=_indicator_indices(self.feature_names,self.indicator_feature_names_)
            values = np.concatenate([values, np.isnan(matrix[:,positions]).astype(float)], axis=1)
        if len(values) != len(frame) or not np.isfinite(values).all():
            raise ValueError("Transform changed rows or produced non-finite predictors")
        return values

    def fit_transform(self, frame):
        return self.fit(frame).transform(frame)


class XGBoostNativePreprocessor:
    """Future alternative: native NaN + Train-selected indicators, no scaling."""
    def __init__(self, feature_names: Iterable[str]):
        self.feature_names = validate_feature_names(feature_names)
        self.feature_order_ = list(self.feature_names)
        self.indicator_feature_names_ = None
        self.fit_rows_ = self.fit_split_ = None
        self.missing_counts_ = self.constant_features_ = None

    def fit(self, train_frame):
        self.fit_split_ = self.fit_rows_ = None
        self.missing_counts_ = self.constant_features_ = None
        self.indicator_feature_names_ = None
        self.feature_order_ = list(self.feature_names)
        rows = _scope(train_frame, fit=True)
        _target_guard(train_frame)
        counts, constants = _train_columns(_pandas_matrix(train_frame, self.feature_names), self.feature_names)
        self.fit_rows_, self.fit_split_ = rows, "train"
        self.missing_counts_, self.constant_features_ = counts, constants
        self.indicator_feature_names_ = _indicator_features(self.feature_names,counts)
        self.feature_order_ = list(self.feature_names)+[f"{name}__missing" for name in self.indicator_feature_names_]
        return self

    def transform(self, frame):
        if self.fit_split_ != "train":
            raise RuntimeError("Fit safely on Train before transform")
        _scope(frame)
        _target_guard(frame)
        matrix = _pandas_matrix(frame, self.feature_names)
        # Keep float64: no silent overflow introduced by casting finite values.
        positions=_indicator_indices(self.feature_names,self.indicator_feature_names_)
        values = np.concatenate([matrix, np.isnan(matrix[:,positions]).astype(float)], axis=1)
        return pd.DataFrame(values, columns=self.feature_order_, index=frame.index)


class SparkMedianPreprocessor:
    """Exact continuous 0.5 percentile, averaging the middle pair for even N.

    No approxQuantile/Imputer approximate rank median. The same definition as
    numpy/sklearn median is required. relative_error must be zero.
    """
    def __init__(self, feature_names: Iterable[str], *, output_col="features",
                 relative_error: float = 0.0):
        self.feature_names = validate_feature_names(feature_names)
        if relative_error != 0:
            raise ValueError("Only exact continuous median is permitted; relative_error must be zero")
        if output_col in SAMPLE_COLUMNS or output_col in self.feature_names:
            raise ValueError("Vector output cannot overwrite sample/target/raw predictor")
        self.relative_error = relative_error
        self.output_col = output_col
        self.input_cols_ = [f"__prep_input_{i}" for i in range(len(self.feature_names))]
        self.imputed_cols_ = [f"__prep_median_{i}" for i in range(len(self.feature_names))]
        self.indicator_cols_ = []
        self.indicator_feature_names_ = None
        self.feature_order_ = list(self.feature_names)
        self.imputer_model = self.assembler = None
        self.medians_ = None
        self.fit_rows_ = self.fit_split_ = None
        self.missing_counts_ = self.constant_features_ = None

    def _check(self, frame):
        from pyspark.sql import functions as F
        validate_feature_names(self.feature_names, frame.columns)
        aliases = self.input_cols_ + self.imputed_cols_ + self.indicator_cols_ + [self.output_col]
        if set(aliases) & set(frame.columns):
            raise ValueError("Reserved preprocessing columns already exist")
        bad = F.lit(False)
        for name in self.feature_names:
            numeric = F.col(name).cast("double")
            bad = bad | (F.abs(numeric) == F.lit(float("inf")))
        if frame.filter(bad).limit(1).count():
            raise ValueError("Predictors contain Infinity")
        _target_guard(frame)

    def _numeric_input(self, frame):
        from pyspark.sql import functions as F
        out = frame
        for source, alias in zip(self.feature_names, self.input_cols_):
            numeric = F.col(source).cast("double")
            out = out.withColumn(alias, F.when(numeric.isNull() | F.isnan(numeric),
                                             F.lit(float("nan"))).otherwise(numeric))
        return out

    def fit(self, train_frame):
        from pyspark.sql import functions as F
        self.imputer_model = self.assembler = None
        self.medians_ = None
        self.fit_rows_ = self.fit_split_ = None
        self.missing_counts_ = self.constant_features_ = None
        self.indicator_feature_names_ = None
        self.indicator_cols_ = []
        self.feature_order_ = list(self.feature_names)
        rows = _scope(train_frame, fit=True)
        self._check(train_frame)
        expr = []
        for i,n in enumerate(self.feature_names):
            value = F.col(n).cast("double")
            absent = value.isNull() | F.isnan(value)
            expr += [F.sum(F.when(absent,1).otherwise(0)).alias(f"m{i}"),
                     F.countDistinct(F.when(~absent,value)).alias(f"u{i}"),
                     F.percentile(F.when(~absent,value),F.lit(0.5)).alias(f"median{i}")]
        stats = train_frame.agg(*expr).first().asDict()
        counts = [int(stats[f"m{i}"]) for i in range(len(self.feature_names))]
        if any(n >= rows for n in counts):
            raise ValueError("Cannot fit all-missing Train predictor")
        constants = [n for i,n in enumerate(self.feature_names) if stats[f"u{i}"] == 1]
        medians = np.asarray([stats[f"median{i}"] for i in range(len(self.feature_names))],dtype=np.float64)
        if not np.isfinite(medians).all():
            raise ValueError("Exact Train medians are not finite")
        self.medians_, self.fit_rows_, self.fit_split_ = medians, rows, "train"
        self.missing_counts_, self.constant_features_ = counts, constants
        self.indicator_feature_names_ = _indicator_features(self.feature_names,counts)
        self.indicator_cols_ = [f"__ml_missing_{i}" for i in range(len(self.indicator_feature_names_))]
        self.feature_order_ = list(self.feature_names)+[f"{name}__missing" for name in self.indicator_feature_names_]
        return self

    def transform(self, frame):
        from pyspark.ml.feature import VectorAssembler
        from pyspark.ml.functions import vector_to_array
        from pyspark.sql import functions as F
        if self.medians_ is None or self.fit_split_ != "train":
            raise RuntimeError("Fit safely on Train before transform")
        _scope(frame)
        self._check(frame)
        before = frame.count()
        out = frame
        for source,alias,median in zip(self.feature_names,self.imputed_cols_,self.medians_):
            value=F.col(source).cast("double")
            out=out.withColumn(alias,F.when(value.isNull()|F.isnan(value),F.lit(float(median))).otherwise(value))
        for source, alias in zip(self.indicator_feature_names_, self.indicator_cols_):
            value = F.col(source).cast("double")
            out = out.withColumn(alias, F.when(value.isNull() | F.isnan(value),1.0).otherwise(0.0))
        if self.assembler is None:
            self.assembler = VectorAssembler(inputCols=self.imputed_cols_+self.indicator_cols_,
                                             outputCol=self.output_col, handleInvalid="error")
        out = self.assembler.transform(out)
        bad = F.exists(vector_to_array(self.output_col),
                       lambda v: v.isNull() | F.isnan(v) | (F.abs(v) == F.lit(float("inf"))))
        if out.count() != before or out.filter(bad).limit(1).count():
            raise ValueError("Spark transform changed cohort or produced non-finite predictors")
        return out


@dataclass(frozen=True)
class PreprocessingContract:
    project_root: Path
    experiment_id: str
    feature_set: str
    horizon: int
    feature_names: tuple[str, ...]
    columns: tuple[str, ...]
    config: dict
    split_manifest: dict
    split_manifest_sha256: str


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def resolve_preprocessing_contract(project_root=PROJECT_ROOT, *, experiment_id=EXPERIMENT_ID,
                                   feature_set="minimal", horizon=1):
    """Read operational metadata only. No Parquet values or learned statistics."""
    root = Path(project_root).resolve()
    config, selection = load_experiment(root), load_feature_selection(root)
    names = get_feature_names(selection, experiment_id, feature_set, horizon, project_root=root)
    schema = load_candidate_schema(selection, root)
    path = root / "ml/data/splits/_split_manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    from split_dataset import split_plan, output_columns
    from build_features import _make_feature_metadata
    definitions, _, _ = _make_feature_metadata()
    all_names = get_feature_names(selection, experiment_id, "extended", horizon,
                                 candidate_columns=schema["candidate_columns"])
    columns = output_columns(all_names, definitions)
    if (manifest.get("schema_version") != 1 or manifest.get("experiment_id") != experiment_id
            or manifest.get("test_included") is not False or manifest.get("validation_status") != "PASS"
            or manifest.get("timestamp_representation") != FEATURE_TIMESTAMP_REPRESENTATION
            or manifest.get("business_timezone") != "Asia/Ho_Chi_Minh"
            or manifest.get("split_assignment") != "target_time"
            or manifest.get("columns") != columns):
        raise ValueError("Invalid/stale ML V1 split contract")
    if config["experiment_id"] != experiment_id:
        raise ValueError("Experiment identity mismatch")
    for feature_set_name in FEATURE_SETS:
        expected = get_feature_names(selection, experiment_id, feature_set_name, horizon,
                                     candidate_columns=schema["candidate_columns"])
        if manifest.get("feature_sets", {}).get(feature_set_name) != expected:
            raise ValueError("Split and selected feature order disagree")
    expected_paths = {p.relative_to(root/"ml/data/splits").as_posix()
                      for p in split_plan(root/"ml/data/splits", experiment_id).values()}
    if set(manifest.get("datasets", {})) != expected_paths:
        raise ValueError("Exactly six development dataset paths are required")
    # Never follow arbitrary manifest paths (especially Test paths) to hash files.
    for relative, digest in manifest.get("output_sha256", {}).items():
        p = Path(relative)
        if p.is_absolute() or ".." in p.parts or p.parent.as_posix() not in expected_paths:
            raise ValueError("Output checksum path outside six development datasets")
        if not isinstance(digest,str) or len(digest)!=64:
            raise ValueError("Invalid output checksum")
    if not manifest.get("output_sha256"):
        raise ValueError("Split output checksums are required")
    for relative, field in [("ml/config/experiment.yaml","config_sha256"),
                            ("ml/reports/feature_selection/selected_features.yaml","feature_manifest_sha256")]:
        if _sha(root/relative) != manifest.get(field):
            raise ValueError("Config/feature manifest changed since split generation")
    return PreprocessingContract(root,experiment_id,feature_set,horizon,tuple(names),tuple(columns),
                                 config,manifest,_sha(path))


def preprocessing_split_path(contract, split):
    require_split_access(split,purpose="preprocessing",project_root=contract.project_root)
    return contract.project_root/"ml/data/splits"/contract.experiment_id/split/f"horizon_{contract.horizon}h"


def _require_published_manifest(contract):
    """Pinned, previously verified Step 6B evidence; no user-selected trust hash."""
    path=contract.project_root/"ml/data/splits/_split_manifest.json"
    raw=path.read_bytes()
    digest=hashlib.sha256(raw).hexdigest()
    if digest!=STEP6B_SPLIT_MANIFEST_SHA256 or contract.split_manifest_sha256!=digest:
        raise PermissionError("Cannot prove requested development interval: INT96 requires the verified Step 6B manifest SHA-256")
    if json.loads(raw)!=contract.split_manifest or contract.experiment_id!=EXPERIMENT_ID:
        raise ValueError("Resolved contract differs from authenticated manifest")
    from common import split_interval
    from split_dataset import split_plan
    split_root=contract.project_root/"ml/data/splits"
    paths=split_plan(split_root)
    expected={p.relative_to(split_root).as_posix() for p in paths.values()}
    if (set(contract.split_manifest["datasets"])!=expected
            or contract.split_manifest.get("validation_status")!="PASS"
            or contract.split_manifest.get("test_included") is not False):
        raise ValueError("Published manifest is not a verified six-dataset development handoff")
    for (split,h),path in paths.items():
        info=contract.split_manifest["datasets"][path.relative_to(split_root).as_posix()]
        start,end=split_interval(contract.config,EXPERIMENT_ID,split)
        if (info.get("split")!=split or info.get("horizon_hours")!=h
                or info.get("interval")!=[str(start),str(end)]
                or type(info.get("rows")) is not int or info["rows"]<=0):
            raise ValueError("Published split interval/identity evidence is missing or inconsistent")
    recorded=contract.split_manifest.get("code_sha256",{})
    if set(recorded)!={"common.py","split_dataset.py"}:
        raise ValueError("Missing Step 6B implementation evidence")
    for name,digest in recorded.items():
        if _sha(contract.project_root/"ml/src"/name)!=digest:
            raise ValueError("Step 6B split implementation changed")


@dataclass(frozen=True)
class DevelopmentPreflight:
    project_root: Path
    manifest_sha256: str
    rows: dict
    _token: object


def _require_row_preflight(contract, preflight):
    """A receipt is issued only after ALL six partitions and cross-split checks."""
    if contract.split_manifest_sha256!=STEP6B_SPLIT_MANIFEST_SHA256:
        return  # Existing footer-bounded fixtures/path A retain their contract.
    _require_published_manifest(contract)
    if (not isinstance(preflight,DevelopmentPreflight)
            or preflight._token is not _ROW_VALIDATION_TOKEN
            or preflight.project_root!=contract.project_root
            or preflight.manifest_sha256!=contract.split_manifest_sha256
            or set(preflight.rows)!=set(contract.split_manifest["datasets"])):
        raise PermissionError("All six published datasets need full Spark row-level preflight before reading for fit")
    if any(preflight.rows[k]!=v["rows"] for k,v in contract.split_manifest["datasets"].items()):
        raise ValueError("Row-validation receipt cohort mismatch")


def verify_split_integrity(contract, split):
    """Hash only the requested development partition, then inspect its footers."""
    require_split_access(split,purpose="preprocessing",project_root=contract.project_root)
    import pyarrow as pa
    import pyarrow.parquet as pq
    root=contract.project_root
    if _sha(root/"ml/data/splits/_split_manifest.json") != contract.split_manifest_sha256:
        raise ValueError("Split manifest changed after contract resolution")
    if contract.split_manifest_sha256==STEP6B_SPLIT_MANIFEST_SHA256:
        _require_published_manifest(contract)
    for relative,field in [("ml/config/experiment.yaml","config_sha256"),
                           ("ml/reports/feature_selection/selected_features.yaml","feature_manifest_sha256")]:
        if _sha(root/relative)!=contract.split_manifest[field]:
            raise ValueError("Config/feature manifest changed after resolution")
    path=preprocessing_split_path(contract,split)
    split_root=(root/"ml/data/splits").resolve()
    if not path.resolve().is_relative_to(split_root) or path.resolve()!=path or path.is_symlink():
        raise PermissionError("Split directory resolves outside its protected layout")
    rel=path.relative_to(root/"ml/data/splits").as_posix()
    expected={p:d for p,d in contract.split_manifest["output_sha256"].items() if Path(p).parent.as_posix()==rel}
    actual={p.relative_to(root/"ml/data/splits").as_posix():p for p in path.rglob("*") if p.is_file()}
    if not expected or set(actual)!=set(expected) or not (path/"_SUCCESS").is_file():
        raise ValueError("Missing/extra files in requested split")
    for key,file in actual.items():
        if not file.resolve().is_relative_to(path.resolve()) or file.is_symlink():
            raise PermissionError("Split file resolves outside dataset")
        if _sha(file)!=expected[key]:
            raise ValueError("Split output checksum mismatch")
    from common import split_interval
    start,end=split_interval(contract.config,contract.experiment_id,split)
    total=0
    needs_attestation=False
    for file in sorted(path.glob("*.parquet")):
        footer=pq.ParquetFile(file)
        if footer.schema_arrow.names!=list(contract.columns):
            raise ValueError("Split Parquet columns/order differ from contract")
        for name in tuple(contract.split_manifest["feature_sets"]["extended"])+("target_water_level",):
            typ=footer.schema_arrow.field(name).type
            if not (pa.types.is_integer(typ) or pa.types.is_floating(typ)):
                raise ValueError("Predictor/target type is not numeric")
        for name in ("target_is_valid","target_usable"):
            if not pa.types.is_boolean(footer.schema_arrow.field(name).type):
                raise ValueError("Target validity flag must be boolean")
        for name in ("forecast_origin","feature_cutoff_time","target_time"):
            typ=footer.schema_arrow.field(name).type
            if not pa.types.is_timestamp(typ) or typ.tz not in (None,"UTC"):
                raise ValueError("Unexpected business wall-clock timestamp representation")
        for name in contract.columns:
            typ=footer.schema_arrow.field(name).type
            if name.endswith("_provenance"):
                if "_roll_" in name:
                    if not pa.types.is_list(typ):raise ValueError("Rolling Tide provenance must be a list")
                    typ=typ.value_type
                if not pa.types.is_struct(typ):raise ValueError("Tide provenance must be a struct")
                required={"source_time","quality_flag","is_recovered","recovery_method","present","usable","value_valid"}
                if not required<=set(typ.names):raise ValueError("Missing mandatory Tide provenance fields")
                if not pa.types.is_timestamp(typ.field("source_time").type):raise ValueError("Tide source_time must be a timestamp")
                for flag in ("is_recovered","present","usable","value_valid"):
                    if not pa.types.is_boolean(typ.field(flag).type):raise ValueError("Invalid Tide provenance boolean type")
            elif name.endswith("_source_date") and not pa.types.is_date(typ):
                raise ValueError("Discharge source date type mismatch")
        total+=footer.metadata.num_rows
        idx=footer.schema.names.index("target_time")
        for i in range(footer.metadata.num_row_groups):
            group=footer.metadata.row_group(i)
            if group.num_rows==0:continue
            stats=group.column(idx).statistics
            if stats is None or not stats.has_min_max:
                if group.column(idx).physical_type!="INT96":
                    raise PermissionError("Missing footer bounds for a non-INT96 input")
                needs_attestation=True
                continue
            lo,hi=(pd.Timestamp(v).tz_localize(None) for v in (stats.min,stats.max))
            if lo<start or hi>=end:
                raise PermissionError("Split row group crosses its allowed development interval")
    info=contract.split_manifest["datasets"][rel]
    if info["split"]!=split or info["horizon_hours"]!=contract.horizon or total!=info["rows"] or total==0:
        raise ValueError("Split identity/footer row count differs from manifest")
    if needs_attestation:
        _require_published_manifest(contract)
    # No value scan until physical roster/schema/interval evidence AND all hashes pass.
    return path


def validate_preprocessing_frame(frame, contract, split):
    """Same valid-target cohort for every feature set; no complete-case filtering."""
    require_split_access(split,purpose="preprocessing",project_root=contract.project_root)
    if list(frame.columns)!=list(contract.columns):
        raise ValueError("Full split schema/feature order differs from manifest")
    _scope(frame)
    _target_guard(frame)
    if isinstance(frame,pd.DataFrame):
        result=validate_split_frame(frame,config=contract.config,experiment_id=contract.experiment_id,
                                    split=split,horizon=contract.horizon,feature_names=contract.feature_names)
        if frame[KEYS+["target_time","feature_cutoff_time"]].isna().any().any():
            raise ValueError("Null sample keys/timestamps")
        if frame.empty:raise ValueError("Empty preprocessing cohort")
        _pandas_matrix(frame,list(contract.feature_names))
        return result["rows"]
    from pyspark.sql import functions as F
    from split_dataset import validate_candidates
    from build_features import _make_feature_metadata
    from common import split_interval
    definitions,_,_= _make_feature_metadata()
    req=dict(columns=list(contract.columns),config=contract.config,definitions=definitions,
             feature_sets=contract.split_manifest["feature_sets"],
             intervals={s:split_interval(contract.config,contract.experiment_id,s) for s in ("train","validation")})
    validate_candidates(frame,req)
    _target_guard(frame)
    start,end=split_interval(contract.config,contract.experiment_id,split)
    from split_dataset import _clock_literal
    if frame.filter((F.col("split")!=split)|F.col("split").isNull()
                    |F.col("horizon_hours").isNull()|(F.col("horizon_hours")!=contract.horizon)
                    |(F.col("target_time")<_clock_literal(start))|(F.col("target_time")>=_clock_literal(end))).limit(1).count():
        raise ValueError("Split/frame scope mismatch")
    def invalid_trace(trace):
        supported=trace.quality_flag.isin("OBSERVED","RECOVERED")
        recovered=F.coalesce(trace.quality_flag=="RECOVERED",F.lit(False))
        has_method=F.coalesce(F.length(F.trim(trace.recovery_method))>0,F.lit(False))
        consistent=trace.is_recovered.isNotNull() & (trace.is_recovered==recovered) & (has_method==recovered)
        valid=F.coalesce(trace.value_valid,F.lit(False))
        return (F.coalesce(supported & ~F.coalesce(consistent,F.lit(False)),F.lit(False))
                | (valid & ~F.coalesce(supported & consistent & trace.usable,F.lit(False))))
    bad_trace=F.lit(False)
    for name in contract.split_manifest["feature_sets"]["extended"]:
        definition=definitions[name];column=definition.get("provenance_column")
        if not column:continue
        value=F.col(name).cast("double")
        finite=value.isNotNull() & ~F.isnan(value) & (F.abs(value)!=F.lit(float("inf")))
        trace=F.col(column)
        if "full_window_hours" in definition:
            bad_trace=bad_trace | F.coalesce(F.exists(trace,invalid_trace),F.lit(False))
            bad_trace=bad_trace | (finite & ~F.coalesce(F.forall(trace,lambda item: item.value_valid & item.usable),F.lit(False)))
        else:
            bad_trace=bad_trace | invalid_trace(trace)
            bad_trace=bad_trace | (finite!=F.coalesce(trace.value_valid,F.lit(False)))
    if frame.filter(bad_trace).limit(1).count():
        raise ValueError("Tide quality/recovery/provenance consistency failed")
    count=frame.count()
    if count==0:raise ValueError("Empty preprocessing cohort")
    return count


def load_preprocessing_split(contract, split, *, spark=None, preflight=None):
    """Explicit read API, guarded before any read; no fit, no sample truncation."""
    path=verify_split_integrity(contract,split)
    _require_row_preflight(contract,preflight)
    if spark is None:
        frame=pd.read_parquet(path)
    else:
        frame=spark.read.parquet(str(path))
    rows=validate_preprocessing_frame(frame,contract,split)
    relative=path.relative_to(contract.project_root/"ml/data/splits").as_posix()
    if rows!=contract.split_manifest["datasets"][relative]["rows"]:
        raise ValueError("Read changed declared cohort size")
    return frame


def prepare_row_preflight(project_root):
    """Authenticate the pinned handoff and ALL six file sets before any scan."""
    root=Path(project_root).resolve()
    if _sha(root/"ml/data/splits/_split_manifest.json")!=STEP6B_SPLIT_MANIFEST_SHA256:
        raise PermissionError("Preflight requires the authenticated Step 6B manifest SHA-256")
    config=load_experiment(root)
    if config["migration"]["execution_ready"] is not False:
        raise PermissionError("Development preflight requires execution_ready=false")
    contracts={};paths={}
    for h in (1,3,6):
        contract=resolve_preprocessing_contract(root,feature_set="extended",horizon=h)
        _require_published_manifest(contract)
        for split in ("train","validation"):
            paths[(split,h)]=verify_split_integrity(contract,split)
            contracts[(split,h)]=contract
    # Refuse extra split/horizon directories without reading their contents.
    experiment=root/"ml/data/splits"/EXPERIMENT_ID
    if {p.name for p in experiment.iterdir()}!={"train","validation"}:
        raise ValueError("Unexpected experiment split layout")
    for split in ("train","validation"):
        if {p.name for p in (experiment/split).iterdir()}!={"horizon_1h","horizon_3h","horizon_6h"}:
            raise ValueError("Unexpected horizon layout")
    return root,contracts,paths


def preflight_development_splits(project_root, *, spark):
    """Validate every record; no filtering, fitting, transformation or writes."""
    root,contracts,paths=prepare_row_preflight(project_root)
    if spark.conf.get("spark.sql.session.timeZone")!="UTC":
        raise ValueError("Full preflight requires UTC Spark session for VN wall-clock columns")
    from pyspark.sql import functions as F
    counts={};key_frames={}
    for (split,h),path in paths.items():
        contract=contracts[(split,h)]
        verify_split_integrity(contract,split)  # Recheck checksum immediately before read.
        frame=spark.read.parquet(str(path))
        rows=validate_preprocessing_frame(frame,contract,split)
        relative=path.relative_to(root/"ml/data/splits").as_posix()
        if rows!=contract.split_manifest["datasets"][relative]["rows"]:
            raise ValueError("Full scan row count differs from authenticated handoff")
        counts[relative]=rows
        key_frames[(split,h)]=frame.select(*KEYS)
        missing=F.lit(False)
        for name in contract.split_manifest["feature_sets"]["extended"]:
            missing=missing|F.col(name).isNull()|F.isnan(F.col(name).cast("double"))
        missing_rows=frame.filter(missing).count()
        print(f"PASS: full row-level validation split={split} horizon={h}h rows={rows} rows_with_missing_predictor={missing_rows}; no rows dropped",flush=True)
    for h in (1,3,6):
        if key_frames[("train",h)].join(key_frames[("validation",h)],KEYS,"inner").limit(1).count():
            raise ValueError("Duplicate keys across Train/Validation")
    first=next(iter(contracts.values()))
    print("PASS: all six datasets and cross-split keys validated; no fit/transform/artifact writes",flush=True)
    return DevelopmentPreflight(root,first.split_manifest_sha256,counts,_ROW_VALIDATION_TOKEN)


@dataclass
class PreprocessedBatch:
    frame: Any
    raw_feature_names: tuple[str,...]
    predictor_order: tuple[str,...]
    audit: dict


def assert_paired_cohort(first, second):
    """Compare keys AND associated targets, independent of feature missingness."""
    a,b=first.frame,second.frame
    fields=SAMPLE_COLUMNS
    if isinstance(a,pd.DataFrame) and isinstance(b,pd.DataFrame):
        if a[KEYS].duplicated().any() or b[KEYS].duplicated().any():
            raise ValueError("Duplicate paired keys")
        left=a[fields].sort_values(KEYS).reset_index(drop=True)
        right=b[fields].sort_values(KEYS).reset_index(drop=True)
        if not left.equals(right):raise ValueError("Paired cohorts/targets differ")
    else:
        from pyspark.sql import functions as F
        for frame in (a,b):
            if frame.groupBy(*KEYS).count().filter(F.col("count")>1).limit(1).count():
                raise ValueError("Duplicate paired keys")
        if a.select(*fields).exceptAll(b.select(*fields)).limit(1).count() or b.select(*fields).exceptAll(a.select(*fields)).limit(1).count():
            raise ValueError("Paired cohorts/targets differ")
    return True


class TabularPreprocessing:
    """Manifest-bound tabular API. Explicit policy, train-only learned state.

    FittedTabularState is the single versioned serialization contract for 7B.
    """
    def __init__(self, contract, *, model, missing_policy, spark_median_relative_error=0.0):
        self.contract=contract
        self.model=model
        self.missing_policy=missing_policy
        self.fit_identity_=None
        names=contract.feature_names
        if model=="lstm":
            raise NotImplementedError("LSTM window/masks/source/static contract pending")
        if model not in ("random_forest","xgboost","svr","mlp"):
            raise ValueError("Unknown model")
        if missing_policy=="native_nan_indicators":
            if model!="xgboost":raise ValueError("Native NaN policy is supported only for XGBoost")
            self.engine=XGBoostNativePreprocessor(names)
        elif missing_policy=="median_indicators":
            self.engine=(SparkMedianPreprocessor(names,relative_error=spark_median_relative_error)
                         if model=="random_forest" else MedianScalerPreprocessor(names,scale=model in ("svr","mlp")))
        else:
            raise ValueError("Choose explicit median_indicators or native_nan_indicators policy")

    def fit(self, train, *, preflight=None):
        self.fit_identity_=None
        _require_row_preflight(self.contract,preflight)
        validate_preprocessing_frame(train,self.contract,"train")
        if (self.model=="random_forest")==isinstance(train,pd.DataFrame):
            raise TypeError("RF requires Spark; XGBoost/SVR/MLP require pandas")
        self.engine.fit(train)
        self.fit_identity_=(self.contract.experiment_id,self.contract.feature_set,self.contract.horizon,
                            self.contract.split_manifest_sha256,tuple(self.engine.feature_names))
        return self

    def transform(self, frame, *, split):
        expected=(self.contract.experiment_id,self.contract.feature_set,self.contract.horizon,
                  self.contract.split_manifest_sha256,tuple(self.contract.feature_names))
        if self.fit_identity_!=expected:
            raise RuntimeError("No fitted state for this experiment/set/horizon/cohort contract")
        if tuple(self.engine.feature_names)!=self.contract.feature_names:
            raise RuntimeError("Fitted preprocessing feature order changed")
        if (self.model=="random_forest")==isinstance(frame,pd.DataFrame):
            raise TypeError("Transform backend differs from fitted model contract")
        before=validate_preprocessing_frame(frame,self.contract,split)
        if isinstance(frame,pd.DataFrame):
            matrix=_pandas_matrix(frame,list(self.contract.feature_names))
            absent=np.isnan(matrix)
            values=self.engine.transform(frame)
            if isinstance(values,pd.DataFrame):values=values.to_numpy()
            out=pd.concat([frame[SAMPLE_COLUMNS].copy(),
                           pd.DataFrame(values,index=frame.index,columns=self.engine.feature_order_)],axis=1)
            if len(out)!=before or not out[SAMPLE_COLUMNS].equals(frame[SAMPLE_COLUMNS]):
                raise ValueError("Transform changed keys/targets/row alignment")
            cells=int(absent.sum());missing_rows=int(absent.any(axis=1).sum())
            remaining=int(np.isnan(values).sum())
            validation_missing=_validation_only_missing(matrix,list(self.contract.feature_names),
                                                       self.engine.indicator_feature_names_,split)
        else:
            from pyspark.sql import functions as F
            missing=F.lit(False);cell_count=F.lit(0)
            for name in self.contract.feature_names:
                absent=F.col(name).isNull()|F.isnan(F.col(name).cast("double"))
                missing=missing|absent;cell_count=cell_count+F.when(absent,1).otherwise(0)
            stats=frame.agg(F.sum(F.when(missing,1).otherwise(0)).alias("rows"),
                            F.sum(cell_count).alias("cells")).first()
            missing_rows,cells=int(stats["rows"] or 0),int(stats["cells"] or 0)
            validation_missing={"validation_only_missing_features":[],"validation_only_missing_cells":0}
            if split=="validation":
                untracked=[name for name in self.contract.feature_names if name not in self.engine.indicator_feature_names_]
                if untracked:
                    counts=frame.agg(*[F.sum(F.when(F.col(name).isNull()|F.isnan(F.col(name).cast("double")),1).otherwise(0)).alias(f"m{i}")
                                       for i,name in enumerate(untracked)]).first()
                    validation_missing={"validation_only_missing_features":[name for i,name in enumerate(untracked) if counts[f"m{i}"]],
                                        "validation_only_missing_cells":sum(int(counts[f"m{i}"] or 0) for i in range(len(untracked)))}
            transformed=self.engine.transform(frame)
            out=transformed.select(*SAMPLE_COLUMNS,self.engine.output_col)
            if out.count()!=before or frame.select(*SAMPLE_COLUMNS).exceptAll(out.select(*SAMPLE_COLUMNS)).limit(1).count() or out.select(*SAMPLE_COLUMNS).exceptAll(frame.select(*SAMPLE_COLUMNS)).limit(1).count():
                raise ValueError("Spark transform changed keys/targets/cohort")
            remaining=0
        return PreprocessedBatch(out,tuple(self.contract.feature_names),tuple(self.engine.feature_order_),
                                 dict(rows_before=before,rows_after=before,input_missing_rows=missing_rows,
                                      input_missing_cells=cells,
                                      imputed_cells=cells if self.missing_policy=="median_indicators" else 0,
                                      remaining_missing_cells=remaining,fit_split="train",
                                      output_all_finite=remaining==0,**validation_missing))




STATE_VERSION = 2
TABULAR_MODELS = ("random_forest","xgboost","svr","mlp")
ROUNDTRIP_RTOL = 1e-12
ROUNDTRIP_ATOL = 1e-12
STATE_POLICY = {
    "median":"exact_0.5_continuous_percentile_mean_of_middle_pair",
    "missing":"null_nan_only_reject_infinity_all_missing_train",
    "indicators":"train_missing_predictors_only_manifest_order_original_mask_binary_unscaled",
    "numeric_scaler":"standard_scaler_train_imputed_numeric_only_ddof0",
    "model_scaling":{"random_forest":False,"xgboost":False,"svr":True,"mlp":True},
    "target":"never_imputed_or_scaled",
    "roundtrip_rtol":ROUNDTRIP_RTOL,"roundtrip_atol":ROUNDTRIP_ATOL,
}


def _state_digest(payload):
    value={k:v for k,v in payload.items() if k!="payload_sha256"}
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()


def _state_provenance(contract):
    root=contract.project_root
    if _sha(root/"ml/data/splits/_split_manifest.json")!=contract.split_manifest_sha256:
        raise ValueError("Split manifest changed after contract resolution")
    for relative,field in [("ml/config/experiment.yaml","config_sha256"),
                           ("ml/reports/feature_selection/selected_features.yaml","feature_manifest_sha256")]:
        if _sha(root/relative)!=contract.split_manifest[field]:
            raise ValueError("Frozen preprocessing inputs changed")
    return {
        "config_sha256":_sha(root/"ml/config/experiment.yaml"),
        "feature_manifest_sha256":_sha(root/"ml/reports/feature_selection/selected_features.yaml"),
        "split_manifest_sha256":_sha(root/"ml/data/splits/_split_manifest.json"),
        "implementation_sha256":{name:_sha(Path(__file__).with_name(name))
                                 for name in ("preprocessing.py","common.py")},
    }


class FittedTabularState:
    """One JSON numeric state per set/horizon, shared by all four model views.

    No executable pickle and no estimator. Load verifies version, ordered inputs,
    cohort/provenance hashes, numeric parameters and canonical payload digest.
    """
    def __init__(self,contract):
        self.contract=contract
        self.payload=None

    def fit(self,train,*,preflight=None):
        self.payload=None
        _require_row_preflight(self.contract,preflight)
        rows=validate_preprocessing_frame(train,self.contract,"train")
        if not isinstance(train,pd.DataFrame):
            raise TypeError("Canonical shared state fits a verified pandas Train frame")
        engine=MedianScalerPreprocessor(self.contract.feature_names,scale=True).fit(train)
        import sklearn
        payload={
            "schema_version":STATE_VERSION,"experiment_id":self.contract.experiment_id,
            "feature_set":self.contract.feature_set,"horizon_hours":self.contract.horizon,
            "raw_feature_order":list(self.contract.feature_names),
            "indicator_feature_names":list(engine.indicator_feature_names_),
            "indicator_count":len(engine.indicator_feature_names_),
            "transformed_dimension":len(engine.feature_order_),
            "transformed_feature_order":engine.feature_order_,
            "fit_split":"train","fit_rows":rows,"policy":json.loads(json.dumps(STATE_POLICY)),
            "medians":engine.imputer.statistics_.tolist(),
            "scaler":{"mean":engine.scaler.mean_.tolist(),"variance":engine.scaler.var_.tolist(),
                      "scale":engine.scaler.scale_.tolist(),"fit_rows":int(engine.scaler.n_samples_seen_)},
            "train_missing_counts":engine.missing_counts_,
            "constant_train_features":engine.constant_features_,
            "provenance":_state_provenance(self.contract),
            "runtime":{"python":platform.python_version(),"numpy":np.__version__,"sklearn":sklearn.__version__},
        }
        payload["payload_sha256"]=_state_digest(payload)
        self._validate(payload)
        self.payload=payload
        return self

    def _validate(self,payload):
        contract=self.contract;n=len(contract.feature_names)
        if (type(payload.get("schema_version")) is not int or payload.get("schema_version")!=STATE_VERSION
                or payload.get("experiment_id")!=contract.experiment_id
                or payload.get("feature_set")!=contract.feature_set
                or type(payload.get("horizon_hours")) is not int or payload.get("horizon_hours")!=contract.horizon
                or payload.get("raw_feature_order")!=list(contract.feature_names)
                or payload.get("fit_split")!="train" or payload.get("policy")!=STATE_POLICY):
            raise ValueError("Fitted state identity/order/policy mismatch")
        relative=f"{contract.experiment_id}/train/horizon_{contract.horizon}h"
        rows=contract.split_manifest["datasets"][relative]["rows"]
        if type(payload.get("fit_rows")) is not int or payload["fit_rows"]!=rows:
            raise ValueError("Fitted state Train cohort size mismatch")
        if payload.get("provenance")!=_state_provenance(contract):
            raise ValueError("Fitted state provenance differs from current verified inputs/implementation")
        if payload.get("payload_sha256")!=_state_digest(payload):
            raise ValueError("Fitted state payload checksum mismatch")
        for array in [payload["medians"],payload["scaler"]["mean"],payload["scaler"]["variance"],payload["scaler"]["scale"]]:
            numeric=np.asarray(array,dtype=np.float64)
            if numeric.shape!=(n,) or not np.isfinite(numeric).all():
                raise ValueError("Invalid fitted numeric parameter shape/finiteness")
        if (np.any(np.asarray(payload["scaler"]["scale"])<=0)
                or np.any(np.asarray(payload["scaler"]["variance"])<0)
                or payload["scaler"]["fit_rows"]!=rows):
            raise ValueError("Invalid Train scaler statistics")
        counts=payload["train_missing_counts"]
        if len(counts)!=n or any(type(v) is not int or not 0<=v<rows for v in counts):
            raise ValueError("All-missing/invalid Train feature counts")
        indicators=payload.get("indicator_feature_names")
        expected_indicators=_indicator_features(list(contract.feature_names),counts)
        if (not isinstance(indicators,list) or indicators!=expected_indicators
                or type(payload.get("indicator_count")) is not int or payload["indicator_count"]!=len(expected_indicators)
                or type(payload.get("transformed_dimension")) is not int or payload["transformed_dimension"]!=n+len(expected_indicators)
                or payload.get("transformed_feature_order")!=list(contract.feature_names)+[f"{name}__missing" for name in expected_indicators]):
            raise ValueError("Invalid Train-selected indicator names/order/count/dimension")
        if not set(payload["constant_train_features"])<=set(contract.feature_names):
            raise ValueError("Unknown constant feature")

    def _ready(self):
        if self.payload is None:raise RuntimeError("Fit/load a verified shared state first")
        self._validate(self.payload)

    def transform(self,frame,*,split,model):
        self._ready()
        if model not in TABULAR_MODELS:raise ValueError("Only RF/XGBoost/SVR/MLP views are supported")
        rows=validate_preprocessing_frame(frame,self.contract,split)
        if not isinstance(frame,pd.DataFrame):raise TypeError("Use spark_preprocessor for Spark RF vectors")
        matrix=_pandas_matrix(frame,list(self.contract.feature_names))
        mask=np.isnan(matrix)
        values=np.where(mask,np.asarray(self.payload["medians"]),matrix)
        if STATE_POLICY["model_scaling"][model]:
            values=(values-np.asarray(self.payload["scaler"]["mean"]))/np.asarray(self.payload["scaler"]["scale"])
        selected=self.payload["indicator_feature_names"]
        positions=_indicator_indices(list(self.contract.feature_names),selected)
        values=np.concatenate([values,mask[:,positions].astype(np.float64)],axis=1)
        if not np.isfinite(values).all():raise ValueError("Non-finite transformed predictors")
        columns=self.payload["transformed_feature_order"]
        out=pd.concat([frame[SAMPLE_COLUMNS].copy(),pd.DataFrame(values,index=frame.index,columns=columns)],axis=1)
        if len(out)!=rows or not out[SAMPLE_COLUMNS].equals(frame[SAMPLE_COLUMNS]):
            raise ValueError("Shared state transform changed sample keys/targets/order")
        return PreprocessedBatch(out,tuple(self.contract.feature_names),tuple(columns),
                                 dict(rows_before=rows,rows_after=rows,input_missing_rows=int(mask.any(axis=1).sum()),
                                      input_missing_cells=int(mask.sum()),imputed_cells=int(mask.sum()),
                                      remaining_missing_cells=0,output_all_finite=True,fit_split="train",
                                      **_validation_only_missing(matrix,list(self.contract.feature_names),selected,split)))

    def spark_preprocessor(self):
        self._ready()
        engine=SparkMedianPreprocessor(self.contract.feature_names)
        engine.medians_=np.asarray(self.payload["medians"],dtype=np.float64)
        engine.fit_split_="train";engine.fit_rows_=self.payload["fit_rows"]
        engine.missing_counts_=list(self.payload["train_missing_counts"])
        engine.constant_features_=list(self.payload["constant_train_features"])
        engine.indicator_feature_names_=list(self.payload["indicator_feature_names"])
        engine.indicator_cols_=[f"__ml_missing_{i}" for i in range(self.payload["indicator_count"])]
        engine.feature_order_=list(self.payload["transformed_feature_order"])
        return engine

    def save(self,path):
        self._ready()
        path=Path(path)
        if path.name!="state.json":raise ValueError("Canonical fitted state filename is state.json")
        path.parent.mkdir(parents=True,exist_ok=True)
        with path.open("x",encoding="utf-8") as stream:
            json.dump(self.payload,stream,indent=2,allow_nan=False)
            stream.write("\n")
        return _sha(path)

    @classmethod
    def load(cls,path,contract):
        path=Path(path)
        if path.name!="state.json" or path.is_symlink():
            raise ValueError("Expected a regular versioned state.json")
        state=cls(contract)
        value=json.loads(path.read_text(encoding="utf-8"))
        state._validate(value)
        state.payload=value
        return state


def prepare_development_fit(project_root,output_root,*,prepare=False):
    """Narrow opt-in, immutable inputs, new output only, before Spark or values."""
    if not prepare:
        raise PermissionError("Explicit --prepare-development-fit is required; full pipeline remains disabled")
    root=Path(project_root).resolve();out=Path(output_root).resolve()
    config=load_experiment(root)
    if config["migration"]["execution_ready"] is not False:
        raise PermissionError("Development preprocessing requires execution_ready=false")
    allowed=[(root/"ml/models/preprocessing").resolve(),Path(tempfile.gettempdir()).resolve()]
    if str(out).startswith("/tmp/"):allowed.append(Path("/tmp"))
    if not any(out!=p and out.is_relative_to(p) for p in allowed):
        raise PermissionError("Use a new preprocessing artifact directory or private runtime staging")
    if out.exists():raise FileExistsError("Refuse to overwrite preprocessing output")
    contracts={}
    for h in (1,3,6):
        for name in FEATURE_SETS:
            contract=resolve_preprocessing_contract(root,feature_set=name,horizon=h)
            for split in ("train","validation"):verify_split_integrity(contract,split)
            contracts[(name,h)]=contract
    # Candidate bytes are provenance only; never read them as fit/feature data.
    selection=load_feature_selection(root)
    candidate=(root/selection["provenance"]["candidate_schema_path"]).parent
    files=sorted(candidate.glob("*.parquet"))
    recorded=next(iter(contracts.values())).split_manifest["input_sha256"]
    if not files or {p.relative_to(root).as_posix() for p in files}!=set(recorded):
        raise ValueError("Candidate input checksum roster changed")
    for file in files:
        if file.resolve().parent!=candidate.resolve() or _sha(file)!=recorded[file.relative_to(root).as_posix()]:
            raise ValueError("Candidate input checksum mismatch")
    return root,out,contracts


def _assert_arrays_equal(first,second):
    np.testing.assert_allclose(first,second,rtol=ROUNDTRIP_RTOL,atol=ROUNDTRIP_ATOL)


def run_development_fit(project_root,output_root,*,prepare=False,spark):
    """Nine canonical states; no processed Parquet or optional reports."""
    root,out,contracts=prepare_development_fit(project_root,output_root,prepare=prepare)
    if spark.conf.get("spark.sql.session.timeZone")!="UTC":
        raise ValueError("Spark session must preserve exported business clock in UTC session")
    from pyspark.sql import functions as F
    from pyspark.ml.functions import vector_to_array
    artifacts={}
    preflight=preflight_development_splits(root,spark=spark)
    out.mkdir(parents=True,exist_ok=False)
    for h in (1,3,6):
        extended=contracts[("extended",h)]
        frames={split:load_preprocessing_split(extended,split,preflight=preflight) for split in ("train","validation")}
        spark_frames={}
        try:
            for split in ("train","validation"):
                full=load_preprocessing_split(extended,split,spark=spark,preflight=preflight)
                spark_frames[split]=full.select(*SAMPLE_COLUMNS,*extended.feature_names).cache()
            exact=SparkMedianPreprocessor(extended.feature_names).fit(spark_frames["train"])
            baseline={}
            for name in FEATURE_SETS:
                contract=contracts[(name,h)]
                state=FittedTabularState(contract).fit(frames["train"],preflight=preflight)
                n=len(contract.feature_names)
                _assert_arrays_equal(exact.medians_[:n],np.asarray(state.payload["medians"]))
                fingerprint=_state_digest(state.payload)
                for split,frame in frames.items():
                    rf=state.transform(frame,split=split,model="random_forest")
                    scaled=state.transform(frame,split=split,model="svr")
                    xgb=state.transform(frame,split=split,model="xgboost")
                    mlp=state.transform(frame,split=split,model="mlp")
                    if split not in baseline:baseline[split]=rf
                    for batch in (rf,scaled,xgb,mlp):assert_paired_cohort(baseline[split],batch)
                    _assert_arrays_equal(rf.frame[list(rf.predictor_order)].to_numpy(),xgb.frame[list(xgb.predictor_order)].to_numpy())
                    _assert_arrays_equal(scaled.frame[list(scaled.predictor_order)].to_numpy(),mlp.frame[list(mlp.predictor_order)].to_numpy())
                    positions=_indicator_indices(list(contract.feature_names),state.payload["indicator_feature_names"])
                    mask=np.isnan(_pandas_matrix(frame,list(contract.feature_names)))[:,positions].astype(float)
                    for batch in (rf,scaled):
                        values=batch.frame[list(batch.predictor_order)].to_numpy()
                        if values.shape!=(len(frame),state.payload["transformed_dimension"]) or not np.isfinite(values).all():
                            raise ValueError("Invalid transformed shape/finiteness")
                        np.testing.assert_array_equal(values[:,n:],mask)
                    # Spark receives the SAME saved medians, not an independent
                    # approximate fit. Compare actual RF vectors by keyed order.
                    adapter=state.spark_preprocessor()
                    transformed=adapter.transform(spark_frames[split])
                    rows=(transformed.select("location_id",F.date_format("forecast_origin","yyyy-MM-dd HH:mm:ss").alias("clock"),
                                             "horizon_hours","target_water_level",vector_to_array("features").alias("vector"))
                          .orderBy("location_id","clock","horizon_hours").collect())
                    expected=rf.frame.sort_values(KEYS)
                    if len(rows)!=len(expected):raise ValueError("Spark RF changed row count")
                    actual_keys=[(r["location_id"],r["clock"],r["horizon_hours"]) for r in rows]
                    expected_keys=list(zip(expected.location_id,expected.forecast_origin.dt.strftime("%Y-%m-%d %H:%M:%S"),expected.horizon_hours))
                    if actual_keys!=expected_keys:raise ValueError("Spark RF key alignment differs")
                    _assert_arrays_equal(np.asarray([r["target_water_level"] for r in rows]),expected.target_water_level.to_numpy())
                    _assert_arrays_equal(np.asarray([r["vector"] for r in rows]),expected[list(rf.predictor_order)].to_numpy())
                if _state_digest(state.payload)!=fingerprint:raise ValueError("Validation mutated fitted state")
                path=out/EXPERIMENT_ID/f"v{STATE_VERSION}"/name/f"horizon_{h}h"/"state.json"
                digest=state.save(path)
                restored=FittedTabularState.load(path,contract)
                for split,frame in frames.items():
                    for model in ("random_forest","svr"):
                        a=state.transform(frame,split=split,model=model)
                        b=restored.transform(frame,split=split,model=model)
                        assert_paired_cohort(a,b)
                        _assert_arrays_equal(a.frame[list(a.predictor_order)].to_numpy(),b.frame[list(b.predictor_order)].to_numpy())
                artifacts[path.relative_to(out).as_posix()]=digest
                print(f"PASS: horizon={h}h set={name} Train={len(frames['train'])}->{len(frames['train'])} Validation={len(frames['validation'])}->{len(frames['validation'])} raw={n} indicators={state.payload['indicator_count']} transformed={state.payload['transformed_dimension']} exact_median/scaling/masks/Spark_RF/cohort/roundtrip",flush=True)
        finally:
            for frame in spark_frames.values():frame.unpersist()
    if len(artifacts)!=9:raise RuntimeError("Incomplete preprocessing state matrix")
    return artifacts


def _split_pandas(spark, root, experiment_id, split, horizon, columns, sample_limit=None):
    require_split_access(split,purpose="preprocessing")
    raise ValueError("Legacy split reader removed; use resolve_preprocessing_contract/load_preprocessing_split")


def _gold_sequence_source(spark, gold_path, project_root, channels):
    raise NotImplementedError("Mixed Gold history is not authorized here; continuous-source isolation/availability contract pending")


def build_lstm_batch(spark, split_frame, *, split, **kwargs):
    require_split_access(split,purpose="preprocessing")
    raise NotImplementedError("Do not sequence valid-target split rows; verified hourly history, window/masks/static alignment pending")


class LSTMSequenceNormalizer:
    """Reserved API: no fixed 24h/window/mask policy is active for ML V1."""
    def __init__(self, channel_names):
        self.channel_names=list(channel_names)

    def fit(self,sequences,*,splits):
        if set(splits)!={"train"}:raise ValueError("LSTM normalization fits Train only")
        raise NotImplementedError("LSTM normalization/masks policy pending; no automatic fit")

    def transform(self,sequences):
        raise NotImplementedError("LSTM normalization/masks policy pending")


def run_checks(project_root=PROJECT_ROOT, *, splits=("train","validation"),
               feature_sets=FEATURE_SETS, horizons=(1,3,6)):
    """Metadata/checksum/schema checks only; no real-data fit or value analysis."""
    if isinstance(splits,str) or not splits:
        raise ValueError("Choose a non-empty split sequence")
    requested=tuple(dict.fromkeys(splits))
    for split in requested:require_split_access(split,purpose="preprocessing")
    load_experiment(project_root)  # Guard checked BEFORE config; retained public test contract.
    count=0
    for h in horizons:
        for feature_set in feature_sets:
            contract=resolve_preprocessing_contract(project_root,feature_set=feature_set,horizon=h)
            for split in requested:verify_split_integrity(contract,split)
            count+=1
    return dict(status="PASS",contracts_checked=count,checked_splits=list(requested),fit_performed=False)


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root",default=str(PROJECT_ROOT))
    mode=parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check",action="store_true",help="Metadata, checksums and schema only; NEVER fits")
    mode.add_argument("--preflight",action="store_true",help="Pinned Step 6B SHA-256 + all six full Spark row-level validations; no fit/transform/writes")
    mode.add_argument("--prepare-development-fit",action="store_true",help="Fit nine shared tabular preprocessing states; Train only, Validation transform only, no Test/models")
    parser.add_argument("--output-root",type=Path,help="New private staging directory for required fitted states only")
    parser.add_argument("--splits",nargs="+",choices=("train","validation"),default=("train","validation"))
    parser.add_argument("--feature-sets",nargs="+",choices=FEATURE_SETS,default=FEATURE_SETS)
    parser.add_argument("--horizons",nargs="+",type=int,choices=(1,3,6),default=(1,3,6))
    args=parser.parse_args(argv)
    if args.check:
        if args.output_root is not None:parser.error("--output-root is only used with explicit fit")
        run_checks(args.project_root,splits=args.splits,feature_sets=args.feature_sets,horizons=args.horizons)
        print("PASS: preprocessing contract checks; no fitting, no Test access, no artifact writes")
        return
    if args.preflight:
        if args.output_root is not None:parser.error("--preflight never writes output")
        if tuple(args.splits)!=("train","validation") or tuple(args.feature_sets)!=FEATURE_SETS or tuple(args.horizons)!=(1,3,6):
            parser.error("Full preflight requires all six published datasets")
        prepare_row_preflight(args.project_root)
        from pyspark.sql import SparkSession
        spark=(SparkSession.builder.master("local[2]").appName("TLCN-ML-V1-Published-Split-Row-Preflight")
               .config("spark.sql.session.timeZone","UTC").config("spark.sql.shuffle.partitions","4").getOrCreate())
        try:preflight_development_splits(args.project_root,spark=spark)
        finally:spark.stop()
        return
    if args.output_root is None:parser.error("Explicit fit requires --output-root")
    if tuple(args.splits)!=("train","validation") or tuple(args.feature_sets)!=FEATURE_SETS or tuple(args.horizons)!=(1,3,6):
        parser.error("Development fit requires the complete fixed nine-configuration Train/Validation protocol")
    prepare_development_fit(args.project_root,args.output_root,prepare=True)
    from pyspark.sql import SparkSession
    spark=(SparkSession.builder.master("local[2]").appName("TLCN-ML-V1-Train-Only-Tabular-Preprocessing")
           .config("spark.sql.session.timeZone","UTC").config("spark.sql.shuffle.partitions","4").getOrCreate())
    try:
        artifacts=run_development_fit(args.project_root,args.output_root,prepare=True,spark=spark)
        print(f"PASS: {len(artifacts)} versioned preprocessing states; no model training, Test access or processed Parquet")
    finally:spark.stop()


if __name__=="__main__":
    main()
