"""Pure DataFrame coercion, legacy CSV schema adapters, and domain table preparation."""

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from .._types import BoolArray, FloatArray
from ..solvers import FEASIBILITY_TOL, archive_label
from .theme import SeriesStyle, resolve_series_style

type TableInput = pd.DataFrame | Iterable[Mapping[str, Any]]

EXP_METHODS: tuple[str, ...] = ("NPG-PD", "ADMM")

BASELINE_LABELS: dict[str, str] = {
    "Raw expert": "Raw clinician",
    "Safe expert": r"Safe clinician ($\pi_0$)",
    "Safe uniform": "Safe uniform",
    "Reward optimum": "Unconstrained optimum",
}

_CLINICAL_NUMERIC_COLUMNS: tuple[str, ...] = (
    "iteration",
    "updates",
    "core_s",
    "reward",
    "violation1",
    "violation2",
    "lambda1",
    "lambda2",
    "duality_gap",
    "dual_suboptimality",
)

_EXP_NUMERIC_COLUMNS: tuple[str, ...] = (
    "iteration",
    "updates",
    "duality_gap",
    "violation1",
    "violation2",
    "violation_kl",
    "lambda1",
    "lambda2",
    "tau",
)


def as_dataframe(data: TableInput) -> pd.DataFrame:
    """Normalize a DataFrame or iterable of row mappings into a DataFrame copy."""
    if isinstance(data, pd.DataFrame):
        return data.copy()
    return pd.DataFrame(list(data))


def float_column(data: TableInput, key: str) -> FloatArray:
    """Extract a numeric column as a float64 NumPy array."""
    frame = data if isinstance(data, pd.DataFrame) else pd.DataFrame(list(data))
    if frame.empty:
        return np.empty(0, dtype=float)
    return np.asarray(pd.to_numeric(frame[key], errors="raise"), dtype=float)


def _parse_bool(value: Any) -> bool:
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if pd.isna(value):
        return False
    if isinstance(value, str):
        return value.strip().lower() == "true"
    return bool(value)


def bool_column(data: TableInput, key: str) -> BoolArray:
    """Extract a boolean column, handling native bools and CSV string flags."""
    frame = data if isinstance(data, pd.DataFrame) else pd.DataFrame(list(data))
    if frame.empty:
        return np.empty(0, dtype=bool)
    column = frame[key]
    if pd.api.types.is_bool_dtype(column):
        return column.fillna(False).to_numpy(dtype=bool)
    return column.map(_parse_bool).to_numpy(dtype=bool)


def ensure_method_variant(frame: pd.DataFrame) -> pd.DataFrame:
    """Ensure `method` and `variant` columns exist, decomposing legacy `algorithm` labels."""
    if "method" in frame.columns and "variant" in frame.columns:
        return frame
    if "algorithm" not in frame.columns:
        missing = [c for c in ("method", "variant") if c not in frame.columns]
        raise KeyError(f"Trace table missing required columns: {missing}")

    methods: list[str] = []
    variants: list[str] = []
    for raw_name in frame["algorithm"].astype(str):
        if raw_name.endswith(" mean"):
            methods.append(raw_name[: -len(" mean")])
            variants.append("avg")
        elif raw_name.endswith(" tail"):
            methods.append(raw_name[: -len(" tail")])
            variants.append("tail")
        else:
            methods.append(raw_name)
            variants.append("last")

    out = frame.copy()
    out["method"] = methods
    out["variant"] = variants
    return out


def ensure_updates_column(frame: pd.DataFrame) -> pd.DataFrame:
    """Populate `updates` from `iteration` when loading historical pre-32-column traces."""
    if "updates" in frame.columns and bool(frame["updates"].notna().any()):
        return frame
    if "iteration" in frame.columns:
        out = frame.copy()
        out["updates"] = out["iteration"]
        return out
    return frame


@dataclass(frozen=True)
class ClinicalTrace:
    """Prepared clinical LP benchmark trace stratified by optimization paradigm."""

    frame: pd.DataFrame
    order: tuple[str, ...]
    policy_order: tuple[str, ...]
    occupancy_order: tuple[str, ...]
    styles: dict[str, SeriesStyle]

    @property
    def palette(self) -> dict[str, str]:
        return {name: style.color for name, style in self.styles.items()}

    @property
    def dashes(self) -> dict[str, tuple[float, ...]]:
        return {name: style.dashes for name, style in self.styles.items()}

    @property
    def paradigms(self) -> tuple[tuple[str, str, tuple[str, ...]], ...]:
        """Return active `(key, title, series_order)` paradigm strata."""
        groups: list[tuple[str, str, tuple[str, ...]]] = []
        if self.policy_order:
            groups.append(("policy", "Policy-space primal-dual", self.policy_order))
        if self.occupancy_order:
            groups.append(
                ("occupancy", "Occupancy-space splitting (ADMM)", self.occupancy_order)
            )
        return tuple(groups)


def prepare_clinical_trace(trace_rows: TableInput) -> ClinicalTrace:
    """Coerce numeric trace columns, normalize legacy schemas, and stratify paradigms."""
    frame = as_dataframe(trace_rows)
    if frame.empty:
        raise ValueError("Benchmark plots require at least one trace row.")

    frame = ensure_method_variant(frame)
    frame = ensure_updates_column(frame)

    for column in _CLINICAL_NUMERIC_COLUMNS:
        if column in frame.columns:
            frame[column] = pd.to_numeric(frame[column], errors="raise")

    frame["series"] = [
        archive_label(str(method), str(variant))
        for method, variant in zip(frame["method"], frame["variant"], strict=True)
    ]
    frame["averaged"] = frame["variant"].astype(str) != "last"
    frame["paradigm"] = np.where(
        frame["method"].astype(str).str.upper().str.startswith("ADMM"),
        "occupancy",
        "policy",
    )
    if "feasible" in frame.columns:
        frame["feasible"] = bool_column(frame, "feasible")
    elif {"violation1", "violation2"}.issubset(frame.columns):
        v1 = frame["violation1"].to_numpy(dtype=float)
        v2 = frame["violation2"].to_numpy(dtype=float)
        frame["feasible"] = np.maximum(v1, v2) <= FEASIBILITY_TOL

    order = tuple(dict.fromkeys(frame["series"].tolist()))
    sort_col = "iteration" if "iteration" in frame.columns else "updates"
    frame = frame.sort_values(sort_col, kind="mergesort", ignore_index=True)

    styles = {name: resolve_series_style(name, idx) for idx, name in enumerate(order)}
    policy_order = tuple(name for name in order if not name.upper().startswith("ADMM"))
    occupancy_order = tuple(name for name in order if name.upper().startswith("ADMM"))

    return ClinicalTrace(
        frame=frame,
        order=order,
        policy_order=policy_order,
        occupancy_order=occupancy_order,
        styles=styles,
    )


@dataclass(frozen=True)
class ParetoGrid:
    """Prepared two-budget LP Pareto grid in percentage survival units."""

    x: FloatArray
    y: FloatArray
    survival_pct: FloatArray
    feasible: BoolArray
    baselines: pd.DataFrame
    expert_cost1: float | None
    expert_cost2: float | None
    primary_point: tuple[float, float, float] | None


def prepare_pareto_grid(rows: TableInput, baselines: TableInput) -> ParetoGrid:
    """Build the 2D budget mesh, percentage survival matrix, and baseline metadata."""
    frame = as_dataframe(rows)
    if frame.empty:
        raise ValueError("Pareto plots require at least one budget point.")

    d1 = np.unique(np.asarray(pd.to_numeric(frame["d1"], errors="raise"), dtype=float))
    d2 = np.unique(np.asarray(pd.to_numeric(frame["d2"], errors="raise"), dtype=float))
    optimal = frame.loc[frame["status"] == "optimal"].copy()

    primary_point: tuple[float, float, float] | None = None
    if optimal.empty:
        survival_pct = np.full((len(d2), len(d1)), np.nan, dtype=float)
    else:
        optimal["d1"] = pd.to_numeric(optimal["d1"], errors="raise")
        optimal["d2"] = pd.to_numeric(optimal["d2"], errors="raise")
        optimal["reward"] = pd.to_numeric(optimal["reward"], errors="raise")
        survival_pct = 100.0 * optimal.pivot(
            index="d2", columns="d1", values="reward"
        ).reindex(index=d2, columns=d1).to_numpy(dtype=float)
        if {"factor1", "factor2"}.issubset(optimal.columns):
            f1 = np.asarray(
                pd.to_numeric(optimal["factor1"], errors="coerce"), dtype=float
            )
            f2 = np.asarray(
                pd.to_numeric(optimal["factor2"], errors="coerce"), dtype=float
            )
            mask_90 = np.isclose(f1, 0.9) & np.isclose(f2, 0.9)
            if mask_90.any():
                row_90 = optimal.loc[mask_90].iloc[0]
                primary_point = (
                    float(row_90["d1"]),
                    float(row_90["d2"]),
                    100.0 * float(row_90["reward"]),
                )

    baselines_df = as_dataframe(baselines)
    expert_cost1: float | None = None
    expert_cost2: float | None = None
    if not baselines_df.empty:
        for col in ("cost1", "cost2", "reward"):
            baselines_df[col] = pd.to_numeric(baselines_df[col], errors="raise")
        baselines_df["survival_pct"] = 100.0 * baselines_df["reward"]
        baselines_df["display_name"] = [
            BASELINE_LABELS.get(str(name), str(name))
            for name in baselines_df["name"].tolist()
        ]
        safe_rows = baselines_df.loc[
            baselines_df["name"].astype(str).isin(("Safe expert", "Safe clinician"))
        ]
        if not safe_rows.empty:
            expert_cost1 = float(safe_rows["cost1"].iloc[0])
            expert_cost2 = float(safe_rows["cost2"].iloc[0])

    if (
        primary_point is None
        and expert_cost1 is not None
        and expert_cost2 is not None
        and not optimal.empty
    ):
        target_d1, target_d2 = 0.9 * expert_cost1, 0.9 * expert_cost2
        match = optimal.loc[
            np.isclose(optimal["d1"].to_numpy(dtype=float), target_d1, rtol=1e-4)
            & np.isclose(optimal["d2"].to_numpy(dtype=float), target_d2, rtol=1e-4)
        ]
        if not match.empty:
            row_90 = match.iloc[0]
            primary_point = (
                float(row_90["d1"]),
                float(row_90["d2"]),
                100.0 * float(row_90["reward"]),
            )

    x, y = np.meshgrid(d1, d2)
    return ParetoGrid(
        x=x,
        y=y,
        survival_pct=survival_pct,
        feasible=np.isfinite(survival_pct),
        baselines=baselines_df,
        expert_cost1=expert_cost1,
        expert_cost2=expert_cost2,
        primary_point=primary_point,
    )


def prepare_exp_trace(rows: TableInput) -> pd.DataFrame:
    """Filter and coerce last-iterate LP/EXP benchmark rows with legacy column support."""
    frame = as_dataframe(rows)
    if frame.empty:
        return pd.DataFrame()
    frame = ensure_method_variant(frame)
    frame = ensure_updates_column(frame)

    last_df = frame.loc[
        (frame["variant"].astype(str) == "last") & frame["method"].isin(EXP_METHODS)
    ].copy()
    if last_df.empty:
        return last_df

    for col in _EXP_NUMERIC_COLUMNS:
        if col in last_df.columns:
            last_df[col] = pd.to_numeric(last_df[col], errors="raise")
    if "feasible" in last_df.columns:
        last_df["feasible"] = bool_column(last_df, "feasible")
    else:
        last_df["feasible"] = False

    sort_col = "iteration" if "iteration" in last_df.columns else "updates"
    return last_df.sort_values(sort_col, kind="mergesort", ignore_index=True)


def prepare_frontier_frame(rows: TableInput) -> pd.DataFrame:
    """Extract sorted optimal trajectory-KL scan points, deduplicating LP saturation plateaus."""
    frame = as_dataframe(rows)
    if frame.empty:
        return frame
    optimal = frame.loc[frame["status"] == "optimal"].copy()
    if optimal.empty:
        return optimal
    for col in ("kl_budget", "trajectory_kl", "reward"):
        optimal[col] = pd.to_numeric(optimal[col], errors="raise")
    optimal = optimal.sort_values("kl_budget", kind="mergesort", ignore_index=True)
    optimal["survival_pct"] = 100.0 * optimal["reward"]

    # Deduplicate points whose achieved (trajectory_kl, reward) already saturated at LP.
    keep = np.ones(len(optimal), dtype=bool)
    kl_vals = optimal["trajectory_kl"].to_numpy(dtype=float)
    rew_vals = optimal["reward"].to_numpy(dtype=float)
    for idx in range(1, len(optimal)):
        if np.isclose(kl_vals[idx], kl_vals[idx - 1], rtol=0, atol=1e-7) and np.isclose(
            rew_vals[idx], rew_vals[idx - 1], rtol=0, atol=1e-9
        ):
            keep[idx] = False
    return optimal.loc[keep].reset_index(drop=True)


def prepare_profiles_frame(profiles: TableInput) -> pd.DataFrame:
    """Coerce state-action conditional distribution profiles and decode (IV, VP) levels."""
    frame = as_dataframe(profiles)
    if frame.empty:
        return frame
    frame["state"] = np.asarray(
        pd.to_numeric(frame["state"], errors="raise"), dtype=int
    )
    frame["action"] = np.asarray(
        pd.to_numeric(frame["action"], errors="raise"), dtype=int
    )
    frame["probability"] = pd.to_numeric(frame["probability"], errors="raise")
    frame["kl_budget"] = pd.to_numeric(
        frame["kl_budget"].replace("", np.nan), errors="raise"
    )
    if "iv" in frame.columns and "vp" in frame.columns:
        frame["iv"] = pd.to_numeric(frame["iv"], errors="coerce")
        frame["vp"] = pd.to_numeric(frame["vp"], errors="coerce")
    return frame


def format_action_tick(
    action: int,
    *,
    iv: int | None = None,
    vp: int | None = None,
    is_focus: bool = False,
) -> str:
    """Format an action index with clinical (IV, VP) dose levels when on the 5x5 grid."""
    if (iv is None or vp is None) and 0 <= action < 25:
        iv, vp = divmod(action, 5)
    head = f"a={action}*" if is_focus else f"a={action}"
    if iv is not None and vp is not None:
        return f"{head}\n(IV {iv}, VP {vp})"
    return head
