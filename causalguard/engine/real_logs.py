"""Real logged data: the Open Bandit track.

Reads a CSV of logged bandit feedback into the shared contract
(context x, action a, reward r, propensity p(a|x)), then runs the same pipeline
as the synthetic world. There is no ground truth here. The check is the one the
abstract describes: estimate one policy's value from the *other* policy's logs
and compare with the click rate that policy actually achieved.

Two layouts are accepted:

* **Open Bandit Dataset** files as published by ZOZO (``item_id``, ``position``,
  ``click``, ``propensity_score``, ``user_feature_*``).
* **Contract format**: ``action``, ``reward``, ``pscore``, optional ``position``
  and any number of ``x_*`` context columns.
"""
from __future__ import annotations

import io
import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from .bootstrap import bootstrap_means, percentile_interval
from .estimators import ESTIMATOR_INFO
from .pipeline import ContractError, LoggedData, evaluate_rows, fit_reward_model_rows
from .reward_model import is_binary
from .simulation import ProgressFn, _noop, stream

STAGES = [
    ("contract", "Validate and align the logged data"),
    ("gate", "Data quality and overlap gate"),
    ("estimate", "Off-policy estimators"),
    ("bootstrap", "Bootstrap intervals"),
    ("crosscheck", "Compare with the observed click rate"),
]

MAX_ROWS = 400_000
MAX_CONTEXT_DIM = 200
MAX_LEVELS_PER_FEATURE = 40
MAX_ACTIONS = 2000

ALIASES = {
    "action": ("action", "item_id", "arm"),
    "reward": ("reward", "click", "outcome"),
    "pscore": ("pscore", "propensity_score", "propensity"),
    "position": ("position", "slot"),
}
CONTEXT_PREFIXES = ("x_", "context_", "feature_")

# ZOZO's Open Bandit Dataset: <root>/<policy>/<campaign>/<campaign>.csv, three positions per impression.
OPEN_BANDIT_POLICIES = ("bts", "random")
OPEN_BANDIT_CAMPAIGNS = ("all", "men", "women")
OPEN_BANDIT_ITEMS = {"all": 80, "men": 34, "women": 46}
OPEN_BANDIT_POSITIONS = 3
# Above this many rounds the other log's click rate is bootstrapped from its binomial law
# (the same distribution as resampling rounds, without drawing millions of indices per resample).
_EXACT_REFERENCE_BOOTSTRAP_ROWS = 2_000_000


@dataclass
class ParsedLog:
    """One uploaded log, parsed into the shared contract."""

    layout: str                         # "obd" or "contract"
    action_code: np.ndarray             # index into action_labels
    action_labels: List[str]
    reward: np.ndarray
    pscore: np.ndarray
    context: np.ndarray
    context_names: List[str]
    position_code: Optional[np.ndarray] = None
    position_labels: List[str] = field(default_factory=list)
    dropped: Dict[str, int] = field(default_factory=dict)
    rows_read: int = 0

    @property
    def n(self) -> int:
        return len(self.reward)

    def stats(self) -> dict:
        counts = np.bincount(self.action_code, minlength=len(self.action_labels))
        return {
            "layout": self.layout,
            "rows": int(self.n),
            "rows_read": int(self.rows_read),
            "dropped": {k: int(v) for k, v in self.dropped.items() if v},
            "n_actions": len(self.action_labels),
            "n_positions": len(self.position_labels) if self.position_code is not None else 1,
            "context_dim": int(self.context.shape[1]),
            "reward_mean": float(self.reward.mean()),
            "reward_is_binary": is_binary(self.reward),
            "pscore_min": float(self.pscore.min()),
            "pscore_median": float(np.median(self.pscore)),
            "pscore_max": float(self.pscore.max()),
            "least_shown_action_rows": int(counts.min()),
            "most_shown_action_share": float(counts.max() / self.n),
        }

    # ---------------------------------------------------------------- persistence
    def save(self, path) -> None:
        meta = {"layout": self.layout, "action_labels": self.action_labels,
                "position_labels": self.position_labels, "context_names": self.context_names,
                "dropped": self.dropped, "rows_read": self.rows_read,
                "has_position": self.position_code is not None}
        arrays = {"action_code": self.action_code.astype(np.int32), "reward": self.reward.astype(np.float64),
                  "pscore": self.pscore.astype(np.float64), "context": self.context.astype(np.float32),
                  "meta": np.frombuffer(json.dumps(meta).encode("utf-8"), dtype=np.uint8)}
        if self.position_code is not None:
            arrays["position_code"] = self.position_code.astype(np.int16)
        np.savez_compressed(path, **arrays)

    @classmethod
    def load(cls, path) -> "ParsedLog":
        with np.load(path, allow_pickle=False) as z:
            meta = json.loads(bytes(z["meta"]).decode("utf-8"))
            return cls(
                layout=meta["layout"], action_code=z["action_code"].astype(int),
                action_labels=meta["action_labels"], reward=z["reward"].astype(float),
                pscore=z["pscore"].astype(float), context=z["context"].astype(float),
                context_names=meta["context_names"],
                position_code=z["position_code"].astype(int) if meta["has_position"] else None,
                position_labels=meta["position_labels"], dropped=meta["dropped"], rows_read=meta["rows_read"],
            )


def _find(columns: List[str], role: str) -> Optional[str]:
    for name in ALIASES[role]:
        if name in columns:
            return name
    return None


def _label_sort_key(label: str):
    try:
        return (0, float(label), "")
    except ValueError:
        return (1, 0.0, label)


def _codes(series: pd.Series):
    """Stable integer codes for a column of labels, ordered numerically when possible."""
    if pd.api.types.is_integer_dtype(series.dtype) and not isinstance(series.dtype, pd.CategoricalDtype):
        # Whole-number ids (the usual case, and every Open Bandit file): no per-row Python work.
        values, codes = np.unique(series.to_numpy(), return_inverse=True)
        return codes.astype(int), [str(int(v)) for v in values]
    text = series.map(lambda v: str(int(v)) if isinstance(v, (int, np.integer)) or (
        isinstance(v, (float, np.floating)) and float(v).is_integer()) else str(v))
    labels = sorted(text.unique().tolist(), key=_label_sort_key)
    lookup = {label: i for i, label in enumerate(labels)}
    return text.map(lookup).to_numpy(dtype=int), labels


def parse_log_csv(source, *, max_rows: int = MAX_ROWS) -> ParsedLog:
    """Read a CSV into the logged-data contract, dropping rows that break it.

    ``source`` is a path or a binary file object. Raises ``ContractError`` with a
    message a person can act on when the file cannot be used at all.
    """
    try:
        frame = pd.read_csv(source, nrows=max_rows + 1, low_memory=False)
    except pd.errors.EmptyDataError:
        raise ContractError("The file is empty.")
    except (pd.errors.ParserError, UnicodeDecodeError, ValueError) as exc:
        raise ContractError(f"The file could not be read as CSV ({exc.__class__.__name__}).")
    if len(frame) > max_rows:
        raise ContractError(f"The file has more than {max_rows:,} rows. Upload a sample of at most {max_rows:,}.")
    return parse_log_frame(frame)


def parse_log_frame(frame: pd.DataFrame, *, context_dtype=np.float64) -> ParsedLog:
    """Turn a table of logged rounds into the contract, dropping rows that break it."""
    if frame.empty:
        raise ContractError("The file has a header but no rows.")

    frame.columns = [str(c).strip().lower() for c in frame.columns]
    frame = frame.loc[:, [c for c in frame.columns if c and not c.startswith("unnamed")]]
    columns = list(frame.columns)

    found = {role: _find(columns, role) for role in ALIASES}
    missing = [role for role in ("action", "reward", "pscore") if found[role] is None]
    if missing:
        wanted = "; ".join(f"{role} ({' or '.join(ALIASES[role])})" for role in missing)
        raise ContractError(f"Required columns are missing: {wanted}.")
    layout = "obd" if {"item_id", "click", "propensity_score"} <= set(columns) else "contract"

    rows_read = len(frame)
    dropped: Dict[str, int] = {}
    reward = pd.to_numeric(frame[found["reward"]], errors="coerce")
    pscore = pd.to_numeric(frame[found["pscore"]], errors="coerce")
    keep = pd.Series(True, index=frame.index)

    def drop(mask: pd.Series, reason: str):
        nonlocal keep
        hit = mask & keep
        dropped[reason] = int(hit.sum())
        keep = keep & ~mask

    drop(frame[found["action"]].isna(), "missing action")
    drop(reward.isna(), "missing or non-numeric reward")
    drop(pscore.isna(), "missing or non-numeric propensity")
    drop(pscore <= 0, "propensity of zero or less")
    drop(pscore > 1, "propensity above 1")
    if found["position"]:
        drop(frame[found["position"]].isna(), "missing position")
    if not keep.any():
        raise ContractError("No usable rows: every row is missing an action, a reward or a valid propensity.")
    if not keep.all():
        frame, reward, pscore = frame.loc[keep], reward.loc[keep], pscore.loc[keep]

    action_code, action_labels = _codes(frame[found["action"]])
    if len(action_labels) < 2:
        raise ContractError("The log contains a single action. Off-policy evaluation needs at least two.")
    if len(action_labels) > MAX_ACTIONS:
        raise ContractError(f"The log has {len(action_labels):,} distinct actions; the limit is {MAX_ACTIONS:,}.")
    position_code, position_labels = (None, [])
    if found["position"]:
        position_code, position_labels = _codes(frame[found["position"]])
        if len(position_labels) > 50:
            raise ContractError("The position column has more than 50 distinct values.")

    context, names = _build_context(frame, layout, dtype=context_dtype)
    return ParsedLog(layout=layout, action_code=action_code, action_labels=action_labels,
                     reward=reward.to_numpy(dtype=float), pscore=pscore.to_numpy(dtype=float),
                     context=context, context_names=names, position_code=position_code,
                     position_labels=position_labels, dropped=dropped, rows_read=rows_read)


def _feature_levels(series: pd.Series):
    """The levels of a categorical feature, and each row's level as a code into them.

    Most common level first; levels that occur equally often keep the order in which they first
    appear in the file; at most ``MAX_LEVELS_PER_FEATURE`` are kept and a row on any other level
    gets the code -1. A missing value is a level of its own, named "nan". The rule is spelled out
    here, not left to pandas, so that a file gives the same columns whether it is read as text
    (an upload) or as categories (a large file, in chunks), and under every pandas version.
    """
    if isinstance(series.dtype, pd.CategoricalDtype):
        values = series
        if values.isna().any():
            if "nan" not in values.cat.categories:
                values = values.cat.add_categories(["nan"])
            values = values.fillna("nan")
    else:
        values = series.astype(str)
        values = values.where(values.notna(), "nan")
    codes, uniques = pd.factorize(values)                    # codes run in order of first appearance
    labels = [str(u) for u in uniques]
    counts = np.bincount(codes, minlength=len(labels))
    order = np.argsort(-counts, kind="stable")[:MAX_LEVELS_PER_FEATURE]     # stable: ties keep that order
    rank = np.full(len(labels), -1, dtype=np.int64)
    rank[order] = np.arange(len(order))
    return [labels[i] for i in order], rank[codes]


def _build_context(frame: pd.DataFrame, layout: str, dtype=np.float64):
    """Context matrix: one-hot for categorical features, z-scores for numeric ones.

    For Open Bandit files this follows obp's default pre-processing: the hashed
    ``user_feature_*`` columns are one-hot encoded (one level dropped) and the
    ``user-item_affinity_*`` columns are left out.
    """
    n = len(frame)
    if layout == "obd":
        candidates = [c for c in frame.columns if c.startswith("user_feature")]
    else:
        candidates = [c for c in frame.columns if c.startswith(CONTEXT_PREFIXES)]
    parts, names = [], []                    # ("numeric", values) or ("levels", codes, n_columns)
    for col in candidates:
        series = frame[col]
        categorical = isinstance(series.dtype, pd.CategoricalDtype)
        if layout != "obd" and not categorical:
            numeric = pd.to_numeric(series, errors="coerce")
            # "inf" reads as a number and would turn the whole z-scored column into NaN: such a column is
            # not a clean numeric one, and is encoded by level like any other column with odd values.
            if numeric.notna().all() and np.isfinite(numeric.to_numpy(dtype=float)).all() and numeric.nunique() > 12:
                std = float(numeric.std())
                values = (numeric - numeric.mean()) / std if std > 0 else numeric * 0.0
                parts.append(("numeric", values.to_numpy(dtype=float)))
                names.append(col)
                continue
        levels, codes = _feature_levels(series)
        # The first (most common) level is the reference and gets no column.
        parts.append(("levels", codes, max(len(levels) - 1, 0)))
        names.extend(f"{col}={level[:24]}" for level in levels[1:])
        if len(names) >= MAX_CONTEXT_DIM:
            break
    if not names:
        return np.zeros((n, 0)), []
    width = min(len(names), MAX_CONTEXT_DIM)
    context = np.zeros((n, width), dtype=dtype)
    column = 0
    for part in parts:
        if part[0] == "numeric":
            if column < width:
                context[:, column] = part[1]
            column += 1
            continue
        _, codes, n_columns = part
        target = column + codes - 1
        rows = np.nonzero((codes >= 1) & (target < width))[0]
        context[rows, target[rows]] = 1.0
        column += n_columns
    return context, names[:width]


# ------------------------------------------------------------------------------ Open Bandit Dataset
def open_bandit_file(data_dir, policy: str, campaign: str) -> Path:
    """Where a campaign file lives inside a copy of the Open Bandit Dataset."""
    if policy not in OPEN_BANDIT_POLICIES:
        raise ContractError(f"Unknown behaviour policy {policy!r}; expected one of {OPEN_BANDIT_POLICIES}.")
    if campaign not in OPEN_BANDIT_CAMPAIGNS:
        raise ContractError(f"Unknown campaign {campaign!r}; expected one of {OPEN_BANDIT_CAMPAIGNS}.")
    return Path(data_dir) / policy / campaign / f"{campaign}.csv"


def _open_bandit_column(name) -> bool:
    """Columns the contract needs. The 34 to 80 user-item affinity columns and the timestamp are skipped."""
    lowered = str(name).strip().lower()
    return lowered in ("item_id", "position", "click", "propensity_score") or lowered.startswith("user_feature")


def read_open_bandit_log(path, *, max_rows: Optional[int] = None, seed: int = 0,
                         chunk_rows: int = 1_000_000) -> ParsedLog:
    """Read one Open Bandit campaign file of any size into the contract.

    Unlike ``parse_log_csv`` (which serves uploads and stops at 400,000 rows) this reads only
    the columns the contract uses, in chunks, with the hashed user features held as categories.
    A full-size replica of ``bts/all`` (about 12 million rounds) went through the whole run with a
    peak of 4.3 GB (results/one_off_checks.md).

    ``max_rows`` keeps a uniform random sample of that many rounds (not the first rows: the
    bts policy changes over the logging week, so a prefix would not represent it).
    """
    path = Path(path)
    if not path.exists():
        raise ContractError(f"No Open Bandit file at {path}.")
    try:
        header = pd.read_csv(path, nrows=0)
    except pd.errors.EmptyDataError:
        raise ContractError("The file is empty.")
    wanted = [c for c in header.columns if _open_bandit_column(c)]
    if not {"item_id", "click", "propensity_score"} <= {str(c).strip().lower() for c in wanted}:
        raise ContractError("This is not an Open Bandit campaign file: item_id, click and propensity_score are required.")
    dtypes = {c: "category" for c in wanted if str(c).strip().lower().startswith("user_feature")}
    chunks = list(pd.read_csv(path, usecols=wanted, dtype=dtypes, chunksize=chunk_rows))
    frame = chunks[0] if len(chunks) == 1 else _concat_categorical(chunks)
    del chunks
    rows_in_file = len(frame)
    if max_rows is not None and rows_in_file > max_rows:
        keep = np.sort(np.random.default_rng([int(seed), 9101]).choice(rows_in_file, size=int(max_rows), replace=False))
        frame = frame.iloc[keep]
    log = parse_log_frame(frame.reset_index(drop=True), context_dtype=np.float32)
    if rows_in_file > log.rows_read:
        log.dropped["not sampled (max_rows)"] = rows_in_file - log.rows_read
        log.rows_read = rows_in_file
    return log


def _concat_categorical(chunks: List[pd.DataFrame]) -> pd.DataFrame:
    """Concatenate chunks whose category columns may have met different levels."""
    from pandas.api.types import union_categoricals
    out = {}
    for col in chunks[0].columns:
        if isinstance(chunks[0][col].dtype, pd.CategoricalDtype):
            out[col] = union_categoricals([c[col] for c in chunks])
        else:
            out[col] = np.concatenate([c[col].to_numpy() for c in chunks])
    return pd.DataFrame(out)


def load_open_bandit(data_dir, policy: str, campaign: str, *, max_rows: Optional[int] = None,
                     seed: int = 0) -> ParsedLog:
    """One (behaviour policy, campaign) log from a copy of the Open Bandit Dataset."""
    return read_open_bandit_log(open_bandit_file(data_dir, policy, campaign), max_rows=max_rows, seed=seed)


def read_bts_prior(path, campaign: str) -> Tuple[np.ndarray, np.ndarray]:
    """The Beta prior ZOZO's Thompson sampler started the logging period with, per item.

    ``path`` is obp's ``obp/policy/conf/prior_bts.yaml``. The file is three blocks of plain
    number lists, so it is read without a YAML dependency.
    """
    values: Dict[str, Dict[str, List[float]]] = {}
    block = key = None
    for raw in Path(path).read_text(encoding="utf-8").splitlines():
        line = raw.split("#", 1)[0].rstrip()
        if not line.strip():
            continue
        stripped = line.strip()
        if not line.startswith(" ") and stripped.endswith(":"):
            block, key = stripped[:-1], None
            values[block] = {}
        elif stripped.endswith(":") and block is not None:
            key = stripped[:-1]
            values[block][key] = []
        elif stripped.startswith("-") and block is not None and key is not None:
            values[block][key].append(float(stripped[1:].strip()))
    try:
        alpha, beta = np.asarray(values[campaign]["alpha"]), np.asarray(values[campaign]["beta"])
    except KeyError:
        raise ContractError(f"The prior file has no alpha and beta for campaign {campaign!r}.")
    if len(alpha) != len(beta) or len(alpha) < 2 or np.any(alpha <= 0) or np.any(beta <= 0):
        raise ContractError("The prior file is malformed: alpha and beta must be positive and of equal length.")
    return alpha, beta


def bts_action_dist(alpha: np.ndarray, beta: np.ndarray, *, len_list: int = OPEN_BANDIT_POSITIONS,
                    n_sim: int = 200_000, rng: Optional[np.random.Generator] = None) -> np.ndarray:
    """P(item shown at each position) for Bernoulli Thompson sampling with fixed Beta parameters.

    Draw every item's click rate from its Beta distribution and show the top ``len_list`` in
    order, as the sampler does; repeat ``n_sim`` times. This is obp's
    ``BernoulliTS.compute_batch_action_dist``, vectorised. Returns (len_list, n_items).
    """
    rng = rng or np.random.default_rng(0)
    alpha, beta = np.asarray(alpha, dtype=float), np.asarray(beta, dtype=float)
    k = len(alpha)
    counts = np.zeros((len_list, k))
    done, chunk = 0, max(1, 2_000_000 // k)
    while done < n_sim:
        b = min(chunk, n_sim - done)
        theta = rng.beta(alpha, beta, size=(b, k))
        top = np.argpartition(-theta, len_list - 1, axis=1)[:, :len_list]
        order = np.argsort(-np.take_along_axis(theta, top, axis=1), axis=1)
        ranked = np.take_along_axis(top, order, axis=1)
        for position in range(len_list):
            counts[position] += np.bincount(ranked[:, position], minlength=k)
        done += b
    return counts / n_sim


# ------------------------------------------------------------------------------ evaluation
def _align(logged: ParsedLog, reference: Optional[ParsedLog], n_items: int):
    """Put both logs on one action index and one position index."""
    labels = set(logged.action_labels)
    if reference is not None:
        labels |= set(reference.action_labels)
    labels = sorted(labels, key=_label_sort_key)
    for i in range(max(0, n_items - len(labels))):
        labels.append(f"(unseen item {i + 1})")
    index = {label: i for i, label in enumerate(labels)}

    def remap(log: ParsedLog) -> np.ndarray:
        table = np.array([index[label] for label in log.action_labels])
        return table[log.action_code]

    positions = list(logged.position_labels) if logged.position_code is not None else []
    use_position = logged.position_code is not None
    ref_position = None
    if reference is not None and use_position and reference.position_code is not None:
        pos_index = {label: i for i, label in enumerate(positions)}
        extra = [label for label in reference.position_labels if label not in pos_index]
        for label in extra:
            pos_index[label] = len(positions)
            positions.append(label)
        table = np.array([pos_index[label] for label in reference.position_labels])
        ref_position = table[reference.position_code]
    return {
        "labels": labels,
        "logged_action": remap(logged),
        "reference_action": remap(reference) if reference is not None else None,
        "positions": positions if use_position else [],
        "logged_position": logged.position_code if use_position else None,
        "reference_position": ref_position,
    }


def _context_for_model(logged: ParsedLog) -> np.ndarray:
    return logged.context if logged.context.shape[1] else np.zeros((logged.n, 0))


def _supplied_table(item_probs: np.ndarray, labels: List[str], n_positions: int) -> np.ndarray:
    """Align a policy given by item id, (n_positions, n_items) or (n_items,), to the run's action index."""
    probs = np.asarray(item_probs, dtype=float)
    if probs.ndim == 1:
        probs = np.tile(probs, (n_positions, 1))
    if probs.ndim != 2 or probs.shape[0] != n_positions:
        raise ContractError(f"The supplied policy must give one row of item probabilities for each of the "
                            f"{n_positions} positions.")
    if probs.shape[1] != len(labels):
        raise ContractError(f"The supplied policy covers {probs.shape[1]:,} items but the logs have {len(labels):,}. "
                            "Set the number of items to the size of the catalogue.")
    ids, spare = [], []
    for label in labels:
        try:
            ids.append(int(label))
        except ValueError:
            ids.append(None)
    used = {i for i in ids if i is not None}
    if any(i < 0 or i >= probs.shape[1] for i in used):
        raise ContractError("The logs contain item ids outside the supplied policy.")
    spare = [i for i in range(probs.shape[1]) if i not in used]
    # Items no log ever showed sit at the end of the index; they take the ids nobody used.
    columns = [i if i is not None else spare.pop(0) for i in ids]
    table = probs[:, columns]
    if np.any(table < 0) or not np.allclose(table.sum(axis=1), 1.0, atol=1e-6):
        raise ContractError("The supplied policy's probabilities must be non-negative and sum to one at each position.")
    return table


@dataclass
class PreparedLog:
    """A logged-data contract aligned to the policy it will be used to evaluate."""

    data: LoggedData
    target_table: np.ndarray            # P(item | position): (n_positions, n_actions)
    target_kind: str
    target_label: str
    model_kind: str
    labels: List[str]
    notes: List[str]

    @property
    def n_positions(self) -> int:
        return self.target_table.shape[0]


def prepare_real_log(cfg: dict, logged: ParsedLog, reference: Optional[ParsedLog] = None, *,
                     target_item_probs: Optional[np.ndarray] = None,
                     target_label: Optional[str] = None) -> PreparedLog:
    """Align the logs and write the policy being evaluated as P(item | position)."""
    target_kind = "supplied" if target_item_probs is not None else cfg["target_policy"]
    if target_kind == "reference" and reference is None:
        raise ContractError("Choose a reference log to evaluate the reference log's policy.")

    aligned = _align(logged, reference, int(cfg.get("n_items") or 0))
    k = len(aligned["labels"])
    n_positions = max(1, len(aligned["positions"]))
    data = LoggedData(context=_context_for_model(logged), action=aligned["logged_action"], reward=logged.reward,
                      pscore=logged.pscore, n_actions=k, position=aligned["logged_position"],
                      n_positions=n_positions)
    data.validate()
    notes: List[str] = []

    if target_kind == "supplied":
        target_table = _supplied_table(target_item_probs, aligned["labels"], n_positions)
        target_label = target_label or "A supplied policy (item probabilities per position)"
    elif target_kind == "uniform":
        target_table = np.full((n_positions, k), 1.0 / k)
        target_label = f"Uniform random over {k:,} items"
    else:
        ref_action = aligned["reference_action"]
        if aligned["reference_position"] is not None:
            target_table = np.zeros((n_positions, k))
            np.add.at(target_table, (aligned["reference_position"], ref_action), 1.0)
            empty = target_table.sum(axis=1) == 0
            if empty.any():
                target_table[empty] = np.bincount(ref_action, minlength=k)
                notes.append("Some positions never appear in the reference log; its overall item mix is used there.")
            target_table = target_table / target_table.sum(axis=1, keepdims=True)
        else:
            freq = np.bincount(ref_action, minlength=k).astype(float)
            target_table = np.tile(freq / freq.sum(), (n_positions, 1))
            if data.position is not None:
                notes.append("The reference log has no position column, so one item mix is used for every position.")
        target_label = "The reference log's policy (item frequencies per position)"
        notes.append("The reference policy is estimated from how often it showed each item. For a policy that "
                     "changes over time, such as Thompson sampling, this is its average behaviour.")

    model_kind = cfg.get("model_kind", "auto")
    if model_kind == "auto":
        model_kind = "per_action" if (k <= 12 and n_positions == 1) else "additive"
    if not is_binary(data.reward):
        notes.append("Rewards are not all 0 or 1, so the reward model is a ridge regression instead of a "
                     "logistic one.")
    return PreparedLog(data=data, target_table=target_table, target_kind=target_kind, target_label=target_label,
                       model_kind=model_kind, labels=aligned["labels"], notes=notes)


def run_real_log(cfg: dict, logged: ParsedLog, reference: Optional[ParsedLog] = None, *,
                 labels: Optional[dict] = None, progress: ProgressFn = _noop,
                 should_stop: Callable[[], bool] = lambda: False,
                 target_item_probs: Optional[np.ndarray] = None,
                 target_label: Optional[str] = None) -> dict:
    """Evaluate a policy from another policy's logs and cross-check the result.

    The policy comes from ``cfg["target_policy"]`` (uniform, or the reference log's item mix),
    unless ``target_item_probs`` supplies it directly as P(item | position) by item id, for
    example a Thompson sampler's distribution from ``bts_action_dist``.
    """
    started = time.perf_counter()
    labels = labels or {}
    seed = int(cfg.get("seed", 0))
    ci_level, n_boot = float(cfg["ci_level"]), int(cfg["n_bootstrap"])

    progress("contract", 0.05, "Aligning actions and positions")
    prepared = prepare_real_log(cfg, logged, reference, target_item_probs=target_item_probs,
                                target_label=target_label)
    data, target_table, notes = prepared.data, prepared.target_table, prepared.notes
    target_kind, target_label, model_kind = prepared.target_kind, prepared.target_label, prepared.model_kind
    k, n_positions = data.n_actions, prepared.n_positions

    progress("gate", 0.2, "Fitting the reward model")
    q_logged, dm = fit_reward_model_rows(data, target_table, n_folds=int(cfg["n_folds"]),
                                         rng=stream(seed, 21, 0), model_kind=model_kind)
    progress("estimate", 0.5, "Running the estimators")
    result = evaluate_rows(data, target_table, q_logged, dm, clip=None if cfg["clip"] is None else float(cfg["clip"]),
                           n_bootstrap=n_boot,
                           ci_level=ci_level, rng=stream(seed, 22, 0))
    replicates = result.pop("_replicates")

    logged_avg = result["logged_average"]
    naive_row = {
        "key": "naive", "label": "Logged average", "short": "Naive", "family": ESTIMATOR_INFO["naive"]["family"],
        "value": logged_avg["value"], "low": logged_avg["low"], "high": logged_avg["high"], "se": logged_avg["se"],
        "lift": 0.0, "lift_low": None, "lift_high": None,
    }
    estimates = [naive_row] + result["estimates"]

    progress("crosscheck", 0.85, "Comparing with the observed click rate")
    observed = None
    if reference is not None:
        ref_rep = _reference_replicates(reference.reward, n_boot, stream(seed, 23, 0))
        ci = percentile_interval(ref_rep, ci_level) or {"low": None, "high": None, "se": None}
        observed = {"value": float(reference.reward.mean()), "low": ci["low"], "high": ci["high"],
                    "n": int(reference.n)}
        rep = {"naive": replicates["logged"], **{key: replicates[key] for key in ("dm", "ipw", "snipw", "dr", "dros")}}
        for row in estimates:
            row["error"] = row["value"] - observed["value"]
            row["relative_error"] = abs(row["error"]) / abs(observed["value"]) if observed["value"] else None
            gap = percentile_interval(rep[row["key"]] - ref_rep, ci_level)
            row["gap_low"], row["gap_high"] = (gap["low"], gap["high"]) if gap else (None, None)
            row["consistent"] = bool(gap["low"] <= 0.0 <= gap["high"]) if gap else None
    else:
        for row in estimates:
            row["error"] = row["relative_error"] = row["gap_low"] = row["gap_high"] = row["consistent"] = None

    by_key = {e["key"]: e for e in estimates}
    flag = result["diagnostics"]["flag"]["level"]
    verdict = _verdict(by_key, observed, flag)
    progress("crosscheck", 1.0, "Done")
    return {
        "kind": "real_log",
        "config": cfg,
        "stages": [{"key": key, "label": label} for key, label in STAGES],
        "labels": labels,
        "contract": {
            "logged": logged.stats(),
            "reference": reference.stats() if reference is not None else None,
            "n_actions": k, "n_positions": n_positions, "context_dim": int(data.context.shape[1]),
            "notes": notes,
        },
        "target": {"kind": target_kind, "label": target_label},
        "model_kind": model_kind,
        "observed": observed,
        "estimates": estimates,
        "diagnostics": result["diagnostics"],
        "shrinkage_lambda": result["shrinkage_lambda"],
        "verdict": verdict,
        "summary": {
            "headline": verdict["headline"], "flag": flag,
            "dr": by_key["dr"]["value"], "logged_average": by_key["naive"]["value"],
            "observed": observed["value"] if observed else None,
            "dr_relative_error": by_key["dr"]["relative_error"],
            "rows": int(data.n),
        },
        "elapsed_ms": int((time.perf_counter() - started) * 1000),
    }


def _reference_replicates(reward: np.ndarray, n_boot: int, rng: np.random.Generator) -> np.ndarray:
    """Bootstrap replicates of the other log's average reward."""
    n = len(reward)
    if n > _EXACT_REFERENCE_BOOTSTRAP_ROWS and is_binary(reward):
        # Resampling n clicks-or-not with replacement and averaging is exactly a binomial draw.
        return rng.binomial(n, float(reward.mean()), size=n_boot) / n
    return bootstrap_means(reward[:, None], n_boot, rng)[:, 0]


def _verdict(by_key: Dict[str, dict], observed: Optional[dict], flag: str) -> dict:
    dr = by_key["dr"]
    if observed is None:
        return {"headline": "Estimated without a cross-check.", "outcome": "no_reference",
                "consistent": None, "flag_level": flag}
    if dr["consistent"]:
        headline = "The estimate agrees with the observed click rate."
        outcome = "agrees"
    else:
        headline = "The estimate and the observed click rate disagree."
        outcome = "disagrees"
    return {"headline": headline, "outcome": outcome, "consistent": dr["consistent"], "flag_level": flag,
            "naive_consistent": by_key["naive"]["consistent"]}


# ------------------------------------------------------------------------------ demo data
def generate_demo_logs(n: int = 20000, n_items: int = 20, seed: int = 7) -> Dict[str, pd.DataFrame]:
    """Two synthetic logs laid out like Open Bandit Dataset files, for the format/plumbing test.

    These are NOT ZOZO data. They exist so that the layout, the upload flow and the
    cross-policy check can be exercised without downloading anything: a 'bts-like'
    policy that favours items it believes are good, and a uniform random policy, both
    run on the same simulated shoppers. A pass here says the plumbing works. Evidence
    about real logs comes from ``scripts/run_open_bandit.py`` on the dataset itself.
    """
    rng = np.random.default_rng([seed, 9001])
    n_positions = 3
    levels = [4, 6, 3, 5]
    item_quality = rng.normal(0.0, 0.7, size=n_items)
    position_effect = np.array([0.35, 0.0, -0.3])
    interaction = [rng.normal(0.0, 0.35, size=(lv, n_items)) for lv in levels]
    # The bts-like policy has a noisy view of item quality and plays a softmax over it.
    belief = item_quality + rng.normal(0.0, 0.35, size=n_items)
    bts = np.exp(2.2 * belief)
    bts = bts / bts.sum()
    uniform = np.full(n_items, 1.0 / n_items)

    def simulate(policy_probs: np.ndarray, tag: int) -> pd.DataFrame:
        r = np.random.default_rng([seed, 9002, tag])
        features = [r.integers(0, lv, size=n) for lv in levels]
        position = r.integers(0, n_positions, size=n)
        item = r.choice(n_items, size=n, p=policy_probs)
        logit = -3.0 + item_quality[item] + position_effect[position]
        for f, table in zip(features, interaction):
            logit = logit + table[f, item]
        click = (r.random(n) < 1.0 / (1.0 + np.exp(-logit))).astype(int)
        frame = pd.DataFrame({
            "timestamp": pd.date_range("2019-11-24", periods=n, freq="s").strftime("%Y-%m-%d %H:%M:%S"),
            "item_id": item,
            "position": position + 1,
            "click": click,
            "propensity_score": policy_probs[item],
        })
        for j, f in enumerate(features):
            frame[f"user_feature_{j}"] = [f"u{j}_{v:02d}" for v in f]
        return frame

    return {"bts": simulate(bts, 1), "random": simulate(uniform, 2)}


def demo_csv_bytes(frame: pd.DataFrame) -> bytes:
    buffer = io.StringIO()
    frame.to_csv(buffer, index=True)   # Open Bandit files carry an unnamed index column
    return buffer.getvalue().encode("utf-8")


CONTRACT_TEMPLATE = (
    "action,reward,pscore,position,x_age,x_region\n"
    "3,0,0.25,1,31,north\n"
    "1,1,0.40,2,45,south\n"
    "0,0,0.10,1,27,north\n"
    "2,0,0.25,3,52,east\n"
    "1,0,0.40,1,38,south\n"
)
