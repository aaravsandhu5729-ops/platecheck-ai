"""Synthetic measurement generation, feature extraction and binary classification."""
from __future__ import annotations

import csv
import math
import random
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from statistics import mean, pstdev

ROW_NAMES = "ABCDEFGH"
FEATURE_NAMES = (
    "z_prime", "negative_mean", "positive_mean", "negative_sd",
    "positive_sd", "edge_delta", "row_delta", "control_outlier_fraction",
)
FAULTS = ("edge_bias", "row_drift", "control_noise", "low_separation", "high_background")


@dataclass(frozen=True)
class Well:
    plate: str
    batch: str
    row: str
    col: int
    role: str
    value: float


def role_for(col: int) -> str:
    return "negative" if col <= 2 else "positive" if col >= 11 else "sample"


def simulate(out: Path, seed: int = 42, batches: int = 30, per_batch: int = 12) -> None:
    """Write explicitly fictional readings and separately stored injected fault labels.

    Fault mechanisms affect numerical instrument readings, not biological experiments.
    Batch offsets intentionally create correlated observations.
    """
    if batches < 5 or per_batch < 4:
        raise ValueError("Use at least 5 batches and 4 plates per batch.")
    out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    with (out / "measurements.csv").open("w", newline="") as wf, (
        out / "labels.csv"
    ).open("w", newline="") as lf:
        w = csv.writer(wf)
        lab = csv.writer(lf)
        w.writerow(("plate_id", "batch_id", "row", "column", "role", "reading"))
        lab.writerow(("plate_id", "batch_id", "injected_fault", "fault_type"))
        for b in range(batches):
            batch = f"B{b:03d}"
            batch_offset = rng.gauss(0, 0.035)
            batch_noise = rng.uniform(0.025, 0.055)
            for p in range(per_batch):
                plate = f"{batch}-P{p:03d}"
                faulty = rng.random() < 0.42
                fault = rng.choice(FAULTS) if faulty else "none"
                strength = rng.uniform(0.35, 1.0)
                neg = 0.15 + batch_offset + rng.gauss(0, 0.035)
                pos = 0.9 + batch_offset + rng.gauss(0, 0.045)
                if fault == "low_separation":
                    pos -= 0.35 * strength
                if fault == "high_background":
                    neg += 0.3 * strength
                    pos += 0.2 * strength
                lab.writerow((plate, batch, int(faulty), fault))
                for i, row in enumerate(ROW_NAMES):
                    for col in range(1, 13):
                        role = role_for(col)
                        expected = neg if role == "negative" else pos if role == "positive" else rng.uniform(neg, max(pos, neg))
                        sigma = batch_noise * (1 + 2.4 * strength if fault == "control_noise" and role != "sample" else 1)
                        reading = expected + rng.gauss(0, sigma)
                        # Normal and faulty plates overlap; this is intentionally not a separable toy.
                        reading += 0.012 * ((i - 3.5) / 3.5)
                        if fault == "edge_bias" and i in (0, 7):
                            reading += 0.24 * strength
                        if fault == "row_drift":
                            reading += 0.27 * strength * ((i - 3.5) / 3.5)
                        w.writerow((plate, batch, row, col, role, f"{max(reading, 0):.6f}"))


def read_wells(path: Path) -> dict[str, list[Well]]:
    plates: dict[str, list[Well]] = defaultdict(list)
    with path.open(newline="") as f:
        reader = csv.DictReader(f)
        required = {"plate_id", "batch_id", "row", "column", "role", "reading"}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError("Measurement CSV is missing required columns.")
        for line, rec in enumerate(reader, 2):
            try:
                well = Well(rec["plate_id"], rec["batch_id"], rec["row"], int(rec["column"]), rec["role"], float(rec["reading"]))
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(f"Invalid measurement at line {line}.") from exc
            if (
                not well.plate or not well.batch or well.row not in ROW_NAMES
                or not 1 <= well.col <= 12 or well.role != role_for(well.col)
                or not math.isfinite(well.value) or well.value < 0
            ):
                raise ValueError(f"Invalid reading or coordinate at line {line}.")
            plates[well.plate].append(well)
    if not plates:
        raise ValueError("No measurements found.")
    for plate, wells in plates.items():
        coords = [(w.row, w.col) for w in wells]
        if len(coords) != 96 or len(set(coords)) != 96:
            raise ValueError(f"Plate {plate} must contain exactly 96 distinct wells.")
        if len({w.batch for w in wells}) != 1:
            raise ValueError(f"Plate {plate} spans multiple batches.")
    return dict(plates)


def read_labels(path: Path) -> dict[str, tuple[str, int, str]]:
    labels = {}
    with path.open(newline="") as f:
        reader = csv.DictReader(f)
        if not {"plate_id", "batch_id", "injected_fault", "fault_type"}.issubset(reader.fieldnames or []):
            raise ValueError("Label CSV is missing required columns.")
        for row in reader:
            plate, batch, fault = row["plate_id"], row["batch_id"], row["fault_type"]
            label = int(row["injected_fault"])
            if (not plate or not batch or plate in labels or label not in (0, 1)
                    or fault not in ("none", *FAULTS) or (fault == "none") != (label == 0)):
                raise ValueError(f"Invalid or duplicate label for {plate}.")
            labels[plate] = (batch, label, fault)
    return labels


def features(wells: list[Well]) -> tuple[float, ...]:
    """Derive control-only features; sample values and fault labels are never used."""
    neg = [w for w in wells if w.role == "negative"]
    pos = [w for w in wells if w.role == "positive"]
    nv, pv = [w.value for w in neg], [w.value for w in pos]
    nmean, pmean = mean(nv), mean(pv)
    nsd, psd = pstdev(nv), pstdev(pv)
    separation = abs(pmean - nmean)
    zprime = 1 - 3 * (nsd + psd) / max(separation, 1e-6)
    zprime = max(-10.0, zprime)
    edge_delta = mean(abs(mean(w.value for w in cc if w.row in "AH") -
                          mean(w.value for w in cc if w.row not in "AH")) for cc in (neg, pos))
    row_delta = mean(abs(mean(w.value for w in cc if w.row in "AB") -
                         mean(w.value for w in cc if w.row in "GH")) for cc in (neg, pos))
    outlier_fraction = sum(abs(x - m) > 0.15 for values, m in ((nv,nmean),(pv,pmean)) for x in values) / 32
    return (zprime, nmean, pmean, nsd, psd, edge_delta, row_delta, outlier_fraction)


def baseline(x: tuple[float, ...]) -> int:
    """Illustrative, fixed-before-benchmark rule; thresholds are not clinical or assay specifications."""
    z, neg, pos, ns, ps, edge, row, outliers = x
    return int(z < 0.50 or neg > 0.29 or neg + 0.50 > pos
               or edge > 0.10 or row > 0.14 or outliers > 0.10)


def grouped_split(groups: list[str], seed: int = 42, holdout_fraction: float = 0.25) -> tuple[list[int], list[int]]:
    if not 0 < holdout_fraction < 1:
        raise ValueError("Holdout fraction must be between 0 and 1.")
    batches = sorted(set(groups))
    if len(batches) < 2:
        raise ValueError("At least two batches are needed.")
    random.Random(seed).shuffle(batches)
    count = min(len(batches)-1, max(1, round(len(batches) * holdout_fraction)))
    held = set(batches[:count])
    return [i for i,g in enumerate(groups) if g not in held], [i for i,g in enumerate(groups) if g in held]


def sigmoid(z: float) -> float:
    return 1.0 / (1.0 + math.exp(-max(-40.0, min(40.0, z))))


@dataclass
class LogisticModel:
    center: tuple[float, ...]
    scale: tuple[float, ...]
    weights: tuple[float, ...]
    intercept: float

    def probability(self, row: tuple[float, ...]) -> float:
        scaled = [(v-m)/s for v,m,s in zip(row, self.center, self.scale)]
        return sigmoid(self.intercept + sum(a*b for a,b in zip(scaled,self.weights)))


def fit_model(x: list[tuple[float, ...]], y: list[int], epochs: int = 350, rate: float = .06, penalty: float = .03) -> LogisticModel:
    """Regularized logistic regression, full-batch GD; fit scaling on train split only."""
    if not x or len(x) != len(y) or set(y) != {0, 1}:
        raise ValueError("Training set requires aligned features and both labels.")
    columns = list(zip(*x))
    center = tuple(mean(c) for c in columns)
    scale = tuple(max(pstdev(c), 1e-8) for c in columns)
    xn = [tuple((v-m)/s for v,m,s in zip(row,center,scale)) for row in x]
    weights = [0.0] * len(center)
    intercept = 0.0
    n = len(xn)
    for _ in range(epochs):
        gradient = [0.0] * len(center)
        bias = 0.0
        for row,label in zip(xn,y):
            error = sigmoid(intercept + sum(a*b for a,b in zip(row, weights))) - label
            bias += error
            for j, v in enumerate(row):
                gradient[j] += error * v
        weights = [w-rate*(g/n + penalty*w) for w,g in zip(weights,gradient)]
        intercept -= rate * bias / n
    return LogisticModel(center, scale, tuple(weights), intercept)


def metrics(actual: list[int], predicted: list[int]) -> dict:
    if not actual or len(actual) != len(predicted):
        raise ValueError("Aligned non-empty vectors are required.")
    if not set(actual).issubset({0,1}) or not set(predicted).issubset({0,1}):
        raise ValueError("Binary labels are required.")
    tp = sum(a == p == 1 for a,p in zip(actual,predicted))
    tn = sum(a == p == 0 for a,p in zip(actual,predicted))
    fp = sum(a == 0 and p == 1 for a,p in zip(actual,predicted))
    fn = sum(a == 1 and p == 0 for a,p in zip(actual,predicted))
    div = lambda a,b: a/b if b else None
    rec, spec = div(tp,tp+fn), div(tn,tn+fp)
    return {"n":len(actual), "tp":tp, "tn":tn, "fp":fp, "fn":fn, "accuracy":div(tp+tn,len(actual)),
            "precision":div(tp,tp+fp), "recall":rec, "specificity":spec,
            "balanced_accuracy":(rec+spec)/2 if rec is not None and spec is not None else None,
            "f1":div(2*tp,2*tp+fp+fn)}


def benchmark(source: Path, seed: int = 42) -> tuple[dict, list[dict]]:
    plates = read_wells(source / "measurements.csv")
    labels = read_labels(source / "labels.csv")
    if set(plates) != set(labels):
        raise ValueError("Measurements and labels must contain exactly the same plate IDs.")
    ids = sorted(plates)
    for plate in ids:
        if plates[plate][0].batch != labels[plate][0]:
            raise ValueError(f"Batch mismatch for {plate}.")
    groups = [labels[p][0] for p in ids]
    x = [features(plates[p]) for p in ids]
    y = [labels[p][1] for p in ids]
    train,test = grouped_split(groups,seed)
    model = fit_model([x[i] for i in train], [y[i] for i in train])
    estimates = []
    for i in test:
        probability = model.probability(x[i])
        p = ids[i]
        estimates.append({"plate_id":p, "batch_id":groups[i], "synthetic_label":y[i],
                          "fault_type":labels[p][2], "baseline":baseline(x[i]), "ml":int(probability>=.5),
                          "ml_score":round(probability,6)})
    by_fault = defaultdict(list)
    for item in estimates:
        by_fault[item["fault_type"]].append(item)
    result = {
        "data_notice":"Synthetic measurement simulation only; not a clinical or wet-lab validation.",
        "seed":seed, "total_plates":len(ids), "total_batches":len(set(groups)),
        "train_plates":len(train), "holdout_plates":len(test),
        "train_batches":sorted({groups[i] for i in train}), "holdout_batches":sorted({groups[i] for i in test}),
        "holdout_fault_counts":dict(Counter(labels[ids[i]][2] for i in test)),
        "baseline":metrics([y[i] for i in test],[a["baseline"] for a in estimates]),
        "logistic_regression":metrics([y[i] for i in test],[a["ml"] for a in estimates]),
        "feature_names":list(FEATURE_NAMES),
        "model_parameters":{"center":list(model.center),"scale":list(model.scale),"weights":list(model.weights),"intercept":model.intercept},
        "per_fault":{name:{"n":len(items), "baseline_correct":sum(i["synthetic_label"]==i["baseline"] for i in items),
                            "ml_correct":sum(i["synthetic_label"]==i["ml"] for i in items)} for name,items in sorted(by_fault.items())},
    }
    return result, estimates
