"""Evaluate static and dynamic PCA on a local Tennessee Eastman course subset."""
import argparse
import csv
import json
import platform
from pathlib import Path
from time import perf_counter_ns

import numpy as np
from threadpoolctl import threadpool_limits

import config as cfg
from exhibits import make_figures, make_tables
from model import Monitor, read_file, write_rows


def audit(folder):
    """Match each feature row to its one-based sample label."""
    with (folder / "labels.csv").open(encoding="utf-8-sig") as src:
        labels = list(csv.DictReader(src))
    files, inventory = {}, []
    for fault in (0, *cfg.FAULTS):
        for phase in ("train", "test"):
            name = f"d{fault:02}_{phase}.csv"
            n = 960 if phase == "test" else (480 if fault else 500)
            data = read_file(folder / "features", name, n)
            rows = [r for r in labels if r["file"] == name]
            # Fault training files start in the affected state. Test files inject at ONSET.
            states = [int(fault != 0 and (phase == "train" or i >= cfg.ONSET)) for i in range(n)]
            if len(rows) != n or any(
                (int(r["sample_index"]), int(r["fault_id"]), int(r["is_fault"])) != (i+1, fault, states[i])
                for i, r in enumerate(rows)
            ):
                raise ValueError(f"Label count, order or state mismatch in {name}")
            files[name] = data
            inventory.append(dict(file=name, rows=n, affected=sum(states), duplicates=n-len(np.unique(data, axis=0))))
    if len(labels) != sum(r["rows"] for r in inventory):
        raise ValueError("Unexpected rows in labels.csv")
    return files, inventory


def baseline(files, reference):
    """The teaching example uses inclusive delay and the full healthy test record for limits."""
    model = Monitor(files["d00_train.csv"], 0, retained=.95)
    limits = np.quantile(model.scores(files["d00_test.csv"])[0], .99, axis=0)
    rows = []
    for fault in cfg.FAULTS:
        alarm = (model.scores(files[f"d{fault:02}_test.csv"])[0] > limits).any(axis=1)
        hits = np.flatnonzero(alarm[cfg.ONSET:])
        rows.append(dict(fault=fault, far=alarm[:cfg.ONSET].mean(), fdr=alarm[cfg.ONSET:].mean(),
                         course_delay=int(hits[0]+1) if hits.size else None))
    if reference and reference.is_file():
        # The instructor CSV rounds rates to four decimal places.
        with reference.open(encoding="utf-8-sig") as src:
            refs = {int(r["fault_id"]): r for r in csv.DictReader(src)}
        for row in rows:
            ref = refs[row["fault"]]
            if row["course_delay"] != int(ref["delay"]) or any(abs(row[key]-float(ref[key])) > .000051 for key in ("far","fdr")):
                raise ValueError(f"Course baseline mismatch for IDV({row['fault']})")
        print("All five course baseline rows agree with the supplied instructor summary.")
    return rows


def benchmark(train, stream, limits):
    """Alternate model order; measure one observation and its alarm decision at a time."""
    lag = cfg.DYNAMIC_LAG
    records = {k: [[], []] for k in (0, lag)}
    for rep in range(cfg.WARMUP_ROUNDS + cfg.MEASURED_ROUNDS):
        for k in ((0, lag) if rep % 2 == 0 else (lag, 0)):
            start = perf_counter_ns()
            model = Monitor(train, k, cfg.VARIANCE_RETAINED)
            fit_ms = (perf_counter_ns()-start) / 1e6
            # Seed each model with the history it needs to score the same next reading.
            window = stream[lag-k:lag+1].copy()
            incoming = stream[lag+1:]
            start = perf_counter_ns()
            for sample in incoming:
                if k:
                    window[:-1] = window[1:]
                window[-1] = sample
                (model.scores(window)[0][0] > limits[k]).any()
            score_us = (perf_counter_ns()-start) / len(incoming) / 1e3
            if rep >= cfg.WARMUP_ROUNDS:
                records[k][0].append(fit_ms)
                records[k][1].append(score_us)
    return {str(k): [np.quantile(values, [.25, .5, .75]).tolist() for values in pair]
            for k, pair in records.items()}


def run(folder, out, reference=None):
    """Reproduce the teaching baseline, evaluate both monitors and generate the exhibits."""
    files, inventory = audit(folder)
    out.mkdir(parents=True, exist_ok=True)
    write_rows(out / "audit.csv", inventory)
    write_rows(out / "baseline.csv", baseline(files, reference))
    normal = files["d00_train.csv"]
    # Fit and calibrate on separate chronological partitions of the normal training file.
    train, validation, holdout = np.split(normal, [cfg.FIT_END, cfg.VALIDATION_END])
    lag = cfg.DYNAMIC_LAG
    prefix = cfg.ONSET - lag
    if not 0 < lag < min(len(train), len(validation), len(holdout), cfg.ONSET):
        raise ValueError("Lag must leave eligible samples in every segment.")
    metrics, calibration, limits, panels = [], [], {}, {}
    for k in (0, lag):
        model = Monitor(train, k, cfg.VARIANCE_RETAINED)

        def aligned(segment):
            # Reset history, then compare both models at identical original timestamps.
            scores, residuals = model.scores(segment)
            return scores[lag-k:], residuals[lag-k:]

        valid = aligned(validation)[0]
        # Put T² and Q on comparable scales, then calibrate their joint OR alarm
        # using the upper quantile of the larger scaled statistic at each timestamp.
        scale = np.quantile(valid, cfg.SCALE_QUANTILE, axis=0)
        limit = scale * np.quantile((valid/scale).max(axis=1), 1-cfg.TARGET_FALSE_ALARM_RATE)
        limits[k] = limit

        def count(segment):
            """Count alarms at the eligible timestamps of a healthy partition."""
            return int((aligned(segment)[0] > limit).any(axis=1).sum())

        calibration.append(dict(lag=k, rank=len(model.axes), T2=limit[0], Q=limit[1],
                                validation=count(validation), hold=count(holdout), normal=count(files["d00_test.csv"])))
        for fault in cfg.FAULTS:
            scores, residuals = aligned(files[f"d{fault:02}_test.csv"])
            ratios = scores / limit
            alarm = (ratios > 1).any(axis=1)
            affected = alarm[prefix:]
            fp, tp = int(alarm[:prefix].sum()), int(affected.sum())
            hits = np.flatnonzero(affected)
            # Index zero in the affected segment is the injection instant.
            delay = int(hits[0]) if hits.size else None
            far, fdr = fp/prefix, tp/len(affected)
            metrics.append(dict(fault=fault, lag=k, FP=fp, FN=len(affected)-tp, FAR=far, FDR=fdr,
                                BA=(1-far+fdr)/2, delay=delay,
                                minutes=None if delay is None else delay*cfg.SAMPLE_MINUTES))
            # Keep the per-channel Q contributions at the same sample used for delay.
            first_contributions = None if delay is None else residuals[prefix + delay].copy()
            panels[fault, k] = (ratios, delay, first_contributions)
    write_rows(out / "performance.csv", metrics)
    write_rows(out / "calibration.csv", calibration)
    times = benchmark(train, files["d00_test.csv"], limits)
    (out / "timing.json").write_text(json.dumps(dict(cpu=platform.processor(), numpy=np.__version__, times=times), indent=2))
    make_figures(out, panels, prefix)
    make_tables(out, metrics, times)
    print(f"Three figures, tables and audit outputs written to {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--data", type=Path, help="Subset directory containing features/ and labels.csv")
    source.add_argument("--kit", type=Path, help="Full TE_project directory (also checks the teaching CSV if present)")
    parser.add_argument("--out", type=Path, default=Path("results"))
    args = parser.parse_args()
    # The full kit can also cross-check the baseline against the instructor's CSV.
    folder = args.data if args.data else args.kit / "data/subset_5faults"
    reference = args.kit / "code/pca_demo/pca_fault_scan_summary.csv" if args.kit else None
    # Use one numerical-library thread to follow the report's timing protocol.
    with threadpool_limits(limits=1):
        run(folder, args.out, reference)

