"""Evaluate static and lagged PCA on the authorised five-fault TE course subset."""
import csv

import numpy as np

NAMES = [f"XMEAS_{i}" for i in range(1, 42)] + [f"XMV_{i}" for i in range(1, 12)]


def read_file(folder, name, expected_rows):
    """Enforce the course schema and reject invalid numeric measurements."""
    path = folder / name
    with path.open(encoding="utf-8-sig") as stream:
        if next(csv.reader(stream)) != NAMES:
            raise ValueError(f"Unexpected sensor order in {name}")
        values = np.loadtxt(stream, delimiter=",")
    if values.shape != (expected_rows, 52) or not np.isfinite(values).all():
        raise ValueError(f"Invalid shape or non-finite value in {name}")
    return values


def history(x, lag):
    """Arrange current and earlier measurements without crossing a file boundary."""
    return np.hstack([x[lag-j:len(x)-j] for j in range(lag+1)])


class Monitor:
    """Standardise sensors on training data and retain the requested fraction of window variance."""
    def __init__(self, train, lag, retained):
        """Fit the scaler and PCA basis to the supplied healthy partition."""
        self.lag = lag
        self.mean, self.scale = train.mean(axis=0), train.std(axis=0)
        if np.any(self.scale == 0):
            raise ValueError("Constant training channel")
        design = history((train-self.mean)/self.scale, lag)
        # Each lagged position has its own mean in the training design matrix.
        self.center = design.mean(axis=0)
        _, singular, vectors = np.linalg.svd(design-self.center, full_matrices=False)
        variance = singular**2 / (len(design)-1)
        rank = np.searchsorted(np.cumsum(variance), retained * variance.sum()) + 1
        self.axes = vectors[:rank]
        self.variance = variance[:rank]

    def scores(self, data):
        """Return score distance, residual energy and squared residual by sensor."""
        x = history((data-self.mean)/self.scale, self.lag) - self.center
        pc = x @ self.axes.T
        residual = (x - pc @ self.axes)**2
        # Sum each physical channel's squared residual across all its lagged positions.
        by_sensor = residual.reshape(len(x), self.lag+1, 52).sum(axis=1)
        return np.column_stack(((pc**2 / self.variance).sum(axis=1), by_sensor.sum(axis=1))), by_sensor


def write_rows(path, rows, fieldnames=None):
    """Write CSV records with explicit headers when an output can have no rows."""
    with path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=fieldnames if fieldnames is not None else rows[0])
        writer.writeheader()
        writer.writerows(rows)



