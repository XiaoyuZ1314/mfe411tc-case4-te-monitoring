"""Parameters for the reported five-fault comparison."""

FAULTS = (1, 4, 5, 6, 7)
PLOT_FAULTS = (4, 5)
DYNAMIC_LAG = 2
FIT_END = 350                  # Half-open slices of the normal training record.
VALIDATION_END = 450
VARIANCE_RETAINED = 0.95
SCALE_QUANTILE = 0.99
TARGET_FALSE_ALARM_RATE = 0.02
ONSET = 160                    # Zero-based index of the first affected test sample.
SAMPLE_MINUTES = 3
WARMUP_ROUNDS = 2
MEASURED_ROUNDS = 20

