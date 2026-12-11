# Static and dynamic PCA for Tennessee Eastman fault monitoring

Compare static PCA with two-lag dynamic PCA on five labelled Tennessee Eastman fault trajectories from the MFE411TC five-fault course subset. This repository supplies the Python source, settings and archived timing summary. Use your authorised local copy of the course data.

## Run the experiment

Clone the repository or extract the ZIP, then open a terminal in the directory containing `experiment.py`. Use a Python environment with the packages in `requirements.txt`. Tested on Windows with Python 3.14.7. The example assumes the course project is a sibling directory. Replace the relative data path with the location on your computer.

```sh
python -m pip install -r requirements.txt
python experiment.py --data "../TE_project/data/subset_5faults" --out results
```

The data directory must contain `labels.csv` and `features/`. The feature directory needs the original train and test CSVs for d00, d01, d04, d05, d06 and d07 with their original names. To verify the teaching baseline against the instructor’s `code/pca_demo/pca_fault_scan_summary.csv` when available, use the full-project entry point.

```sh
python experiment.py --kit "../TE_project" --out results
```

## Outputs

- `table1.csv` reproduces Table I. Each cell is static / dynamic, in percent. FAR uses eligible healthy readings before injection, FDR uses affected readings, and balanced accuracy averages FDR and specificity.
- `table2.csv` reproduces Table II. The five delay rows come from the supplied trajectories. Each cell gives elapsed sampling intervals / minutes. The default protocol uses the original benchmark medians from `reported_timing.json` for the two software timing rows. Differences are dynamic minus static, calculated before rounding.
- `table2_local.csv` substitutes timings actually measured on the current machine. The fresh median and quartiles appear in `timing.json`. Archived and fresh timings can differ even on the same computer. If a timing protocol setting is changed, both table files use the fresh measurements.
- `figure1.png` plots the normalised T² and Q statistics for both cooling faults. `figure2.png` shows the same runs over time with injection and first detection marked.
- `figure3_first_alarm_contributions.png` puts the T² and Q traces, known fault interval and first affected alarm alongside the three largest per-channel Q shares for each fault and model. The shares use total Q across all channels. For DPCA, each channel’s squared residuals are summed across the current and lagged positions. The ranking identifies channels to investigate.
- `first_alarm_contributions.csv` records the channel and unrounded Q share for each bar. A run without an affected alarm has no contribution rows.
- `performance.csv` contains unrounded rates, counts and delays. The other CSVs record the data audit, teaching baseline, control limits, healthy alarm counts and persistence by time block.

## Protocol and settings

`config.py` defines the normal-data split, retained variance, lag order, joint alarm target, case selection and benchmark repetitions. Keep the default settings to reproduce the paper. The course subset spans 52 channels in a fixed order. The teaching baseline uses the original inclusive delay convention and calibrates on the healthy test file. The paired comparison uses separate settings and data partitions.

Fit on the first 350 healthy training readings, validate on the next 100 and hold out the last 50. Standardise each channel using training statistics. Centre each design matrix and retain 95% of variance. The SVD and quantile calculations use no random seed. Reset the history at each file or partition boundary and evaluate both models at the same valid timestamps. Calibrate the joint T²-or-Q decision on healthy validation scores. Use the independent healthy run and each complete fault test file for final evaluation. A delay of zero means an alarm at the first affected reading, sample 161. An undetected run has no delay estimate.

For timing, use one numerical thread, two warm-up rounds and twenty measured rounds with alternating model order. Each online repeat averages 957 successive single-observation calls. It includes window construction, standardisation, projection, residual formation and the decision. Quartiles summarise repeat averages. Independent installations may produce small numerical or font-rendering differences.

The measurements and teaching example were supplied for MFE411TC. OpenAI Codex assisted with implementation, execution, verification and writing.

