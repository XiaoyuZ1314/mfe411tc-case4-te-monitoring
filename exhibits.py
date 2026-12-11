"""Render report figures, per-fault contribution plots and comparison tables."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FuncFormatter, MaxNLocator, NullFormatter, PercentFormatter
import numpy as np

import config as cfg
from model import NAMES, write_rows


def make_figures(out, panels, prefix):
    """Use original sample indices and a control limit of one on both plotted scales."""
    onset_sample = cfg.ONSET + 1
    figs=[plt.subplots(2,2,figsize=(8,6),layout='constrained') for _ in range(2)]
    persistence=[]
    for i,f in enumerate(cfg.PLOT_FAULTS):
        for j,k in enumerate((0, cfg.DYNAMIC_LAG)):
            r,d,_=panels[f,k]; title=f'IDV({f})  |  '+('Static PCA' if k==0 else 'DPCA')
            active=(r[prefix:]>1).any(axis=1)
            bounds=np.r_[-1,np.flatnonzero(active),len(active)]
            persistence.append(dict(fault=f,lag=k,longest_unflagged=int(np.diff(bounds).max()-1),
                                    **{f'block_{b+1}':int(chunk.sum()) for b,chunk in enumerate(np.array_split(active,4))}))
            ax=figs[0][1][i,j]
            for segment,color,label in [(r[prefix:],'#bc602e','Affected'),(r[:prefix],'#166789','Normal')]:
                ax.scatter(*segment.T,s=6,color=color,alpha=.65,label=label)
            ax.axvline(1,c='black',ls='--',lw=.8);ax.axhline(1,c='black',ls='--',lw=.8)
            ax.set(xscale='log',yscale='log',xlabel='T² / limit',ylabel='Q / limit',title=title)
            # Keep readable ticks when four logarithmic panels share a printed page.
            for axis,span in ((ax.xaxis,ax.get_xlim()),(ax.yaxis,ax.get_ylim())):
                marks=[v for v in (.0625,.25,1,4,16,64,256) if span[0]<=v<=span[1]]
                axis.set_major_locator(FixedLocator(marks))
                axis.set_major_formatter(FuncFormatter(lambda value,pos: f'{value:g}'))
                axis.set_minor_formatter(NullFormatter())
            ax.legend(fontsize=8)
            ax=figs[1][1][i,j]; t=np.arange(cfg.DYNAMIC_LAG+1, cfg.DYNAMIC_LAG+1+len(r))
            ax.plot(t,r[:,0],lw=.65,color='#166789',label='T² / limit')
            ax.plot(t,r[:,1],lw=.7,color='#bc602e',label='Q / limit')
            ax.axhline(1,color='black',ls='--',lw=.9);ax.axvline(onset_sample,color='#6e597c',ls=':',lw=1.3)
            if d is not None:
                idx=prefix+d; ax.scatter(onset_sample+d,r[idx].max(),s=28,marker='D',color='#813460',zorder=4)
            ax.set(yscale='log',xlabel='Original sample',ylabel='Statistic / limit',title=title+'  |  first '+(str(onset_sample+d) if d is not None else 'none'))
            ax.legend(fontsize=7)
    for num,(fig,axes) in enumerate(figs,1):
        fig.savefig(out/f'figure{num}.png',dpi=210)
        plt.close(fig)
    write_rows(out/'persistence.csv',persistence)
    make_contribution_figure(out, panels, prefix)


def make_contribution_figure(out, panels, prefix):
    """Plot each monitoring trace next to its three largest Q shares at first alarm."""
    figure, axes = plt.subplots(
        len(cfg.FAULTS), 4, figsize=(15, 2.3 * len(cfg.FAULTS) + 0.8),
        layout="constrained", squeeze=False, width_ratios=(2.2, 1, 2.2, 1),
    )
    figure.get_layout_engine().set(w_pad=0.10, h_pad=0.08)
    figure.suptitle("Tennessee Eastman fault monitoring and first-alarm contributions", fontsize=16)
    onset_sample = cfg.ONSET + 1
    variables = []
    legend = {}
    for row, fault in enumerate(cfg.FAULTS):
        # Use the same statistic scale for both traces of a given fault.
        axes[row, 2].sharey(axes[row, 0])
        for model_index, (lag, name) in enumerate(((0, "Static PCA"), (cfg.DYNAMIC_LAG, "DPCA"))):
            trace, bars = axes[row, 2 * model_index:2 * model_index + 2]
            ratios, delay, contributions = panels[fault, lag]
            samples = np.arange(cfg.DYNAMIC_LAG + 1, cfg.DYNAMIC_LAG + 1 + len(ratios))
            trace.set(title=f"IDV({fault})  |  {name}", yscale="log", ylabel="Statistic / limit",
                      xlim=(samples[0], samples[-1]))
            trace.yaxis.set_minor_formatter(NullFormatter())
            trace.plot(samples, ratios[:, 0], color="#166789", lw=0.8, label="T² / limit")
            trace.plot(samples, ratios[:, 1], color="#bc602e", lw=0.8, label="Q / limit")
            trace.axhline(1, color="#222222", ls="--", lw=0.8, label="Alarm limit")
            trace.axvspan(onset_sample, samples[-1], color="#e2c878", alpha=0.2, label="Known fault interval")
            if delay is not None:
                trace.scatter(onset_sample + delay, ratios[prefix + delay].max(), s=32,
                              marker="D", color="#813460", zorder=4, label="First affected alarm")
            handles, labels = trace.get_legend_handles_labels()
            legend.update(zip(labels, handles))

            total_q = 0 if contributions is None else contributions.sum()
            if total_q > 0:
                # Use total Q across all channels as the denominator for each top-three bar.
                channels = np.argsort(-contributions)[:3]
                shares = contributions[channels] / total_q
                labels = [NAMES[channel] for channel in channels]
                positions = np.arange(len(channels))
                bars.set(title=f"Q shares · sample {onset_sample + delay}", yticks=positions, yticklabels=labels)
                rectangles = bars.barh(positions, shares, color="#166789", height=0.62)
                bars.bar_label(rectangles, labels=[f"{share:.1%}" for share in shares], padding=4, fontsize=8)
                bars.invert_yaxis()
                variables.extend(dict(fault=fault, lag=lag, channel=label, share=share)
                                 for label, share in zip(labels, shares))
            else:
                message = "No affected alarm" if delay is None else "Q is zero at first alarm"
                bars.set(yticks=[])
                bars.text(0.5, 0.5, message, transform=bars.transAxes, ha="center", va="center", fontsize=9)

            bars.tick_params(labelsize=8)
            bars.xaxis.set_major_locator(MaxNLocator(nbins=4))
            bars.xaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
            if row == len(cfg.FAULTS) - 1:
                trace.set_xlabel("Original sample")
                bars.set_xlabel("Share of total Q")

    largest_share = max((record["share"] for record in variables), default=1)
    # Keep a common horizontal scale and leave room for percentage labels.
    for bars in axes[:, 1::2].flat:
        bars.set_xlim(0, largest_share * 1.34)
    figure.legend(legend.values(), legend.keys(), loc="outside lower center", ncols=len(legend), frameon=False)
    figure.savefig(out / "figure3_first_alarm_contributions.png", dpi=210)
    plt.close(figure)
    write_rows(out / "first_alarm_contributions.csv", variables, fieldnames=("fault", "lag", "channel", "share"))


def save_table(path, rows):
    """Write a report table with a UTF-8 BOM for spreadsheet import."""
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        csv.writer(handle).writerows(rows)


def timing_rows(times):
    """Format the median timings and compute differences before rounding."""
    rows = []
    for index, (name, digits) in enumerate((("Fit (ms)", 3), ("Score (µs)", 2))):
        a, b = [times[str(k)][index][1] for k in (0, cfg.DYNAMIC_LAG)]
        rows.append([name, f"{a:.{digits}f}", f"{b:.{digits}f}", f"{b-a:+.{digits}f}"])
    return rows


def make_tables(out, metrics, times):
    """Recompute all detection cells. Keep archived and fresh machine timings distinct."""
    accuracy = [["IDV", "FAR", "FDR", "BA"]]
    delays = [["IDV", "Static", "Dynamic", "Δ"]]
    for fault in cfg.FAULTS:
        a, b = [r for r in metrics if r["fault"] == fault]
        accuracy.append([fault] + [f"{100*a[k]:.2f} / {100*b[k]:.2f}" for k in ("FAR", "FDR", "BA")])
        def show(row):
            return "Undetected" if row["delay"] is None else f"{row['delay']} / {row['minutes']}"
        diff = "N/A" if None in (a["delay"], b["delay"]) else f"{b['delay']-a['delay']} / {b['minutes']-a['minutes']}"
        delays.append([fault, show(a), show(b), diff])
    save_table(out / "table1.csv", accuracy)
    save_table(out / "table2_local.csv", delays + timing_rows(times))

    # The historical CPU measurements apply only to the original published protocol.
    published = json.loads(Path(__file__).with_name("reported_timing.json").read_text())
    current = {key: getattr(cfg, key) for key in published["protocol"]}
    if current == published["protocol"]:
        save_table(out / "table2.csv", delays + timing_rows(published["times"]))
        print("table2.csv uses archived CPU measurements. table2_local.csv uses this run.")
    else:
        save_table(out / "table2.csv", delays + timing_rows(times))
        print("Modified protocol: both Table II files use this run's CPU measurements.")

