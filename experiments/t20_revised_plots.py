"""Publication figures for the revised, single-seed competition study."""

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from matplotlib.patches import Patch, Polygon
from matplotlib.ticker import MaxNLocator, PercentFormatter

from .t20_config import MODEL_LABELS, PHASE_SEED, POSITION, WIDTH, WINDOW
from .t20_revised_metrics import LABELS, SCENARIOS, GAPS, STRENGTHS, Cutoffs
from .t20_scenarios import MIN_GROUP

COLORS = dict(zip(SCENARIOS, ("#216681", "#bb502e", "#6a5692", "#ac3272", "#34856a", "#a27932")))
AGREE = {"agree": "#216681", "disagree": "#bb502e"}


def export(fig, directory: Path, name: str):
    directory.mkdir(parents=True, exist_ok=True)
    for extension in ("png", "pdf"):
        fig.savefig(directory / f"{name}.{extension}", dpi=190)
    plt.close(fig)


def title(identity):
    return f"{identity['dataset']} · {MODEL_LABELS[identity['model']]} · seed {identity['seed']}"


def gap_heatmap(directory, cells, identity):
    fig, axes = plt.subplots(1, 2, figsize=(9.1, 4.3), sharex=True, sharey=True, layout="constrained")
    cmap = plt.get_cmap("viridis").with_extremes(bad="#edf0f2")
    for axis, agreement, heading in zip(axes, ("agree", "disagree"), ("Same-class rules", "Different-class rules")):
        group = cells[cells.agreement == agreement]
        grid = group.pivot(index="activation_bin", columns="gap_bin", values="error_rate")
        counts = group.pivot(index="activation_bin", columns="gap_bin", values="n")
        rates = grid.to_numpy()
        n = counts.to_numpy()
        heat = axis.imshow(np.ma.masked_where(n < MIN_GROUP, rates), cmap=cmap, vmin=0, vmax=1,
                           origin="lower", aspect="auto")
        for (i, j), size in np.ndenumerate(n):
            shade = "white" if size >= MIN_GROUP and rates[i, j] < .52 else "#18252d"
            axis.text(j, i, f"{size:,}" if size else "·", ha="center", va="center", color=shade, fontsize=7)
        axis.set(title=heading, xlabel="Raw gap bin (calibration)",
                 xticks=range(len(grid.columns)), xticklabels=grid.columns,
                 yticks=range(len(grid.index)), yticklabels=grid.index)
    axes[0].set_ylabel("Top-1 absolute activation bin")
    bar = fig.colorbar(heat, ax=axes, fraction=.035, pad=.025, format=PercentFormatter(1))
    bar.set_label("Prediction error rate")
    fig.suptitle(f"Gap × Activation Strength\n{title(identity)}\nCounts shown · pale cells have n < {MIN_GROUP}")
    export(fig, directory, "04_gap_activation_heatmap")


def mark_drift(ax, dataset, last_step):
    if dataset == "ConceptDrift_Agrawal" and last_step >= POSITION-WIDTH//2:
        ax.axvspan(POSITION-WIDTH/2, min(last_step, POSITION+WIDTH/2), color="#707889", alpha=.13, zorder=0)
        if last_step >= POSITION:
            ax.axvline(POSITION, color="#707889", ls="--", lw=.9, zorder=1)


def axes_grid(rows, cols, size, title, **kwargs):
    fig, axes = plt.subplots(rows, cols, figsize=size, layout="constrained", **kwargs)
    fig.suptitle(title, fontweight="bold")
    return fig, axes


def format_rate(ax, label):
    ax.set_ylim(0, 1.09)
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.set_ylabel(label)
    ax.grid(axis="y", alpha=.2)
    ax.set_axisbelow(True)


def distributions(path, calibration, assessment, cut, subtitle):
    fig, axes = axes_grid(1, 3, (11, 3.8), f"Activation Strength and Gap Distributions\n{subtitle}", sharey=True)
    for ax, col, label in zip(axes, ("top1_activation", "top2_activation", "raw_gap"),
                               ("Top-1 activation", "Top-2 activation", "Raw activation gap")):
        for rows, name, color in ((calibration,"Calibration","#555c63"),(assessment,"Assessment","#216681")):
            x, count = np.unique(rows.loc[rows.valid_pair, col].dropna(), return_counts=True)
            if len(x):
                ax.step(x, count.cumsum()/count.sum(), where="post", label=name, color=color)
        if col == "raw_gap":
            bounds = ((cut.gap_low, "Small cutoff"), (cut.gap_high, "Large cutoff"))
        else:
            bounds = ((cut.activation_low, "Weak cutoff"), (cut.activation_high, "Strong cutoff"))
        for (value, name), color in zip(bounds, ("#6a5692", "#bb502e")):
            if np.isfinite(value):
                ax.axvline(value, label=name, color=color, ls="--", lw=1.2)
        ax.set(xlabel=label, ylim=(0, 1.04))
        ax.xaxis.set_major_locator(MaxNLocator(5))
        ax.ticklabel_format(axis="x", style="sci", scilimits=(-2, 2))
        ax.grid(axis="y", alpha=.2)
    axes[0].yaxis.set_major_formatter(PercentFormatter(1))
    axes[0].set_ylabel("Cumulative share of valid pairs")
    axes[1].legend(frameon=False, loc="best", fontsize=8)
    axes[2].legend(frameon=False, loc="best", fontsize=8)
    export(fig, path, "01_activation_strength_and_gap_distributions")


def all_scenarios(path, stats):
    fig, ax = axes_grid(1, 1, (11, 6), "Distribution of Competition Scenarios Across Datasets")
    shares = stats.pivot(index=["dataset","model"], columns="scenario", values="share_eligible").fillna(0)
    counts = stats.groupby(["dataset","model"]).n.sum().reindex(shares.index)
    position = np.arange(len(shares))
    start = np.zeros(len(shares))
    for code in SCENARIOS:
        width = shares[code].to_numpy()
        ax.barh(position, width, left=start, color=COLORS[code], height=.66, label=f"{code} — {LABELS[code]}")
        for i, size in enumerate(width):
            if size > .075:
                ax.text(start[i]+size/2, i, f"{size:.0%}", ha="center", va="center", color="white", fontsize=8)
        start += width
    ax.set(yticks=position, yticklabels=[f"{d} · {MODEL_LABELS[m]}   (n={n:,})"
                                        for (d,m), n in counts.items()],
           xlim=(0,1), xlabel="Share of eligible assessment observations")
    ax.invert_yaxis()
    ax.xaxis.set_major_formatter(PercentFormatter(1))
    ax.legend(loc="upper center", bbox_to_anchor=(.5,-.13), ncol=3, frameon=False, fontsize=9)
    export(fig, path, "02_scenario_distribution")


def scenario_error(path, stats, global_rates, dataset):
    fig, axes = axes_grid(1, 2, (11, 4), f"Prediction Error Rate by Competition Scenario\n{dataset}", sharey=True)
    for ax, (model, rows) in zip(axes, stats.groupby("model", sort=False)):
        rows = rows.set_index("scenario").reindex(SCENARIOS)
        x = np.arange(len(rows))
        ax.bar(x, rows.error_rate, color=[COLORS[c] for c in rows.index], width=.68)
        global_rate = global_rates.loc[model]
        ax.axhline(global_rate, color="#30373d", lw=1, ls="--", label=f"Global {global_rate:.1%}")
        for i, n, rate in zip(x, rows.n, rows.error_rate):
            ax.text(i, rate+.025 if n else .025, f"n={n:,}" if n else "N/A", ha="center", fontsize=8)
        for pos in (1.5, 3.5):
            ax.axvline(pos, color="#d1d6dc", lw=.8)
        ax.set(title=MODEL_LABELS[model], xticks=x, xticklabels=[f"{c}\n{LABELS[c].replace(' / ', chr(10))}" for c in rows.index])
        format_rate(ax, "Prediction error rate")
        ax.legend(loc="upper right", fontsize=8, frameon=False)
    export(fig, path, "03_prediction_error_by_scenario")


def categorical_heatmaps(path, table, dataset):
    views = (
        ("conditional_error_rate_pct", "Conditional Prediction Error Rate", "04_scenario_gap_heatmap"),
        ("observation_distribution_pct", "Observation Distribution", "04_scenario_gap_observation_distribution"),
        ("global_error_contribution_pct", "Global Error Contribution", "04_scenario_gap_global_error_contribution"),
    )
    for metric, heading, filename in views:
        categorical_heatmap(path, table, dataset, metric, heading, filename)


def categorical_heatmap(path, table, dataset, metric, heading, filename):
    is_conditional = metric == "conditional_error_rate_pct"
    is_contribution = metric == "global_error_contribution_pct"
    upper = 100 if is_conditional else max(1, table[metric].max())
    digits = 1 if is_conditional else 2
    title = f"Competition Scenario × Activation Gap\n{heading} · {dataset}"
    fig, axes = axes_grid(1, 2, (11.4, 5.3), title, sharey=True)
    cmap = plt.get_cmap("viridis").with_extremes(bad="#edf0f2")
    for ax, (model, rows) in zip(axes, table.groupby("model", sort=False)):
        grid = rows.pivot(index="scenario", columns="gap", values=[metric, "n_observations", "n_incorrect"])
        grid = grid.reindex(index=SCENARIOS)
        values = grid[metric].reindex(columns=GAPS).to_numpy()
        counts = grid["n_observations"].reindex(columns=GAPS).to_numpy(dtype=int)
        errors = grid["n_incorrect"].reindex(columns=GAPS).to_numpy(dtype=int)
        heat = ax.imshow(np.ma.masked_where(counts == 0, values), vmin=0, vmax=upper, cmap=cmap, aspect="auto")
        for (i, j), n in np.ndenumerate(counts):
            value = values[i, j]
            rate = f"{value:.{digits}f}%" if np.isfinite(value) else "N/A"
            if not is_conditional and 0 < value < .01:
                rate = "<0.01%"
            count = f"errors={errors[i, j]:,}" if is_contribution else f"n={n:,}"
            if is_contribution and n == 0:
                count += ", n=0"
            label = f"{rate}\n({count})"
            if is_conditional and 0 < n < MIN_GROUP:
                label += " *"
            ax.text(j, i, label, ha="center", va="center", fontsize=8,
                    color="white" if n and value < .55 * upper else "#1c2832")
        subtitle = "SAFE Baseline" if model == "safe_baseline" else MODEL_LABELS[model]
        if is_contribution:
            global_rate = rows.global_error_rate_pct.iloc[0]
            global_label = f"{global_rate:.2f}%" if np.isfinite(global_rate) else "N/A"
            subtitle += f"\nEligible global error: {global_label}"
        elif not is_conditional:
            subtitle += f"\nN={rows.n_total_observations.iloc[0]:,} eligible"
        ax.set(title=subtitle, xticks=np.arange(3), xticklabels=GAPS, xlabel="Raw gap category",
               yticks=np.arange(6), yticklabels=[f"{c} — {LABELS[c]}" for c in SCENARIOS])
    fig.colorbar(heat, ax=axes, fraction=.035, pad=.025, format=PercentFormatter(100),
                 label=heading, ticks=MaxNLocator(6))
    axes[0].set_ylabel("Competition scenario" + (" · * n < 30" if is_conditional else " · Gray = no observations"))
    export(fig, path, filename)


def gap_curves(path, data, subtitle):
    fig, axes = axes_grid(1, 3, (11,4.2), f"Gap–Error Relationship by Activation Strength\n{subtitle}", sharey=True)
    bins = data[["gap_bin", "gap_upper"]].drop_duplicates().sort_values("gap_bin")
    labels = [f"{edge:.3g}" if np.isfinite(edge) else "∞" for edge in bins.gap_upper]
    for ax,strength in zip(axes,STRENGTHS):
        for agreement, part in data.loc[data.strength.eq(strength)].groupby("agreement",sort=False):
            ax.plot(part.gap_bin, part.error_rate, color=AGREE[agreement], label={"agree":"Same","disagree":"Different"}[agreement], lw=1.15)
            for (filled, mask) in ((True,part.n>=MIN_GROUP),(False,(part.n>0)&(part.n<MIN_GROUP))):
                ax.scatter(part.loc[mask,"gap_bin"],part.loc[mask,"error_rate"],s=15,
                           edgecolor=AGREE[agreement],facecolor=AGREE[agreement] if filled else "none")
        ax.set(title=strength, xlabel="Raw gap bin upper bound", xticks=bins.gap_bin, xticklabels=labels)
        ax.tick_params(axis="x", labelrotation=35, labelsize=8)
        format_rate(ax, "Prediction error rate" if ax is axes[0] else "")
    axes[-1].legend(frameon=False, title=f"Open points n<{MIN_GROUP}", fontsize=8, title_fontsize=8, loc="best")
    export(fig,path,"05_gap_error_by_scenario")


def activation_space(path, rows, cut, subtitle):
    fig,axes = axes_grid(1, 2, (9,4.2), f"Absolute Activation Space\n{subtitle}", sharex=True, sharey=True)
    known = rows.loc[rows.valid_pair]
    low = min(known.top2_activation.min(),cut.activation_low) if len(known) else 0
    high = max(known.top1_activation.max(),cut.activation_high) if len(known) else 1
    margin = max((high-low)*.03,1e-8)
    lo, hi = low-margin,high+margin
    edges = np.linspace(lo,hi,48)
    densities=[]
    for group in ("Same", "Different"):
        part=known.loc[known.rule_agreement_group.eq(group)]
        densities.append(np.histogram2d(part.top1_activation, part.top2_activation, bins=[edges, edges])[0].T)
    scale=LogNorm(vmin=1,vmax=max(2,*(x.max() for x in densities)))
    region_colors = {"Weak": "#e9e2f1", "Strong": "#f4e0d6", "Mixed": "#e6ecee"}
    for ax,group,counts in zip(axes,("Same","Different"),densities):
        ax.fill_between([lo, hi], [lo, lo], [lo, hi], color=region_colors["Mixed"])
        if np.isfinite(cut.activation_low):
            low_cut, high_cut = cut.activation_low, cut.activation_high
            ax.fill_between([lo, low_cut], [lo, lo], [lo, low_cut], color=region_colors["Weak"])
            ax.fill_between([high_cut, hi], [high_cut, high_cut], [high_cut, hi], color=region_colors["Strong"])
        im=ax.pcolormesh(edges,edges,np.ma.masked_less(counts,1),cmap="viridis",norm=scale)
        im.set_clip_path(Polygon([(lo, lo), (hi, lo), (hi, hi)], transform=ax.transData))
        ax.plot([lo,hi],[lo,hi],color="#808892",lw=1,ls=":",label="a1 = a2")
        if np.isfinite(cut.activation_low):
            ax.plot([low_cut, low_cut], [lo, low_cut], color="#6a5692", ls="--", lw=1.2, label="Low cutoff")
            ax.plot([high_cut, hi], [high_cut, high_cut], color="#ba502a", ls="--", lw=1.2, label="High cutoff")
        ax.set(title=f"{group} class · n={int(counts.sum()):,}",xlabel="Top-1 activation",
               xlim=(lo,hi),ylim=(lo,hi),aspect="equal")
        ax.xaxis.set_major_locator(MaxNLocator(4))
        ax.yaxis.set_major_locator(MaxNLocator(4))
    axes[0].set_ylabel("Top-2 activation")
    handles, labels = axes[1].get_legend_handles_labels()
    if np.isfinite(cut.activation_low):
        handles.extend(Patch(facecolor=color) for color in region_colors.values())
        labels.extend(region_colors)
    axes[1].legend(handles, labels, loc="upper left", fontsize=7, frameon=False, ncol=2)
    fig.colorbar(im,ax=axes,fraction=.04,pad=.03,label="Observations per bin")
    export(fig,path,"06_absolute_activation_space")


def auc_chart(path, data, subtitle):
    fig,ax=axes_grid(1, 1,(8.4,3.9),f"Conditional Raw Gap–Error AUC\n{subtitle}")
    subset=pd.concat([data.loc[data.scope.eq("Global")],data.loc[data.scope.eq("Scenario")]])
    for i, row in enumerate(subset.itertuples(index=False)):
        color = COLORS.get(row.group,"#383f46")
        if np.isfinite(row.auc):
            ax.scatter(i,row.auc,s=48,edgecolor=color,facecolor="none" if row.limited else color,zorder=3)
        else:
            ax.text(i,.065,"N/A",ha="center",color="#505963",fontsize=8)
    ax.axhline(.5,ls="--",lw=1,color="#454d54")
    ax.set(ylim=(0,1),xlim=(-.5,6.5),ylabel="ROC AUC · score = −raw gap",
           xticks=np.arange(len(subset)),xticklabels=[f"{g}\nn={n:,}" for g,n in zip(subset.group,subset.n)])
    ax.grid(axis="y",alpha=.2)
    ax.text(.02,.95,f"Open points n < {MIN_GROUP}",transform=ax.transAxes,va="top",fontsize=8)
    export(fig,path,"08_conditional_raw_gap_error_auc")


def creation_chart(path, scenario, strata, all_rows, subtitle):
    fig,axes=axes_grid(2,2,(9.3,6.5),f"Rule Creation by Competition Scenario\n{subtitle}",sharey=True)
    for ax, gap in zip(axes.flat, ("All",*GAPS)):
        rows=(scenario if gap=="All" else strata.loc[strata.gap.eq(gap)]).set_index("scenario").reindex(SCENARIOS)
        x=np.arange(len(rows))
        ax.bar(x-.17,rows.attempt_rate,width=.32,color="#4b7284",label="Attempt")
        ax.bar(x+.17,rows.retained_rate,width=.32,color="#b86a3c",label="Retained")
        for i,n in enumerate(rows.n):
            if not n:
                ax.text(i,.045,"N/A",ha="center",fontsize=7)
        capped=f"{all_rows.at_rule_cap.mean():.0%} at cap before update" if gap=="All" else "raw gap"
        ax.set(title=f"{gap} · {capped}",xticks=x,
               xticklabels=[f"{c}\nn={n:,}" for c,n in zip(rows.index,rows.n)])
        format_rate(ax,"Event rate")
    axes[0,0].legend(frameon=False,loc="best",fontsize=8)
    export(fig,path,"09_rule_creation_by_scenario")


def temporal(path, rows, dataset, subtitle):
    fig,axes=axes_grid(5,1,(9,9),f"Temporal Evolution of Competition Scenarios\n{subtitle}",sharex=True)
    for code in SCENARIOS:
        axes[0].plot(rows.time_step, rows.competition_scenario.eq(code).rolling(WINDOW).mean(),
                     color=COLORS[code],lw=1.05,label=code)
    axes[0].set_ylabel("Scenario frequency")
    axes[0].legend(ncol=6,loc="upper right",frameon=False)
    for ax,field,name in zip(axes[1:],("error","raw_gap","top1_activation","rule_created"),
                             ("Error rate","Mean raw gap","Mean top-1","Attempt rate")):
        ax.plot(rows.time_step,rows[field].rolling(WINDOW).mean(),color="#216681",lw=1.15)
        ax.set_ylabel(name)
    for ax in (axes[0],axes[1],axes[-1]):
        ax.yaxis.set_major_formatter(PercentFormatter(1))
    for ax in axes:
        mark_drift(ax,dataset,rows.time_step.max())
        ax.grid(axis="y",alpha=.22)
    axes[-1].set_xlabel(f"Time step · trailing {WINDOW}-observation window")
    export(fig,path,"10_temporal_competition_and_drift")


def plot_all(analysis, metrics, tables):
    root=analysis/"figures"
    def select(name,dataset,model=None):
        data=tables[name]
        data=data.loc[data.dataset.eq(dataset)]
        return data if model is None else data.loc[data.model.eq(model)]

    all_scenarios(root/"comparative",tables["scenarios"])
    for dataset,batch in metrics.groupby("dataset",sort=False):
        global_rows=select("coverage",dataset).query('group == "Global"').set_index("model")
        scenario_error(root/dataset,select("scenarios",dataset),global_rows.error_rate,dataset)
        categorical_heatmaps(root/dataset,select("scenario_gap",dataset),dataset)
        for model in batch.model:
            rows=pd.read_csv(analysis/"observation_logs"/dataset/model/"observations.csv",low_memory=False)
            cal=rows.loc[rows.phase_split.eq("calibration")]
            assessed=rows.loc[rows.phase_split.eq("assessment")]
            cut=select("thresholds",dataset,model).query('scheme == "primary"').iloc[0]
            cut=Cutoffs(cut.activation_low,cut.activation_high,cut.gap_low,cut.gap_high)
            path=root/dataset/model
            subtitle=f"{dataset} · {MODEL_LABELS[model]} · seed {PHASE_SEED}"
            distributions(path,cal,assessed,cut,subtitle)
            gap_curves(path,select("gap_bins",dataset,model),subtitle)
            activation_space(path,assessed,cut,subtitle)
            gap_heatmap(path, select("gap_activation_heatmap", dataset, model),
                        dict(dataset=dataset, model=model, seed=PHASE_SEED))
            auc_chart(path,select("conditional_auc",dataset,model),subtitle)
            creation_chart(path,select("scenarios",dataset,model),select("scenario_gap",dataset,model),assessed,subtitle)
            if dataset in ("ConceptDrift_Agrawal","RandomRBFDrift_synth"):
                temporal(path,assessed,dataset,subtitle)
