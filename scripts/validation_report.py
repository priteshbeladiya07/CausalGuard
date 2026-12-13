"""Turn the saved validation results into figures and the tables of RESULTS.md.

Run through ``python scripts/run_validation.py figures``. Nothing is computed here that
could change a reported number: this file only reads results/*.json and formats them.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

# Colours: one validated categorical palette, assigned to estimators in a fixed order (the same
# order the site uses), so a colour always means the same estimator. Text is never coloured.
SURFACE, INK, INK_2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"]
ESTIMATORS = ["naive", "dm", "ipw", "snipw", "dr", "dros"]
COLOR = dict(zip(ESTIMATORS, SERIES))
NAME = {"naive": "Naive before/after", "dm": "Direct method", "ipw": "IPW", "snipw": "SNIPW",
        "dr": "Doubly robust", "dros": "DR with shrinkage"}
SCHEME = {"rows": "Rows, all rounds pooled\n(standard bootstrap)", "within_blocks": "Rows inside each\nrefit round (block)",
          "whole_blocks": "Whole refit rounds\n(cluster)", "two_stage": "Rounds, then rows\n(two-stage)"}


def _points(value, digits=1) -> str:
    """A share in percentage points, halves rounded up (86.5 reads 87, as the site's own pages show it)."""
    scale = 10 ** digits
    return f"{np.floor(100 * value * scale + 0.5 + 1e-9) / scale:.{digits}f}"


def pct(value, digits=1) -> str:
    """A share as a percentage. Every percentage in RESULTS.md is rounded here, the same way."""
    return "n/a" if value is None else f"{_points(value, digits)}%"


def pct_of(k: int, n: int, digits=0) -> str:
    """A share with its counts, and never "100%" or "0%" for a share that is not quite: 99.6% (498 of 500)."""
    if not n:
        return "n/a (0 of 0)"
    share = k / n
    shown = pct(share, digits)
    if (k not in (0, n)) and shown in (pct(0.0, digits), pct(1.0, digits)):
        shown = pct(share, digits + 1)
    return f"{shown} ({k:,} of {n:,})"


def ci(r: dict, digits=1) -> str:
    """A rate with its exact interval: 94.8% (93.2 to 96.1)."""
    if r is None or r.get("rate") is None:
        return "n/a"
    return f"{pct(r['rate'], digits)} ({_points(r['low'], digits)} to {_points(r['high'], digits)})"


def val(v: dict, digits=4, scale=1.0, suffix="") -> str:
    """A seed-bootstrapped value with its interval: 0.0155 (0.0146 to 0.0165)."""
    return f"{scale * v['value']:.{digits}f}{suffix} ({scale * v['low']:.{digits}f} to {scale * v['high']:.{digits}f})"


# ------------------------------------------------------------------------------ figure plumbing
def new_axes(width=7.2, height=4.0, ncols=1):
    fig, axes = plt.subplots(1, ncols, figsize=(width, height), dpi=160)
    fig.patch.set_facecolor(SURFACE)
    for ax in np.atleast_1d(axes):
        ax.set_facecolor(SURFACE)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(AXIS)
            ax.spines[side].set_linewidth(0.8)
        ax.tick_params(colors=MUTED, labelsize=8.5, length=0)
        ax.grid(axis="y", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
    return fig, axes


def titles(ax, title: str, subtitle: str = ""):
    ax.set_title(title, loc="left", fontsize=10.5, color=INK, fontweight="bold", pad=22 if subtitle else 8)
    if subtitle:
        ax.text(0.0, 1.035, subtitle, transform=ax.transAxes, fontsize=8.5, color=INK_2, va="bottom")


def labels(ax, x: str = "", y: str = ""):
    ax.set_xlabel(x, fontsize=9, color=INK_2)
    ax.set_ylabel(y, fontsize=9, color=INK_2)


def legend(ax, **kwargs):
    box = ax.legend(frameon=False, fontsize=8.5, labelcolor=INK_2, handlelength=1.6, **kwargs)
    return box


def save(fig, path: Path):
    fig.tight_layout()
    fig.savefig(path, facecolor=SURFACE)
    plt.close(fig)


# ------------------------------------------------------------------------------ figures
def figure_coverage(loop: dict, out: Path):
    """DR interval coverage by refit round, before and after, with exact intervals."""
    fig, ax = new_axes()
    series = (("old", "Cap at 20, 300 resamples (before)", SERIES[1], -0.07),
              ("new", "Cap at √n, 1,000 resamples (after)", SERIES[0], 0.07))
    for key, label, color, dodge in series:
        rows = loop[key]["estimators"]["dr"]["by_round"]
        x = np.array([r["round"] for r in rows]) + dodge
        rate = np.array([r["coverage"]["rate"] for r in rows])
        low = np.array([r["coverage"]["low"] for r in rows])
        high = np.array([r["coverage"]["high"] for r in rows])
        ax.vlines(x, low, high, color=color, linewidth=2, alpha=0.9)
        ax.plot(x, rate, color=color, linewidth=2, marker="o", markersize=7, markeredgecolor=SURFACE,
                markeredgewidth=2, label=label, solid_capstyle="round")
        ax.annotate(pct(rate[-1], 0), (x[-1], rate[-1]), xytext=(9, 0), textcoords="offset points", va="center",
                    fontsize=8.5, color=INK_2)
    ax.axhline(0.95, color=MUTED, linewidth=1)
    ax.annotate("nominal 95%", (1.5, 0.95), xytext=(0, 4), textcoords="offset points", ha="center", fontsize=8.5,
                color=MUTED)
    ax.set_xlim(0.7, 5.55)
    ax.set_ylim(0.80, 1.0)
    ax.set_xticks([1, 2, 3, 4, 5])
    ax.set_yticks([0.80, 0.85, 0.90, 0.95, 1.00])
    ax.set_yticklabels(["80%", "85%", "90%", "95%", "100%"])
    labels(ax, "Refit round (each refit leaves less overlap)", "Share of intervals containing the truth")
    titles(ax, "Doubly robust interval coverage by refit round",
           "200 reporting seeds per point. Bars are exact 95% intervals on the coverage itself.")
    legend(ax, loc="lower left")
    save(fig, out)


def figure_schemes(loop: dict, out: Path):
    """What each resampling scheme does to the pooled estimate's interval: coverage and width."""
    fig, (a, b) = new_axes(width=7.6, height=3.5, ncols=2)
    pooled = loop["pooled_over_rounds"]
    keys = list(SCHEME)
    y = np.arange(len(keys))[::-1]
    cover = [pooled[k]["dr"]["coverage"] for k in keys]
    # Coverage is read against 95%, not against zero, so it is drawn as a point with its interval.
    a.hlines(y, [c["low"] for c in cover], [c["high"] for c in cover], color=SERIES[0], linewidth=2)
    a.plot([c["rate"] for c in cover], y, marker="o", markersize=8, color=SERIES[0], markeredgecolor=SURFACE,
           markeredgewidth=2, linestyle="none")
    a.axvline(0.95, color=MUTED, linewidth=1)
    a.annotate("nominal 95%", (0.95, y[0] + 0.5), xytext=(-4, 0), textcoords="offset points", ha="right", va="center",
               fontsize=8, color=MUTED)
    for yi, c in zip(y, cover):
        a.annotate(pct(c["rate"], 1), (1.0, yi), xytext=(8, 0), textcoords="offset points", va="center",
                   fontsize=8.5, color=INK_2, annotation_clip=False)
    a.set_xlim(0.88, 1.0)
    a.set_ylim(-0.6, len(keys) - 0.3)
    a.set_xticks([0.90, 0.95, 1.00])
    a.set_xticklabels(["90%", "95%", "100%"])
    a.set_yticks(y)
    a.set_yticklabels([SCHEME[k] for k in keys], fontsize=8.5, color=INK_2)
    a.grid(axis="y", visible=False)
    a.grid(axis="x", color=GRID, linewidth=0.8)
    titles(a, "Coverage of the 95% interval", "200 seeds; line = exact 95% interval")
    width = [pooled[k]["dr"]["mean_width"] for k in keys]
    b.barh(y, width, height=0.34, color=SERIES[0])
    for yi, w in zip(y, width):
        b.annotate(f"{w:.3f}", (w, yi), xytext=(5, 0), textcoords="offset points", va="center", fontsize=8.5, color=INK_2)
    b.set_xlim(0, max(width) * 1.22)
    b.set_ylim(-0.6, len(keys) - 0.3)
    b.set_yticks(y)
    b.set_yticklabels([])
    b.grid(axis="y", visible=False)
    b.grid(axis="x", color=GRID, linewidth=0.8)
    titles(b, "Mean interval width", "narrower is better, if coverage holds")
    fig.suptitle("One doubly robust estimate pooled over five refit rounds: four ways to resample",
                 x=0.012, y=0.985, ha="left", fontsize=10.5, color=INK, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(out, facecolor=SURFACE)
    plt.close(fig)


def figure_growth(loop: dict, out: Path):
    """RMSE by refit round for every estimator."""
    fig, ax = new_axes(width=7.4, height=4.2)
    ends = []
    for key in ESTIMATORS:
        rows = loop["new"]["estimators"][key]["by_round"]
        x = [r["round"] for r in rows]
        y = [r["rmse"]["value"] for r in rows]
        ax.plot(x, y, color=COLOR[key], linewidth=2, marker="o", markersize=6, markeredgecolor=SURFACE,
                markeredgewidth=1.6, label=NAME[key], solid_capstyle="round")
        ends.append((y[-1], key))
    # Direct labels only where the lines have separated; the legend carries the rest.
    for y_end, key in ends:
        if key in ("ipw", "naive", "snipw"):
            ax.annotate(NAME[key], (5, y_end), xytext=(9, 0), textcoords="offset points", va="center",
                        fontsize=8.5, color=INK_2)
    ax.set_xlim(0.8, 6.15)
    ax.set_ylim(0, None)
    ax.set_xticks([1, 2, 3, 4, 5])
    labels(ax, "Refit round", "RMSE against the exact counterfactual")
    titles(ax, "Error growth across refit rounds", "200 reporting seeds per point, 5,000 logged rounds per period.")
    legend(ax, loc="upper left", ncol=2)
    save(fig, out)


def figure_pr(flag: dict, out: Path, where: str):
    """Precision against recall as the flag's threshold moves, for each ingredient."""
    fig, ax = new_axes(width=7.0, height=4.3)
    curves = flag["pr_curves"]["any"]
    for key, label, color in (("predicted_relative_se_ipw", "IPW's predicted standard error (the caution level reads this)", SERIES[0]),
                              ("predicted_relative_se", "SNIPW's and DR's predicted standard error", SERIES[3]),
                              ("ess", "Effective sample size alone", SERIES[1]),
                              ("clipped_share", "Clipped-weight share alone", SERIES[2])):
        if key not in curves:
            continue
        points = curves[key]
        ax.plot([p["recall"] for p in points], [p["precision"] for p in points], color=color, linewidth=2,
                label=label, solid_capstyle="round", drawstyle="steps-post")
    base = flag["failure_rates"]["any"]["rate"]
    ax.axhline(base, color=MUTED, linewidth=1)
    ax.annotate(f"flag everything: {pct(base, 0)} fail", (0.02, base), xytext=(0, 4), textcoords="offset points",
                fontsize=8.5, color=MUTED)
    c = flag["flagged_vs_any"]
    ax.plot([c["recall"]], [c["precision"]], marker="o", markersize=9, color=INK, markeredgecolor=SURFACE,
            markeredgewidth=2, linestyle="none", label="The flag as shipped (caution or worse)")
    ax.annotate(f"precision {pct(c['precision'], 0)}, recall {pct(c['recall'], 0)},\nraised in {pct(c['flagged_share'], 0)} of evaluations",
                (c["recall"], c["precision"]), xytext=(10, 10), textcoords="offset points", ha="left", fontsize=8.5,
                color=INK_2)
    ax.set_xlim(0, 1.02)
    ax.set_ylim(0, 1.0)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_xticklabels(["0%", "25%", "50%", "75%", "100%"])
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_yticklabels(["0%", "25%", "50%", "75%", "100%"])
    labels(ax, "Recall: share of failures that were flagged", "Precision: share of flagged evaluations that failed")
    titles(ax, "Does the flag predict a miss of more than 5%?", f"Failure = IPW, SNIPW or DR off by more than 5%. {where}")
    legend(ax, loc="lower left")
    save(fig, out)


def figure_gamma(gamma: dict, out: Path):
    """Where the bound triggers, against how strong the planted confounder really is."""
    fig, ax = new_axes(width=7.4, height=3.7)
    names = ["none", "weak", "moderate", "strong"]
    y = np.arange(len(names))[::-1]
    for yi, name in zip(y, names):
        level = gamma["levels"][name]
        q = level["critical_gamma"]
        ax.hlines(yi, q["p05"], q["p95"], color=SERIES[0], linewidth=2)
        ax.hlines(yi, q["p25"], q["p75"], color=SERIES[0], linewidth=7, alpha=0.35)
        ax.plot([q["median"]], [yi], marker="o", markersize=8, color=SERIES[0], markeredgecolor=SURFACE,
                markeredgewidth=2, linestyle="none", label="Γ where the bound triggers (median, middle half, 5 to 95%)" if name == "none" else None)
        planted = level["planted_gamma_max_median"]
        ax.plot([planted], [yi], marker="D", markersize=7.5, color=SERIES[1], markeredgecolor=SURFACE,
                markeredgewidth=2, linestyle="none", label="Γ actually planted (largest in the log, median over datasets)" if name == "none" else None)
        ax.annotate(f"{q['median']:.2f}", (q["median"], yi), xytext=(0, 9), textcoords="offset points", ha="center",
                    fontsize=8.5, color=INK_2)
        ax.annotate(f"{planted:.2f}", (planted, yi), xytext=(0, -15), textcoords="offset points", ha="center",
                    fontsize=8.5, color=INK_2)
    ax.set_yticks(y)
    ax.set_yticklabels(["No hidden confounder", "Weak", "Moderate", "Strong"], fontsize=9, color=INK_2)
    ax.set_ylim(-0.7, len(names) - 0.3)
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_xscale("log")
    ticks = [1, 1.25, 1.5, 2, 3, 4, 6, 8, 12, 16]
    ax.set_xlim(0.93, 19)
    ax.set_xticks(ticks)
    ax.set_xticklabels([f"{t:g}" for t in ticks])
    ax.minorticks_off()
    labels(ax, "Γ: factor by which propensity odds may be off (log scale)")
    titles(ax, "The Γ bound triggers at about the same place whether or not anything is hidden",
           "200 simulated datasets per row.")
    legend(ax, loc="upper right")
    save(fig, out)


# ------------------------------------------------------------------------------ tables
def estimator_table(block: dict, keys=ESTIMATORS, with_rank=True) -> str:
    head = "| Estimator | RMSE | Mean relative error | Misses by >5% | 95% interval coverage | Mean width |"
    rule = "|---|---|---|---|---|---|"
    if with_rank:
        head += " Spearman | Picks the true best policy |"
        rule += "---|---|"
    lines = [head, rule]
    for k in keys:
        e = block["estimators"][k]
        row = (f"| {NAME[k]} | {val(e['rmse'])} | {val(e['mean_relative_error'], 2, 100, '%')} | {ci(e['failure'])} | "
               f"{ci(e['coverage'])} | {e['mean_width']:.4f} |")
        if with_rank:
            row += (f" {val(e['spearman'], 4)} | {ci(e['picks_best_policy'])} |" if "spearman" in e else " n/a | n/a |")
        lines.append(row)
    return "\n".join(lines)


def growth_table(block: dict) -> str:
    rounds = [r["round"] for r in block["estimators"]["dr"]["by_round"]]
    lines = ["| Estimator | " + " | ".join(f"Round {r}" for r in rounds) + " | Round 5 ÷ round 1 | Relative error added per round |",
             "|---|" + "---|" * (len(rounds) + 2)]
    for k in ESTIMATORS:
        e = block["estimators"][k]
        lines.append(f"| {NAME[k]} | " + " | ".join(f"{r['rmse']['value']:.4f}" for r in e["by_round"]) +
                     f" | {val(e['rmse_growth_last_over_first'], 2)} | "
                     f"{val(e['relative_error_slope_per_round'], 2, 100, ' pt')} |")
    return "\n".join(lines)


def coverage_round_table(loop: dict) -> str:
    lines = ["| Refit round | Mean effective sample | Before: coverage | Before: width | After: coverage | After: width |",
             "|---|---|---|---|---|---|"]
    old, new = loop["old"]["estimators"]["dr"]["by_round"], loop["new"]["estimators"]["dr"]["by_round"]
    ess = loop["new"]["mean_ess_ratio_by_round"]
    for a, b in zip(old, new):
        lines.append(f"| {a['round']} | {pct(ess[str(a['round'])])} | {ci(a['coverage'])} | {a['mean_width']:.4f} | "
                     f"{ci(b['coverage'])} | {b['mean_width']:.4f} |")
    a, b = loop["old"]["estimators"]["dr"], loop["new"]["estimators"]["dr"]
    lines.append(f"| **All** | | **{ci(a['coverage'])}** | **{a['mean_width']:.4f}** | **{ci(b['coverage'])}** | "
                 f"**{b['mean_width']:.4f}** |")
    return "\n".join(lines)


def scheme_table(loop: dict) -> str:
    """DR pooled over a seed's refit rounds under each resampling scheme, before (cap 20) and after (cap √n)."""
    after, before = loop["pooled_over_rounds"], loop["pooled_over_rounds_old_settings"]
    lines = ["| Resampling unit | Before (cap 20): DR coverage | Before: width | After (cap √n): DR coverage | After: width | "
             "SNIPW (never capped): coverage | SNIPW: width |", "|---|---|---|---|---|---|---|"]
    for k, label in SCHEME.items():
        lines.append(f"| {label.replace(chr(10), ' ')} | {ci(before[k]['dr']['coverage'])} | {before[k]['dr']['mean_width']:.4f} | "
                     f"{ci(after[k]['dr']['coverage'])} | {after[k]['dr']['mean_width']:.4f} | "
                     f"{ci(after[k]['snipw']['coverage'])} | {after[k]['snipw']['mean_width']:.4f} |")
    return "\n".join(lines)


def confusion_table(c: dict, flag_label: str, fail_label: str) -> str:
    return "\n".join([
        f"| | {fail_label} | Did not | Total |", "|---|---|---|---|",
        f"| **{flag_label}** | {c['tp']} | {c['fp']} | {c['tp'] + c['fp']} |",
        f"| **Not raised** | {c['fn']} | {c['tn']} | {c['fn'] + c['tn']} |",
        f"| **Total** | {c['tp'] + c['fn']} | {c['fp'] + c['tn']} | {c['n']} |",
    ])


def flag_condition_table(transfer: dict) -> str:
    """The shipped flag in every condition, on seeds nothing was chosen on."""
    each = next(iter(transfer["conditions"].values()))["n"]
    lines = [f"| Condition ({transfer['seeds']['count']} seeds, {each:,} evaluations each) | Reward rate | Median effective rounds | Any of IPW, SNIPW, DR fails | "
             "Flag raised | Precision | Precision over the failure rate | Recall | Fails when not flagged | "
             "Rank of failures by IPW's score (AUC) |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for name, b in transfer["conditions"].items():
        c = b["flagged_vs_any"]
        label = name if b["calibrated_on"] else f"{name} (never calibrated on)"
        gain = "n/a" if c["precision"] is None else f"{100 * (c['precision'] - c['failure_rate']):+.0f} pt"
        area = b["scores"]["any"]["predicted_relative_se_ipw"]["auc"]
        lines.append(f"| {label} | {b['mean_reward_rate']:.2f} | {b['median_ess']:,.0f} | {pct(c['failure_rate'], 0)} | "
                     f"{pct_of(c['tp'] + c['fp'], c['n'])} | {pct(c['precision'], 0)} | {gain} | "
                     f"{pct_of(c['tp'], c['tp'] + c['fn'])} | {pct_of(c['fn'], c['fn'] + c['tn'])} | "
                     f"{'n/a' if area is None else f'{area:.2f}'} |")
    c = transfer["all_conditions"]["flagged_vs_any"]
    area = transfer["all_conditions"]["scores"]["any"]["predicted_relative_se_ipw"]["auc"]
    lines.append(f"| **All ten together** | | | **{pct(c['failure_rate'], 0)}** | **{pct_of(c['tp'] + c['fp'], c['n'])}** | "
                 f"**{pct(c['precision'], 0)}** | **{100 * (c['precision'] - c['failure_rate']):+.0f} pt** | "
                 f"**{pct_of(c['tp'], c['tp'] + c['fn'])}** | **{pct_of(c['fn'], c['fn'] + c['tn'])}** | **{area:.2f}** |")
    return "\n".join(lines)


def flag_versions_table(block: dict) -> str:
    """Every version of the flag on the same evaluations."""
    names = (("uploaded", "As uploaded (share of the log, thresholds by eye)"),
             ("first", "First calibrated (share of the log, chosen at 5,000 rounds)"),
             ("previous", "Previous (SNIPW's and DR's predicted error for both levels)"))
    lines = ["| Version of the flag | Raised | Precision | Recall | F1 | Fails when not flagged | "
             "SNIPW or DR fails at reliable / caution / unreliable |", "|---|---|---|---|---|---|---|"]

    def row(label, c, by_level):
        levels = " / ".join(pct(by_level[lv]["rate"], 0) if by_level[lv]["n"] else "n/a" for lv in ("reliable", "caution", "unreliable"))
        return (f"| {label} | {pct(c['flagged_share'], 0)} | {pct(c['precision'], 0)} | {pct(c['recall'], 0)} | {c['f1']:.3f} | "
                f"{pct(c['failure_rate_unflagged'], 0)} | {levels} |")
    for key, label in names:
        v = block["versions"][key]
        lines.append(row(label, v["flagged_vs_any"], v["robust_by_level"]))
    lines.append(row("**As shipped** (IPW's predicted error for caution, SNIPW's and DR's for unreliable)",
                     block["flagged_vs_any"], {lv: block["by_level"][lv]["robust"] for lv in ("reliable", "caution", "unreliable")}))
    return "\n".join(lines)


def calibrated_rules_table(cal: dict, pooled: dict, benchmark: dict) -> str:
    """Each ingredient alone and combined: its best threshold on the calibration seeds, then that same
    rule scored on seeds it was not chosen on."""
    lines = ["| Rule | Threshold(s) from calibration | Calibration seeds: F1 at that threshold (in-sample) | "
             "Untouched seeds, ten conditions: flagged / precision / recall | F1 | Untouched seeds, 5,000 rounds only: F1 |",
             "|---|---|---|---|---|---|"]
    for level, title in (("caution", "IPW, SNIPW or DR fails"), ("unreliable", "SNIPW or DR fails")):
        v = cal["flag"]["levels"][level]
        out, bench = pooled["calibrated_rules"][level]["rules"], benchmark["calibrated_rules"][level]["rules"]
        lines.append(f"| **Target: {title}** ({pct(v['failure_rate'], 0)} of calibration evaluations, "
                     f"{pct(next(iter(out.values()))['failure_rate'], 0)} of the untouched ones) | | | | | |")
        for name, fam in sorted(v["families"].items(), key=lambda kv: (kv[1]["thresholds"], -kv[1]["f1"])):
            r, o, b = fam["rule"], out[name], bench[name]
            parts = [f"{r[k]['name']} {'<' if r[k]['side'] == 'below' else '>'} {r[k]['threshold']:g}" for k in ("primary", "secondary") if r[k]]
            mark = " **(chosen)**" if name == v["chosen"] else ""
            lines.append(f"| {name}{mark} | {'; '.join(parts)} | {fam['f1']:.3f} | {pct(o['flagged_share'], 0)} / "
                         f"{pct(o['precision'], 0)} / {pct(o['recall'], 0)} | {o['f1']:.3f} | {b['f1']:.3f} |")
    return "\n".join(lines)


def flag_level_table(flag: dict) -> str:
    lines = ["| Flag | Evaluations | IPW fails | SNIPW fails | DR fails | SNIPW or DR fails | Any of the three fails |",
             "|---|---|---|---|---|---|---|"]
    for level, label in (("reliable", "Reliable"), ("caution", "Caution"), ("unreliable", "Unreliable")):
        d = flag["by_level"][level]
        lines.append(f"| {label} | {flag['levels'][level]:,} | " + " | ".join(ci(d[k], 0) for k in ("ipw", "snipw", "dr", "robust", "any")) + " |")
    return "\n".join(lines)


def stress_table(stress: dict) -> str:
    keys = ["dm", "ipw", "snipw", "dr", "dros"]
    lines = ["| Scenario | True lift | " + " | ".join(NAME[k] for k in keys) + " | Flag raised | Flag at unreliable |",
             "|---|" + "---|" * (len(keys) + 3)]
    shown = {"wrong reward model": "wrong reward model, shape only (a constant at the logged average)",
             "both wrong: noise 10%": "both wrong, shape only: noise 10%", "both wrong: noise 25%": "both wrong, shape only: noise 25%",
             "both wrong: noise 50%": "both wrong, shape only: noise 50%", "both wrong: systematic": "both wrong, shape only: systematic",
             "wrong reward model, level too": "wrong reward model, level too (a constant at 0.5)",
             "wrong reward model, actions mixed up": "wrong reward model, actions mixed up (fitted, columns moved by one)"}
    for name, s in stress["scenarios"].items():
        cells = []
        for k in keys:
            e = s["estimators"][k]
            cells.append(f"{100 * e['mean_relative_error']['value']:.1f}% / {pct(e['coverage']['rate'], 0)}")
        flagged, red = s["flag"]["flagged"], s["flag"]["unreliable"]
        lines.append(f"| {shown.get(name, name)} | {s['mean_true_lift']:+.3f} | " + " | ".join(cells) +
                     f" | {pct_of(flagged['k'], flagged['n'])} | {pct_of(red['k'], red['n'])} |")
    return "\n".join(lines)


def gamma_table(gamma: dict) -> str:
    thresholds = [str(t) for t in gamma["thresholds"]]
    lines = ["| Planted confounder | Γ planted (largest, median) | Γ where the bound triggers: median (5% to 95%) | "
             "Γ the estimate actually needed | " + " | ".join(f"Triggers at Γ ≤ {t}" for t in thresholds) +
             " | Apparent lift is real |", "|---|---|---|---|" + "---|" * (len(thresholds) + 1)]
    for name in ("none", "weak", "moderate", "strong"):
        g = gamma["levels"][name]
        q = g["critical_gamma"]
        needed = "n/a" if g["needed_gamma_median"] is None else f"{g['needed_gamma_median']:.2f}"
        lines.append(f"| {name.capitalize()} | {g['planted_gamma_max_median']:.2f} | {q['median']:.2f} ({q['p05']:.2f} to {q['p95']:.2f}) | "
                     f"{needed} | " + " | ".join(pct(g["warns_at_or_below"][t]["rate"], 0) for t in thresholds) +
                     f" | {pct(g['apparent_lift_is_real']['rate'], 0)} |")
    return "\n".join(lines)


def write_report(results_dir: Path) -> None:
    """Draw every figure and assemble RESULTS.md from the saved results."""
    results = json.loads((results_dir / "validation.json").read_text())
    figures = results_dir / "figures"
    figures.mkdir(exist_ok=True)
    loop = results["feedback_loop"]["reporting"]
    figure_coverage(loop, figures / "dr_coverage_by_round.png")
    figure_schemes(loop, figures / "bootstrap_schemes.png")
    figure_growth(loop, figures / "error_growth.png")
    transfer = results["flag_transfer"]
    n_fresh = transfer["all_conditions"]["n"]
    first_seed = transfer["seeds"]["first"]
    figure_pr(transfer["all_conditions"], figures / "flag_precision_recall.png",
              f"{n_fresh:,} evaluations on seeds {first_seed} to {first_seed + transfer['seeds']['count'] - 1}, ten conditions.")
    figure_gamma(results["gamma"], figures / "gamma_triggered_vs_planted.png")
    print(f"wrote 5 figures to {figures}")
    from results_markdown import build                     # the text of RESULTS.md
    target = results_dir.parent / "RESULTS.md"
    target.write_text(build(results_dir), encoding="utf-8")
    print(f"wrote {target}")
