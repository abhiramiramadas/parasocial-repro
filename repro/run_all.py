"""Reproduce De Freitas et al., 'AI Companions Reduce Loneliness', and stress-test it.

Usage:  python -m repro.run_all
Writes: results/results.json, results/REPORT.md, figures/*.png
"""
from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats

from . import load

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
RES, FIG = ROOT / "results", ROOT / "figures"
RNG = np.random.default_rng(2024)

# Values printed in the 2024 working paper (arXiv 2407.19096v1), used as the target.
PAPER = {
    "study3": {"Doing nothing": (41.19, 46.10), "Human": (38.40, 31.29), "AI companion": (33.51, 26.75),
               "AI posing as human": (42.70, 32.83), "YouTube": (31.89, 28.82)},
    "study4": {"before": 36.64, "after": 30.74, "t": 20.15},
    "study5": {"AI companion": (36.26, 27.53), "AI assistant": (35.80, 33.70), "Control bot": (36.58, 37.09),
               "heard_vs_assistant": -6.08, "heard_vs_control": -7.86,
               "perf_vs_assistant": -2.70, "perf_vs_control": -1.16},
    "study6": {"AI companion": 25.62, "Control bot": 36.91},
}


def paired(pre: pd.Series, post: pd.Series) -> dict:
    t = stats.ttest_rel(pre, post)
    return {"n": int(len(pre)), "pre": round(pre.mean(), 2), "post": round(post.mean(), 2),
            "t": round(float(t.statistic), 2), "p": float(t.pvalue), "d": round(load.d_av(pre, post), 2)}


def welch(x: pd.Series, y: pd.Series) -> dict:
    t = stats.ttest_ind(x, y, equal_var=False)
    return {"mean_x": round(x.mean(), 2), "mean_y": round(y.mean(), 2), "t": round(float(t.statistic), 2),
            "p": float(t.pvalue), "n_x": int(len(x)), "n_y": int(len(y))}


# ------------------------------------------------------------------ Study 3
def study3() -> dict:
    out = {"reproduction": {}, "no_comprehension_exclusion": {}, "between_conditions": {}}
    d = load.study3()
    for c in PAPER["study3"]:
        out["reproduction"][c] = paired(*[d[d.condition == c][k] for k in ("pre", "post")])
    full = load.study3(comprehension=False)
    for c in PAPER["study3"]:
        out["no_comprehension_exclusion"][c] = paired(*[full[full.condition == c][k] for k in ("pre", "post")])

    # The paper tests each condition against itself (before vs after). It does not test
    # whether the AI companion's drop is bigger than the other conditions' drops.
    d = d.assign(fall=d.pre - d.post)
    ai = d[d.condition == "AI companion"].fall
    for c in ["Doing nothing", "YouTube", "Human"]:
        out["between_conditions"][f"AI companion vs {c}"] = welch(ai, d[d.condition == c].fall)
    m = smf.ols("post ~ pre + C(condition, Treatment('AI companion'))", data=d).fit()
    out["ancova"] = {name.split("T.")[-1].rstrip("]"): {"b": round(float(m.params[name]), 2), "p": float(m.pvalues[name])}
                     for name in m.params.index if "condition" in name}
    out["baseline_pre"] = d.groupby("condition").pre.mean().round(2).to_dict()
    return out


# ------------------------------------------------------------------ Study 4
def study4() -> dict:
    a = load.study4()
    E, Ct = a[a.group == "AI companion"], a[a.group == "Control"]
    out = {"n": {"AI companion": int(E.id.nunique()), "Control": int(Ct.id.nunique())},
           "reproduction": paired(E.before, E.after), "by_day": []}
    for k in range(1, 8):
        e, c = E[E.day == k], Ct[Ct.day == k]
        out["by_day"].append({
            "day": k, "before": round(e.before.mean(), 2), "after": round(e.after.mean(), 2),
            "control": round(c.control.mean(), 2),
            "p_before_vs_after": float(stats.ttest_rel(e.before, e.after).pvalue),
            "p_control_vs_after": float(stats.ttest_ind(c.control, e.after, equal_var=False).pvalue),
            "p_control_vs_before": float(stats.ttest_ind(c.control, e.before, equal_var=False).pvalue),
        })
    # Stress test: is anything left over by the next day? Compare the chatbot group's
    # loneliness BEFORE each session with the control group's daily rating.
    long = pd.concat([
        pd.DataFrame({"id": E.id, "day": E.day, "lon": E.before, "g": "chatbot_before"}),
        pd.DataFrame({"id": Ct.id, "day": Ct.day, "lon": Ct.control, "g": "control"}),
    ]).dropna()
    m = smf.mixedlm("lon ~ C(g, Treatment('control')) * day", long, groups=long["id"]).fit()
    key = "C(g, Treatment('control'))[T.chatbot_before]:day"
    ci = m.conf_int().loc[key]
    out["carryover_model"] = {"extra_drop_per_day": round(float(m.params[key]), 2),
                              "ci95": [round(float(ci[0]), 2), round(float(ci[1]), 2)], "p": float(m.pvalues[key])}

    def week(df: pd.DataFrame, col: str) -> pd.Series:
        w = df.pivot_table(index="id", columns="day", values=col)
        return (w[7] - w[1]).dropna()

    we, wc = week(E, "before"), week(Ct, "control")
    out["week_change"] = {"chatbot_before": round(we.mean(), 2), "control": round(wc.mean(), 2),
                          "p": float(stats.ttest_ind(we, wc, equal_var=False).pvalue)}
    return out


# ------------------------------------------------------------------ Study 5
def study5(n_boot: int = 2000) -> dict:
    d = load.study5().assign(fall=lambda x: x.pre - x.post)
    out = {"reproduction": {c: paired(d[d.condition == c].pre, d[d.condition == c].post)
                            for c in ["AI companion", "AI assistant", "Control bot"]}}
    # Parallel mediation, AI companion as reference (Hayes PROCESS model 4, multicategorical X).
    d = d.assign(x_assist=(d.condition == "AI assistant").astype(float),
                 x_control=(d.condition == "Control bot").astype(float)).reset_index(drop=True)

    def indirect(df: pd.DataFrame) -> dict:
        a_h = smf.ols("heard ~ x_assist + x_control", df).fit().params
        a_p = smf.ols("performance ~ x_assist + x_control", df).fit().params
        b = smf.ols("fall ~ x_assist + x_control + heard + performance", df).fit().params
        return {"heard_vs_assistant": a_h.x_assist * b.heard, "heard_vs_control": a_h.x_control * b.heard,
                "perf_vs_assistant": a_p.x_assist * b.performance, "perf_vs_control": a_p.x_control * b.performance}

    point = indirect(d)
    boots = pd.DataFrame([indirect(d.iloc[RNG.integers(0, len(d), len(d))]) for _ in range(n_boot)])
    out["mediation"] = {k: {"indirect": round(v, 2),
                            "ci95": [round(float(boots[k].quantile(.025)), 2), round(float(boots[k].quantile(.975)), 2)]}
                        for k, v in point.items()}
    # The R scripts compute the 'after' scale's reliability on items (1, 3, 3) instead of (1, 2, 3).
    items = d[["after_item_1", "after_item_2", "after_item_3"]]
    out["alpha_after"] = {"as_in_script_items_1_3_3": round(load.cronbach_alpha(items[["after_item_1", "after_item_3", "after_item_3"]]), 3),
                          "correct_items_1_2_3": round(load.cronbach_alpha(items), 3)}
    return out


# ------------------------------------------------------------------ Study 6
def study6() -> dict:
    d = load.study6()
    ai, ctl = d[d.condition == "AI companion"].post, d[d.condition == "Control bot"].post
    r = welch(ai, ctl)
    r["d"] = round(float((ctl.mean() - ai.mean()) / np.sqrt((ai.var() + ctl.var()) / 2)), 2)
    return {"reproduction": r}


# ------------------------------------------------------------------ figures
def figures(s3: dict, s4: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.family": "DejaVu Serif", "font.size": 11, "axes.spines.top": False,
                         "axes.spines.right": False})
    ink, accent, grey = "#1d1d1b", "#c2410c", "#9a958c"

    days = [r["day"] for r in s4["by_day"]]
    fig, ax = plt.subplots(figsize=(8, 4.6), dpi=160)
    ax.plot(days, [r["control"] for r in s4["by_day"]], color=grey, lw=2.2, marker="o", label="Control group (no chatbot)")
    ax.plot(days, [r["before"] for r in s4["by_day"]], color=ink, lw=2.2, marker="o", label="Chatbot group, before chatting")
    ax.plot(days, [r["after"] for r in s4["by_day"]], color=accent, lw=2.2, marker="o", label="Chatbot group, after 15 min")
    for r in s4["by_day"]:
        ax.annotate("", xy=(r["day"], r["after"] + .3), xytext=(r["day"], r["before"] - .3),
                    arrowprops=dict(arrowstyle="->", color=accent, alpha=.5, lw=1))
    ax.set_xticks(days)
    ax.set_xlabel("Day of the study")
    ax.set_ylabel("Loneliness (0–100)")
    ax.set_title("The relief is real, but it resets by the next day", loc="left", fontsize=13, color=ink)
    ax.legend(frameon=False, loc="upper right", fontsize=9.5)
    fig.text(0.01, 0.005, "Data: De Freitas et al., OSF hf9xe (Study 4). Reanalysis: parasocial-repro.",
             fontsize=8, color=grey)
    fig.tight_layout(rect=(0, .03, 1, 1))
    fig.savefig(FIG / "study4_relief_resets.png")
    plt.close(fig)

    order = ["Doing nothing", "YouTube", "Human", "AI posing as human", "AI companion"]
    rep = s3["reproduction"]
    fig, ax = plt.subplots(figsize=(8, 3.8), dpi=160)
    for i, c in enumerate(order):
        r = rep[c]
        col = accent if c == "AI companion" else (grey if c in ("Doing nothing", "YouTube") else ink)
        ax.plot([r["pre"], r["post"]], [i, i], color=col, lw=2.4)
        ax.scatter([r["pre"]], [i], color="white", edgecolor=col, zorder=3, s=46, lw=2)
        ax.scatter([r["post"]], [i], color=col, zorder=3, s=46)
        ax.text(max(r["pre"], r["post"]) + .8, i, f"{r['post'] - r['pre']:+.1f}  (n={r['n']})", va="center", fontsize=9.5, color=col)
    ax.set_yticks(range(len(order)), order)
    ax.set_xlabel("Loneliness (0–100): open circle = before, dot = after 15 minutes")
    ax.set_title("Study 3: change in loneliness after one 15-minute session", loc="left", fontsize=13, color=ink)
    ax.set_xlim(20, 52)
    fig.tight_layout()
    fig.savefig(FIG / "study3_change_by_condition.png")
    plt.close(fig)


def fmt_p(p: float) -> str:
    return "< .001" if p < .001 else f"{p:.3f}"


def report(r: dict) -> str:
    s3, s4, s5, s6 = r["study3"], r["study4"], r["study5"], r["study6"]
    L = ["# Results", "", "Generated by `python -m repro.run_all`. Paper values are from the 2024 working paper (arXiv 2407.19096v1).", ""]
    L += ["## Study 3: one session, five conditions", "", "| Condition | n | Before | After | Paper before / after | t | p | d |",
          "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for c, v in s3["reproduction"].items():
        pb, pa = PAPER["study3"][c]
        L.append(f"| {c} | {v['n']} | {v['pre']} | {v['post']} | {pb} / {pa} | {v['t']} | {fmt_p(v['p'])} | {v['d']} |")
    L += ["", "**Without the comprehension-check exclusion** (the paper drops 305 of 601 people):", "",
          "| Condition | n | Before | After | p |", "| --- | --- | --- | --- | --- |"]
    for c, v in s3["no_comprehension_exclusion"].items():
        L.append(f"| {c} | {v['n']} | {v['pre']} | {v['post']} | {fmt_p(v['p'])} |")
    L += ["", "**Between conditions** (drop in loneliness, Welch t-test; not reported in the paper):", "",
          "| Comparison | Drop (AI) | Drop (other) | p |", "| --- | --- | --- | --- |"]
    for k, v in s3["between_conditions"].items():
        L.append(f"| {k} | {v['mean_x']} | {v['mean_y']} | {fmt_p(v['p'])} |")
    L += ["", "ANCOVA (after ~ before + condition, AI companion as reference): " +
          "; ".join(f"{k}: b = {v['b']}, p = {fmt_p(v['p'])}" for k, v in s3["ancova"].items()), "",
          "Starting loneliness by condition: " + ", ".join(f"{k} {v}" for k, v in s3["baseline_pre"].items()), ""]
    L += ["## Study 4: seven days", "", f"Finished all 7 days: AI companion {s4['n']['AI companion']}, control {s4['n']['Control']}.", "",
          f"Aggregate before vs after: {s4['reproduction']['pre']} → {s4['reproduction']['post']}, t = {s4['reproduction']['t']} "
          f"(paper: {PAPER['study4']['before']} → {PAPER['study4']['after']}, t = {PAPER['study4']['t']}).", "",
          "| Day | Before chat | After chat | Control | p (control vs after) | p (control vs before) |",
          "| --- | --- | --- | --- | --- | --- |"]
    for v in s4["by_day"]:
        L.append(f"| {v['day']} | {v['before']} | {v['after']} | {v['control']} | {fmt_p(v['p_control_vs_after'])} | {fmt_p(v['p_control_vs_before'])} |")
    co, wk = s4["carryover_model"], s4["week_change"]
    L += ["", f"Carry-over model (mixed model, chatbot group's pre-chat loneliness vs control): extra change per day = "
          f"{co['extra_drop_per_day']} (95% CI {co['ci95'][0]} to {co['ci95'][1]}), p = {fmt_p(co['p'])}.", "",
          f"Day 1 → day 7 change: chatbot group before chatting {wk['chatbot_before']}, control {wk['control']}, p = {fmt_p(wk['p'])}.", ""]
    L += ["## Study 5: companion vs assistant vs limited bot", "", "| Condition | n | Before | After | Paper | p |", "| --- | --- | --- | --- | --- | --- |"]
    for c, v in s5["reproduction"].items():
        pb, pa = PAPER["study5"][c]
        L.append(f"| {c} | {v['n']} | {v['pre']} | {v['post']} | {pb} / {pa} | {fmt_p(v['p'])} |")
    L += ["", "| Indirect effect | Reproduced (95% bootstrap CI) | Paper |", "| --- | --- | --- |"]
    for k, v in s5["mediation"].items():
        L.append(f"| {k} | {v['indirect']} [{v['ci95'][0]}, {v['ci95'][1]}] | {PAPER['study5'][k]} |")
    a = s5["alpha_after"]
    L += ["", f"Reliability of the 'after' scale: the R script uses items 1, 3, 3 (α = {a['as_in_script_items_1_3_3']}); "
          f"with items 1, 2, 3 it is α = {a['correct_items_1_2_3']}. The scores themselves use the right items.", ""]
    v = s6["reproduction"]
    L += ["## Study 6: loneliness measured only afterwards", "",
          f"AI companion {v['mean_x']} (n = {v['n_x']}) vs control bot {v['mean_y']} (n = {v['n_y']}), t = {v['t']}, p = {fmt_p(v['p'])}, d = {v['d']} "
          f"(paper: {PAPER['study6']['AI companion']} vs {PAPER['study6']['Control bot']}, d = 0.40).", ""]
    return "\n".join(L)


def main() -> None:
    RES.mkdir(exist_ok=True)
    FIG.mkdir(exist_ok=True)
    r = {"study3": study3(), "study4": study4(), "study5": study5(), "study6": study6()}
    (RES / "results.json").write_text(json.dumps(r, indent=2))
    (RES / "REPORT.md").write_text(report(r))
    figures(r["study3"], r["study4"])
    print(report(r))


if __name__ == "__main__":
    main()
