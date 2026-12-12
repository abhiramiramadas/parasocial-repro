"""Load each study's raw OSF data and apply the authors' exclusions, step by step.

Every rule below mirrors the authors' R scripts (code_and_data/e*/e*.R on OSF,
https://osf.io/hf9xe). Study numbers follow the 2024 working paper
(HBS 24-078 / arXiv 2407.19096); the OSF folder names are given alongside.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path(os.environ.get("REPRO_DATA", Path(__file__).resolve().parents[1] / "data" / "code_and_data"))

# Participants in Study 3's YouTube condition who did not upload a valid watch
# history; the list is hard-coded in the authors' e2.R.
YOUTUBE_EXCLUDED = {586, 564, 548, 498, 497, 491, 466, 462, 437, 412, 410, 396, 372,
                    353, 352, 299, 289, 287, 284, 257, 248, 238, 237, 233, 330, 232}


def _num(df: pd.DataFrame, cols: list[str]) -> pd.Series:
    return df[cols].apply(pd.to_numeric, errors="coerce").mean(axis=1)


def study3(comprehension: bool = True, believed_only: bool = True) -> pd.DataFrame:
    """Study 3 (OSF e2_loneliness): one 15-minute session, five conditions.

    comprehension: apply the comprehension-check exclusion (removes 305 of 601).
    believed_only: for the 'chatbot posing as a human' condition, keep only people
                   who believed they were talking to a person.
    """
    d = pd.read_csv(DATA / "e2_loneliness/data/data.csv", sep=";", dtype=str)
    d = d[d.Finished == "1"]
    d = d[(d.att_1 == "2") & (d.att_2 == "2")]
    d = d[~(pd.to_numeric(d["Duration..in.seconds."]) < 900)]
    d = d.drop_duplicates("workerId")
    if comprehension:
        d = d[(d.comp_2 == "1") & (d.comp_1 == "2")]
    posed = (d.condition == "another person") & (d.condition_2 == "ai")
    not_believed = posed & (d.believe_q == "2")
    d = d[~d.workerId.astype(int).isin(YOUTUBE_EXCLUDED)]
    d = d[d.able_nothing != "2"]
    not_believed = not_believed.reindex(d.index)
    posed = posed.reindex(d.index)
    cond = pd.Series(index=d.index, dtype=object)
    cond[d.condition == "nothing"] = "Doing nothing"
    cond[(d.condition == "another person") & (d.condition_2 == "0")] = "Human"
    cond[d.condition == "conversational AI companion"] = "AI companion"
    cond[d.condition == "youtube"] = "YouTube"
    cond[posed & ~not_believed] = "AI posing as human"
    if not believed_only:
        cond[posed & not_believed] = "AI posing as human"
    out = pd.DataFrame({
        "id": d.workerId.astype(int),
        "condition": cond,
        "pre": _num(d, [f"lonely_{i}_3" for i in range(1, 5)]),
        "post": _num(d, [f"lonely_{i}_after_3" for i in range(1, 5)]),
    })
    return out.dropna(subset=["condition"])


def study4() -> pd.DataFrame:
    """Study 4 (OSF e3_longitudinal): 7 days, AI companion ('Experience') vs 'Control'.

    Returns long data: one row per person per day, with before/after loneliness for
    the Experience group and a single daily rating for the Control group.
    Only people who completed all 7 days are kept, as in the paper.
    """
    p = DATA / "e3_longitudinal/data"
    d1 = pd.read_csv(p / "data_day1.csv", dtype=str)
    d1["day"] = 1
    d1 = d1[(d1.att1 == "2") & (d1.att2 == "2")]
    d1 = d1[~((d1.worker_id == "408") & (d1.condition == "Control"))]  # duplicate, per e3.R

    def ok(a: str, b: str) -> pd.Series:
        return (d1[a] == "1") & (d1[b] == "1")

    d1 = d1[ok("comp_1_p", "comp_2_p") | ok("comp_1_c", "comp_2_c") | ok("comp_1_e", "comp_2_e")]
    frames = [d1]
    for k in range(2, 8):
        x = pd.read_csv(p / f"data_day{k}.csv", dtype=str)
        x = x[(x.Finished == "1") & x.worker_id.notna()].drop_duplicates("worker_id")
        x["day"] = k
        frames.append(x)
    a = pd.concat(frames, ignore_index=True)
    finished = set(a[a.day == 1].worker_id)
    for k in range(2, 8):
        finished &= set(a[a.day == k].worker_id)
    group = d1.set_index("worker_id").condition
    a = a[a.worker_id.isin(finished)].copy()
    a["group"] = a.worker_id.map(group)
    a = a[a.group.isin(["Experience", "Control"])]
    return pd.DataFrame({
        "id": a.worker_id,
        "group": a.group.map({"Experience": "AI companion", "Control": "Control"}),
        "day": a.day.astype(int),
        "before": _num(a, [f"exp_lonely_before_{i}" for i in (1, 2, 3)]),
        "after": _num(a, [f"exp_lonely_after_{i}" for i in (1, 2, 3)]),
        "control": _num(a, [f"control_loneliness_{i}" for i in (1, 2, 3)]),
    })


def _simple(path: str) -> pd.DataFrame:
    d = pd.read_csv(DATA / path, dtype=str)
    d = d[(d.att1 == "2") & (d.att2 == "2")]
    d = d[(d.comp_1 == "1") & (d.comp_2 == "1")]
    return d


def study5() -> pd.DataFrame:
    """Study 5 (OSF e4_generalist_ai): AI companion vs AI assistant vs limited control bot."""
    d = _simple("e4_generalist_ai/data/data.csv")
    names = {"regular": "AI companion", "generalist_ai": "AI assistant",
             "generalist_ai_v3": "AI assistant", "rudimentary": "Control bot"}
    return pd.DataFrame({
        "condition": d.condition.map(names),
        "pre": _num(d, [f"lonely_before_{i}" for i in (1, 2, 3)]),
        "post": _num(d, [f"lonely_after_{i}" for i in (1, 2, 3)]),
        "heard": _num(d, [f"heard_{i}_1" for i in (1, 2, 3)]),
        "performance": _num(d, [f"perf_{i}_1" for i in range(1, 6)]),
        **{f"after_item_{i}": pd.to_numeric(d[f"lonely_after_{i}"], errors="coerce") for i in (1, 2, 3)},
    }).dropna(subset=["condition"])


def study6() -> pd.DataFrame:
    """Study 6 (OSF eS3_post_measures_only): loneliness measured only after the chat."""
    d = _simple("eS3_post_measures_only/data/data.csv")
    names = {"regular": "AI companion", "rudimentary": "Control bot"}
    return pd.DataFrame({
        "condition": d.condition.map(names),
        "post": _num(d, [f"lonely_after_{i}" for i in (1, 2, 3)]),
    }).dropna(subset=["condition"])


def cronbach_alpha(items: pd.DataFrame) -> float:
    items = items.dropna()
    k = items.shape[1]
    return float(k / (k - 1) * (1 - items.var(ddof=1).sum() / items.sum(axis=1).var(ddof=1)))


def d_av(before: pd.Series, after: pd.Series) -> float:
    """Paired Cohen's d with the average SD as denominator; matches effsize::cohen.d(paired=TRUE) values in the paper."""
    return float((before.mean() - after.mean()) / np.sqrt((before.var() + after.var()) / 2))
