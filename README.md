# parasocial-repro

**Read it as a page:** https://abhiramiramadas.github.io/parasocial-repro/

**I reran a Harvard study on AI companions and loneliness from its raw data. Every headline number reproduced. Then I asked questions the paper didn't.**

The study is De Freitas, Uğuralp, Uğuralp & Puntoni, *AI Companions Reduce Loneliness* (Harvard Business School Working Paper 24-078, 2024; later published in the *Journal of Consumer Research*, 2025). The authors shared their data and R code on [OSF](https://osf.io/hf9xe). This repo rebuilds the analysis in Python from those raw files.

![Study 4: the relief is real, but it resets by the next day](figures/study4_relief_resets.png)

## What I found

**1. The paper reproduces exactly.** Every mean, sample size and test statistic I checked matches the paper to two decimals. That includes Study 3's five conditions, Study 4's seven days, Study 5's mediation, and Study 6. The authors' exclusions are applied the same way, step by step ([`repro/load.py`](repro/load.py)).

**2. The main result survives without the big exclusion.** Study 3 removed 305 of 601 people for failing a comprehension check. Put them back and the AI companion still lowers loneliness (36.6 → 29.9, n = 105, p < .001).

**3. The chatbot matched a human, but it didn't clearly beat YouTube.** The paper tests each condition against itself, before vs after. Comparing conditions directly:

| Comparison (drop in loneliness after 15 min) | AI companion | Other | p |
| --- | --- | --- | --- |
| vs doing nothing | −6.8 | +4.9 | < .001 |
| vs YouTube | −6.8 | −3.1 | 0.12 |
| vs talking to a human | −6.8 | −7.1 | 0.92 |

The "on par with a human" claim holds up well. "Better than YouTube" isn't supported by a direct test. The YouTube group was small (n = 37), so this is a lack of evidence, not evidence of no difference.

**4. The relief resets by the next day (Study 4).** Every day, 15 minutes with the chatbot lowered loneliness by about 5–9 points. But before each day's chat, the chatbot group was no less lonely than people who never used it, on all seven days (p from 0.34 to 0.97). Over the week, their pre-chat loneliness fell 11.6 points against 10.2 for the control group, a difference that isn't significant (p = 0.36). A mixed model finds at most a small carry-over: 0.35 points a day (95% CI 0.04 to 0.66). Both groups got less lonely just from being in the study.

**5. Two numbers in the working paper look swapped (Study 5).** The paper says the "performance" path explains −2.70 points of the companion's advantage over the AI assistant and −1.16 over the control bot. The data gives the reverse: −1.16 vs the assistant and −2.70 vs the control bot. That's the order you'd expect, because the paper reports the control bot was rated far worse on performance (51 vs 69 out of 100). The paper's conclusion, that feeling heard matters more than performance, still holds. I haven't checked whether the published version corrected this.

**6. A small slip in the reliability check.** The R scripts compute the reliability of the "after" loneliness scale with items 1, 3 and 3 instead of 1, 2 and 3 (α 0.963 vs 0.944 in Study 5). The scores themselves use the right items, so no result changes.

## What this does and doesn't mean

The authors did careful, pre-registered work and shared everything, which is the only reason any of this is checkable. My reading: a caring chatbot reliably makes people feel less lonely *for a while*, about as much as a chat with a stranger does. This data doesn't show that the effect builds up over a week. That fits the [MIT/OpenAI trial](https://arxiv.org/abs/2503.17473), where heavier use over four weeks went with *more* loneliness, not less.

## Run it

1. Download the authors' data: go to [osf.io/hf9xe](https://osf.io/hf9xe) → Files → OSF Storage → *Download as zip*. Unzip it, then unzip `code_and_data.zip` inside.
2. Put the `code_and_data` folder at `data/code_and_data` in this repo (or set `REPRO_DATA` to its path).
3. Run:

```bash
pip install -r requirements.txt
python -m repro.run_all      # writes results/ and figures/, ~30 s
python -m pytest -q           # checks the numbers against the paper
```

The raw data is not included here. It belongs to the authors, so get it from OSF.

## Files

| Path | What it is |
| --- | --- |
| [`repro/load.py`](repro/load.py) | Loads each study and applies the authors' exclusions |
| [`repro/run_all.py`](repro/run_all.py) | Reproduction, stress tests, figures |
| [`results/REPORT.md`](results/REPORT.md) | Every number, next to the paper's |
| [`results/results.json`](results/results.json) | The same, machine-readable |
| [`tests/`](tests) | Checks that the reproduced numbers match the paper |

Study numbers follow the 2024 working paper ([arXiv 2407.19096](https://arxiv.org/abs/2407.19096)). In the OSF folders they are `e2_loneliness` (Study 3), `e3_longitudinal` (Study 4), `e4_generalist_ai` (Study 5) and `eS3_post_measures_only` (Study 6).

Part of investigation 004, [*Intimacy at a distance*](https://abhiramiramadas.github.io/observatory/investigations/intimacy-at-a-distance/), in my research observatory.

## Credit

All data and the original analysis: Julian De Freitas, Ahmet Kaan Uğuralp, Zeliha Oğuz-Uğuralp and Stefano Puntoni. Any mistakes in this reanalysis are mine.

Code in this repo: MIT licence.
