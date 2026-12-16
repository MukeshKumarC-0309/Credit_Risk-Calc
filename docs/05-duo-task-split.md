# 05. Duo task split

Designed so the partner's work never blocks the lead's, and the lead's never waits on the partner. Every partner task is small (1-3 hours) and can be done in any order, whenever she has time.

## Lead (writes the code)

- Environment, download script, `src/` loader and evaluation function
- Core models and the upgrades A to D
- Results tables in `reports/`
- Final repo hygiene (clean-clone rerun)

## Partner (no prior ML needed)

| # | Task | Needs | Output |
|---|---|---|---|
| P1 | Plain-English data dictionary for the UCI columns | The UCI dataset page | `docs/data-dictionary-uci.md` |
| P2 | Rewrite `06-glossary.md` in her own words, flag anything unclear | Glossary | Updated glossary |
| P3 | Exploratory charts (class balance, distributions by default vs not) | Lead's loader (from day 3) | Charts in `reports/` |
| P4 | Failure analysis: look at about 30 customers the model got confidently wrong and group them into patterns | Core predictions | Short notes |
| P5 | Draft the "what we did" README sections in plain language | Results tables | README draft |
| P6 | Slides for the club | Final results | Deck |

If she only has time for two things, make them **P2** and **P4**. They teach her the most and need the least setup.

## Rules that prevent pain

- **One file, one owner.** Do not both edit the same notebook. Notebooks conflict badly in git.
- **Shared code is only in `src/`.** Neither person writes a private copy of the loader, split or metric.
- **Commit small and often.** Pull before you push.
- **Both people must be able to explain every number.** Whoever did not write a model should still be able to say, in one sentence, what it does and what its AUC means.
- **If she disappears for a few days,** nothing stalls. P3 to P6 wait for her; everything else keeps moving.
