# Ethics

The project ranks content using emotion inferred from text and from a reader's past clicks. This page states what the project does and
does not do, the risks, and how the work handles them. Background reading (in the project folder, not in the repository): the NRC
papers on the ethics of emotion recognition and on the practical ethics of lexicons.

## What is inferred, and what is not
- Emotion is inferred from **article text** (GoEmotions on title and abstract, NRC lexicons). A reader's "emotional profile" is only the
  average emotion of the articles in their click history.
- The project never infers or claims a person's **emotional state**. The wording rule is: "emotional context inferred from the user's recent
  reading", never "the user's emotional state" (`README.md`, `docs/START_HERE.md`).
- No personal data beyond the anonymised MIND logs is used; user ids are MIND's anonymised ids.

## Risks and what the results say about them
| Risk | What the project found | Where |
|---|---|---|
| **Narrowing / filter bubbles**: matching emotions could show readers more of the same | Emotion models put slightly more of the reader's own dominant emotion in the top 10 (+0.6% to +3.1% of the twin's value) and lower emotional distance in the list; the number and entropy of distinct emotions change by less than 1%; catalogue coverage never falls | `docs/results/week10_findings.md`, `4_analysis/diversity_final.png`, `coverage_final.png` (D114-D115) |
| **Mood loops**: readers of negative news could be pushed further into negative news | Readers with mostly negative histories click emotionally similar articles at least as often as positive readers (no sign of "mood repair"); an emotion-matching ranker would reinforce this pattern | `4_analysis/mood_repair.png` (D113, D116) |
| **Manipulation in advertising**: emotion targeting can exploit vulnerable moments | The project does not test ads and makes no ad claim; any ad use would need consent, transparency and limits on targeting negative emotions | `docs/results/final_results_table.md` (claims not allowed) |
| **Model bias**: GoEmotions was trained on Reddit comments; lexicons encode their annotators' views | Emotion scores are validated on SemEval-2007 with moderate agreement; topic words in lexicons are not filtered (D07); scores are treated as noisy signals, never as facts about people | D07, D46-D49 |
| **Over-claiming**: small statistical gains presented as large benefits | Effects are reported with confidence intervals, Holm correction and effect sizes, and a list of claims not allowed | `docs/results/final_results_table.md`, `docs/method/limitations.md` |

## Data and licences
- **MIND** (Microsoft News Dataset): used under its research licence; not redistributed (`data/` is git-ignored).
- **NRC EmoLex and NRC VAD**: research-only licence; kept out of the repository (`data/external/nrc/`, git-ignored).
- **SemEval-2007 Task 14**: downloaded by a script for validation only, not redistributed.
- **GoEmotions model** (`SamLowe/roberta-base-go_emotions`) and **all-mpnet-base-v2**: public pretrained models, used as published.

## Safeguards a deployed system would need
1. A diversity constraint or re-ranking so the own-emotion share cannot grow unchecked.
2. Caps on promoting strongly negative content to readers whose history is already negative.
3. Transparency to users that emotional tone is one ranking signal, with an opt-out.
4. Monitoring of narrowing and coverage over time, not only of clicks.

None of these were built; they are recommendations from the findings above.
