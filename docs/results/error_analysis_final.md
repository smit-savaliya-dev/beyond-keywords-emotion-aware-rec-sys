# Error analysis: R1 emotion model (M5v6_R1) against its twin (M4v6_R1)

Final test (dev), read from the saved prediction files (a further look at dev). Impressions with at least 10 candidates
(57,228 impressions). Per impression: AUC of the emotion model minus AUC of the twin. Median gain +0.0000;
36.3% of impressions improve, 31.6% get worse, 32.0% unchanged.
Columns: the first clicked headline, its two strongest emotions (GoEmotions percentile among all articles, 0-1), its personal match (how much closer it is to the user's
emotional history than to the average user's; rank 1 = best match in the list), the user's consistency (how similar their history items are
emotionally, 0-1), known history items, and where each model put the clicked story (1 = top).

## Summary
1. When emotion helped most, the clicked story was among the best emotional matches for that reader (personal-match rank 1-5), so the emotion model moved it up (e.g. from 10th to 3rd).
2. Most big wins are strongly fearful news (a school shooting, a fatal stabbing) clicked by readers whose history is also fear-heavy: emotion works when a reader's taste is clear and the story's tone is strong.
3. When emotion hurt most, the reader clicked something unlike their emotional history (match rank near the bottom), often with very short histories (1-3 items) where the profile is guesswork.
4. A few stories dominate both lists (the Kaepernick opinion piece appears 6 times, helped twice and hurt four times): the same story's emotion pushes it up for some readers and down for others.
5. These are extremes. Across all impressions about as many get worse as better (median change 0), and the average gain is small; the examples show how emotion works, not that it usually helps.

## 10 impressions where emotion helped most
| # | Clicked headline | Category | Top emotions | Personal match (rank in list) | Consistency | History | Rank twin -> emotion | AUC gain |
|---|---|---|---|---|---|---|---|---|
| 1 | South Carolina teen gets life in prison for deadly elementary school shooting | news | fear 0.98, nervousness 0.87 | +0.042 (1 of 12) | 1.00 | 2 | 10 -> 3 | +0.636 |
| 2 | This stately home is having the ultimate yard sale | finance | excitement 0.91, desire 0.88 | +0.106 (1 of 16) | 0.76 | 50 | 13 -> 5 | +0.533 |
| 3 | South Carolina teen gets life in prison for deadly elementary school shooting | news | fear 0.98, nervousness 0.87 | +0.047 (3 of 18) | 0.92 | 4 | 13 -> 4 | +0.529 |
| 4 | Former North Carolina State, NBA player Anthony Grundy dies in stabbing, police say | sports | fear 0.97, nervousness 0.90 | +0.016 (5 of 42) | 0.85 | 30 | 29 -> 8 | +0.512 |
| 5 | Opinion: Colin Kaepernick is about to get what he deserves: a chance | sports | desire 0.96, optimism 0.95 | +0.035 (1 of 11) | 0.86 | 3 | 6 -> 1 | +0.500 |
| 6 | Selena Gomez Stands Up for Taylor Swift Amid Her Music Battle: 'It's Greed, Manipulation and Power' | music | nervousness 0.88, fear 0.75 | +0.041 (5 of 25) | 0.89 | 4 | 23 -> 11 | +0.500 |
| 7 | Opinion: Colin Kaepernick is about to get what he deserves: a chance | sports | desire 0.96, optimism 0.95 | -0.087 (11 of 11) | n/a | 1 | 8 -> 3 | +0.500 |
| 8 | 30 Best Black Friday Deals from Costco | lifestyle | joy 0.93, excitement 0.90 | +0.047 (1 of 11) | 0.79 | 4 | 9 -> 4 | +0.500 |
| 9 | South Carolina teen gets life in prison for deadly elementary school shooting | news | fear 0.98, nervousness 0.87 | +0.044 (2 of 20) | 0.84 | 5 | 18 -> 9 | +0.474 |
| 10 | Former North Carolina State, NBA player Anthony Grundy dies in stabbing, police say | sports | fear 0.97, nervousness 0.90 | +0.026 (3 of 12) | 0.78 | 13 | 9 -> 4 | +0.455 |

## 10 impressions where emotion hurt most
| # | Clicked headline | Category | Top emotions | Personal match (rank in list) | Consistency | History | Rank twin -> emotion | AUC gain |
|---|---|---|---|---|---|---|---|---|
| 1 | Opinion: Colin Kaepernick is about to get what he deserves: a chance | sports | desire 0.96, optimism 0.95 | -0.042 (7 of 10) | 0.84 | 15 | 4 -> 9 | -0.556 |
| 2 | The world's most profitable company is about to go public | finance | annoyance 0.92, optimism 0.90 | -0.196 (15 of 15) | 1.00 | 2 | 8 -> 15 | -0.500 |
| 3 | Taylor Swift Says Scooter Braun, Scott Borchetta Are Blocking Her From Playing Old Hits at AMAs | music | annoyance 0.72, joy 0.40 | -0.242 (18 of 20) | n/a | 1 | 4 -> 13 | -0.474 |
| 4 | Judge agrees Alabama Islamic State recruit is not US citizen | news | optimism 0.71, curiosity 0.50 | -0.012 (5 of 10) | n/a | 1 | 4 -> 8 | -0.444 |
| 5 | Opinion: Colin Kaepernick is about to get what he deserves: a chance | sports | desire 0.96, optimism 0.95 | -0.111 (9 of 10) | 0.79 | 6 | 1 -> 5 | -0.444 |
| 6 | The Day in Sports: Thursday, November 14, 2019 | sports | excitement 0.94, desire 0.91 | -0.182 (22 of 28) | 0.77 | 2 | 10 -> 21 | -0.407 |
| 7 | Opinion: Colin Kaepernick is about to get what he deserves: a chance | sports | desire 0.96, optimism 0.95 | -0.037 (10 of 11) | 0.81 | 18 | 1 -> 5 | -0.400 |
| 8 | Opinion: Colin Kaepernick is about to get what he deserves: a chance | sports | desire 0.96, optimism 0.95 | -0.045 (9 of 11) | 0.70 | 4 | 6 -> 10 | -0.400 |
| 9 | White House releases summary of Trump's first call with Ukraine's Zelensky | news | excitement 0.58, joy 0.53 | -0.087 (14 of 16) | 0.80 | 9 | 2 -> 8 | -0.400 |
| 10 | Taylor Swift Rep Hits Back at Big Machine, Claims She's Actually Owed $7.9 Million in Unpaid Royalties | music | annoyance 0.83, joy 0.32 | -0.037 (6 of 11) | 0.74 | 3 | 2 -> 6 | -0.400 |

Chart: `archive/figures/v7_final/error_analysis.png`. Table: `results/tables/v7_error_analysis.csv`.

## Neural pair on validation: Neural + emotion (M7d) against Neural (M6)

Validation day (14 Nov), saved validation predictions; the test day is not used (D122). Impressions with at least 10 candidates
(24,535). Per impression: AUC of M7d minus AUC of M6. Median gain +0.0000; 42.5% of impressions improve,
34.9% get worse, 22.6% unchanged. M7d re-ranks M6's list with the personal emotion match (how much closer an
article is to the reader's last-50-click emotion profile than to the average profile), so the examples show what that match adds.
Reader profile = the two strongest emotions of the reader's history profile (percentiles, 0-1).

**Summary (from the table below).** In the 10 largest wins the clicked article had a median personal-match rank of
1.5 and moved from a median rank of 10 to 4;
in the 10 largest losses its median personal-match rank was 13.5 and it moved from
3.5 to 10. Emotion helps when the clicked article fits the reader's emotional history
and hurts when the reader clicks against it, as for the LightGBM pair above.

### 10 impressions where emotion helped most
| # | Clicked headline | Category | Article emotions | Reader profile (history items, consistency) | Personal match (rank in list) | Rank Neural -> Neural + emotion | AUC gain |
|---|---|---|---|---|---|---|---|
| 1 | Dwayne Johnson Announces 'Black Adam' 2021 Release Date | movies | excitement 0.91, joy 0.85 | excitement 0.65, joy 0.56 (50, 0.75) | +0.044 (1 of 11) | 7 -> 2 | +0.500 |
| 2 | Pelosi says Trump has admitted to bribery | news | annoyance 0.80, joy 0.22 | annoyance 0.68, curiosity 0.63 (10, 0.75) | +0.079 (2 of 15) | 9 -> 2 | +0.500 |
| 3 | 3 'health' products that are a waste of money, according to dietitians | health | annoyance 0.98, optimism 0.26 | annoyance 0.62, fear 0.58 (12, 0.72) | +0.061 (2 of 24) | 13 -> 2 | +0.478 |
| 4 | Meghan Markle and Hillary Clinton Secretly Spent the Afternoon Together at Frogmore Cottage | lifestyle | joy 0.98, excitement 0.96 | joy 0.67, excitement 0.62 (50, 0.78) | +0.046 (1 of 14) | 12 -> 6 | +0.462 |
| 5 | Kiss Cancel 'End of the Road' Tour of Australia and New Zealand Due to Illness | music | annoyance 0.82, fear 0.52 | joy 0.62, nervousness 0.58 (9, 0.78) | +0.060 (3 of 12) | 11 -> 6 | +0.455 |
| 6 | Georgia executes man convicted of killing convenience store clerk | news | fear 0.85, annoyance 0.84 | joy 0.67, annoyance 0.63 (9, 0.79) | +0.057 (1 of 10) | 9 -> 5 | +0.444 |
| 7 | CMA Awards 2019: How did Dolly Parton, Reba McEntire and Carrie Underwood do as hosts? | music | curiosity 0.98, excitement 0.72 | curiosity 0.58, optimism 0.57 (50, 0.75) | +0.074 (1 of 10) | 8 -> 4 | +0.444 |
| 8 | 3 New Ways to Upgrade to Business Class Without Paying Full Price | travel | desire 0.88, optimism 0.83 | optimism 0.71, annoyance 0.60 (18, 0.80) | -0.014 (3 of 10) | 8 -> 4 | +0.444 |
| 9 | Georgia executes man convicted of killing convenience store clerk | news | fear 0.85, annoyance 0.84 | joy 0.62, annoyance 0.55 (6, 0.71) | +0.081 (1 of 19) | 11 -> 3 | +0.444 |
| 10 | 9 Amazing Transgender Women Who Changed History | lifestyle | excitement 0.89, curiosity 0.81 | annoyance 0.60, joy 0.57 (23, 0.80) | +0.046 (2 of 26) | 18 -> 7 | +0.440 |

### 10 impressions where emotion hurt most
| # | Clicked headline | Category | Article emotions | Reader profile (history items, consistency) | Personal match (rank in list) | Rank Neural -> Neural + emotion | AUC gain |
|---|---|---|---|---|---|---|---|
| 1 | Abandoned 'unicorn' puppy has a tail on its head | video | annoyance 0.80, fear 0.71 | excitement 0.69, curiosity 0.65 (42, 0.80) | -0.093 (10 of 10) | 3 -> 8 | -0.556 |
| 2 | The 1 reason you shouldn't hesitate to claim Social Security early | finance | optimism 0.87, annoyance 0.36 | joy 0.81, excitement 0.66 (9, 0.80) | -0.155 (19 of 19) | 5 -> 14 | -0.500 |
| 3 | The 1 reason you shouldn't hesitate to claim Social Security early | finance | optimism 0.87, annoyance 0.36 | joy 0.58, excitement 0.53 (5, 0.71) | -0.161 (13 of 13) | 3 -> 9 | -0.500 |
| 4 | Abandoned 'unicorn' puppy has a tail on its head | video | annoyance 0.80, fear 0.71 | curiosity 0.61, joy 0.58 (34, 0.79) | -0.011 (11 of 11) | 1 -> 6 | -0.500 |
| 5 | LASIK eye surgery should be taken off market, ex-FDA adviser says | health | optimism 0.76, annoyance 0.68 | joy 0.70, nervousness 0.59 (39, 0.77) | -0.095 (13 of 13) | 2 -> 8 | -0.500 |
| 6 | Astros' Verlander, Mets' deGrom win 2nd Cy Young Awards | sports | excitement 0.75, optimism 0.49 | fear 0.60, nervousness 0.55 (24, 0.78) | -0.053 (27 of 28) | 5 -> 18 | -0.481 |
| 7 | This is Chick-fil-A's most-ordered menu item | foodanddrink | curiosity 0.92, excitement 0.86 | annoyance 0.70, fear 0.62 (45, 0.81) | -0.079 (16 of 16) | 4 -> 11 | -0.467 |
| 8 | Richard Sherman tells NFL players to save their money and prepare for a strike | sports | fear 0.67, annoyance 0.58 | excitement 0.63, joy 0.55 (22, 0.78) | -0.075 (13 of 16) | 4 -> 11 | -0.467 |
| 9 | The 1 reason you shouldn't hesitate to claim Social Security early | finance | optimism 0.87, annoyance 0.36 | nervousness 0.69, fear 0.67 (50, 0.81) | -0.110 (16 of 16) | 3 -> 10 | -0.467 |
| 10 | Family told to take down Christmas display because it's too soon to decorate | lifestyle | joy 0.91, annoyance 0.88 | curiosity 0.69, nervousness 0.60 (9, 0.79) | -0.031 (14 of 14) | 4 -> 10 | -0.462 |

Table: `results/tables/error_analysis_m7d_valid.csv` (`scripts/steps/11_03_error_analysis_m7d.py`).
