# data/

`warriner.csv` — valence and arousal norms for 13,915 English lemmas (Warriner, Kuperman
and Brysbaert, 2013; reference [4] of the brief), on a 1–9 scale. Columns `word`, `valence`,
`arousal` are `Word`, `V.Mean.Sum` and `A.Mean.Sum` of the published ratings. Words are
lowercased; the ten that then appear twice (case variants such as `AIDS`/`aids`, `Coke`/`coke`)
keep the mean of their two ratings, which leaves 13,905 words.

Source: `Ratings_Warriner_et_al.csv`, https://github.com/JULIELab/XANEW (copy of the
supplementary material of the paper). Downloaded 3 December 2026.

The norms are an external word list. Nothing in them is estimated on this dataset, so
using them as a lyric feature is not fitting on the data (Lecture 8, rule 4). They were
also the instrument the MERGE authors used to place AllMusic *tags* on the plane; here
they are applied to the *lyrics*, a different input.
