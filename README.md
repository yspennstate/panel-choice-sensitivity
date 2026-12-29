# How much variation in panel choice can erase a log-score gain?

[Read the paper (PDF)](panel-choice.pdf) · [LaTeX](panel-choice.tex) · [Main table](aggregate.json) · [Independent formula check](check.json) · [CDC comparison](linkage.json)

A mean change of **0.063072** in panel weights measured by total variation sufficed to remove the gain from a fixed adjustment for reported health on 16,531 evaluation records. The corresponding exam-weighted measure was **0.112103**. A rowwise construction and a bound over every common center agree numerically. The original predictions are fixed. The calculation describes the sensitivity of a retrospective score, with no inference about treatment, clinical decisions or external validity.

The 96-month endpoint from the derived data matched the original NCHS endpoint on every included record. Using the status field alone in the derived table missed 273 training and 348 evaluation events. In NHANES III, 10,309 follow-up times in the extract were 240 months where NCHS gives 241–373 months. This matters at the inclusive 240-month cutoff, which would gain 1,667 events incorrectly. See [source comparison](linkage.json) before reusing the data.

## What was checked

* Rebuilt the fixed family using a separate logistic fit in [replicate.py](replicate.py). Recovered the 1,042/1,043 exception boundary and the sign change between 0.512877 and 0.512878 for a uniform personal fraction. Neither quantity is the new budget.
* Recomputed each endpoint directly from NCHS MORTSTAT and PERMTH_EXM and refit all 512 models in [the official run](official-result.json). This reuses the original cohort.
* Tested [the optimizer](tv.py) against a dense formulation using explicit absolute-value constraints. Ten exact interior cases passed, as did boundary and invalid-input checks. Among 23 nondegenerate comparison instances the largest difference in cost was below 5.5e-9.
* Checked a single-column construction without the active-set algorithm. For all four runs, mask 493 had the highest supporting score. The nearest competing column was separated by more than 3e-6. The second calculation shares the fitted panels. The bounds use floating-point arithmetic.
* [control.wl](control.wl) contains a data-free symbolic check whose exact answer is 1/4 by the proof in the note. Running it is optional. No cloud result is claimed.

## Reproduce

Use Python 3.13 and the pinned libraries in a fresh environment. The data folder is a sibling of this folder. Keep it outside Git. The first three commands require package and data access. The statistical checks then run locally with assertions enabled.

```text
python -m pip install -r requirements.txt
python download.py
python get_official.py
python test_tv.py
python link.py
python replicate.py
python replicate.py --targets official --out official-result.json
python verify_column.py
python validate.py
pdflatex -no-shell-escape -halt-on-error panel-choice.tex
pdflatex -no-shell-escape -halt-on-error panel-choice.tex
```

The scripts write aggregates only. Run in a copy when comparing with the deposited JSON. The [ten pinned inputs](sources.csv) come from [BioAge](https://github.com/dayoonkwon/BioAge) and [NHANES continuous](https://github.com/protobi/nhanes-continuous). The five public-use mortality files and [SAS layout](official-sources.json) come from [NCHS](https://ftp.cdc.gov/pub/health_statistics/NCHS/datalinkage/linked_mortality/). The [codebook](https://www.cdc.gov/nchs/data/datalinkage/public-use-linked-mortality-files-data-dictionary.pdf) defines the outcome. We normalize pooled examination weights in the evaluation set following the proportional cycle weighting in the [NHANES analytic guidelines](https://wwwn.cdc.gov/Nchs/data/nhanes/analyticguidelines/99-10-analytic-guidelines.pdf). We do not use this as a population estimate.

The [data tables](results.csv) contain every endpoint and weighting comparison. The two BioAge assets, eight demographic assets, five public mortality files and their layout are identified by URL and SHA-256 in the manifests. The download scripts refuse a changed input. To compare the original files with this release, use [SHA256SUMS](SHA256SUMS) before rerunning any script.

## Scope and disclosures

Yitzchak Shmalo, 29 December 2026. This is a statistical methods preprint. The [paper](panel-choice.pdf) describes the research program's funding, equity and management interests, and OpenAI Codex's contribution. It has not undergone independent human review. Individual records, identifiers and predictions are excluded. The paper uses a different training and evaluation split from the [mortality-score study](https://github.com/yspennstate/self-rated-health-mortality-score). Please use the source datasets under their applicable terms.
