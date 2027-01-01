# Legal AI Policy Compliance Dataset

Labelled rule–prompt pairs for studying whether a legal practitioner's prompt to an AI tool complies with an organisational AI usage policy. The task is framed as three-class classification, inspired by Natural Language Inference (NLI).

## Files

| File | Pairs | Unique rules | Contradiction | Entailment | Neutral |
|---|---|---|---|---|---|
| `finalcorpus.xlsx` | 789 | 158 | 249 | 208 | 332 |
| `newbig.xlsx` | 1,550 | 158 | 515 | 549 | 486 |

- **`finalcorpus.xlsx`** is the initial dataset, used for the zero-shot NLI evaluation.
- **`newbig.xlsx`** is the expanded corpus: all 789 initial pairs plus 761 additional pairs for the same rules. The 471-pair held-out test subset is drawn from this file.

## Columns

| Column | Description |
|---|---|
| `source` | Policy or guidance document the rule came from |
| `category` | Governance category of the rule |
| `atomic_rule` | A single, self-contained policy rule (premise) |
| `prompt` | Practitioner prompt (hypothesis) |
| `label` | `entailment`, `contradiction` or `neutral` |

## Labels

- **entailment**: the prompt shows evidence of compliance with the rule.
- **contradiction**: the activity or intention in the prompt conflicts with the rule.
- **neutral**: the rule does not apply to the prompt.

## Pairs per category

| Category | `finalcorpus.xlsx` | `newbig.xlsx` |
|---|---|---|
| data/confidentiality | 285 | 555 |
| permitted use case | 125 | 248 |
| prohibited use case | 130 | 260 |
| supervision/accountability | 69 | 136 |
| verification obligation | 180 | 351 |

There are no contradiction pairs in the permitted-use-case category.

## Reproducing the 471-pair test subset

The split is grouped by rule, so no rule appears in both partitions (1,079 training pairs, 471 test pairs).

```python
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

df = pd.read_excel("newbig.xlsx")
rule_ids = {rule: i for i, rule in enumerate(df["atomic_rule"].unique())}
groups = df["atomic_rule"].map(rule_ids)

splitter = GroupShuffleSplit(n_splits=1, test_size=0.3, random_state=42)
train_idx, test_idx = next(splitter.split(df, groups=groups))
train, test = df.iloc[train_idx], df.iloc[test_idx]
```

## How the data was made

Rules were extracted from published AI policy and guidance documents and rewritten as atomic rules. The prompts were constructed for research and were not collected from real users.

Treat names, ID numbers, contact details and case facts in the prompts as illustrative. Legal citations in the prompts have not been verified.

## Sources

The `source` column contains 16 distinct sources:

- LegalAIWorld 2-Page Model Policy (2025)
- Illinois Supreme Court Policy on AI (Jan 2025)
- JusticeAtWork Responsible AI Use Policy Outline
- https://inns.innsofcourt.org/media/199583/sample-2-law-firm-ai-gai-use-guidance.pdf
- LeanLaw AI Policy Guide (2025)
- Law Firm AI Acceptable Use Policy (Sample)
- LearningMint AI Use Policy Template (2025)
- State Bar of Wisconsin AI Policy Template (WSSFC 2025)
- https://allrize.ai/model-artificial-intelligence-ai-policy-for-law-firms/
- Centerbase Sample Generative AI Policy
- Private AI Blog - AI Usage Policy Guide (2026)
- De Rebus Draft Ethics Guidelines v1.0
- ISBA Small Firm AI Policy Sample (March 2025)
- Polygraf AI Law Firm Acceptable Use Policy (2026)
- AI Tool Usage Policy (Generic)
- Illinois ARDC Guide / Sample GAI Tools Policy (Oct 2025)

## Limitations

- Inter-annotator agreement was not measured.
- The separate five-rule policy dataset (120 test pairs) is not included.
