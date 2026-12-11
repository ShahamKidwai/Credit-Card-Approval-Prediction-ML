# AI/ML Project | Credit Card Approval Prediction Using Decision Trees

Can a smaller decision tree predict historical credit card approvals more accurately while making its decisions easier to explain?

In this banking case study for the **Post Graduate Program in Artificial Intelligence and Machine Learning (PGP-AIML)**, I compared three decision tree classifiers using historical applicant data. The **pre-pruned tree achieved 86.92% test accuracy** with 38 leaves, compared with 82.08% accuracy and 515 leaves for the unpruned tree.

[Compare models](notebooks/10_compare.ipynb) · [Explore decision rules and feature importance](notebooks/11_interpretation.ipynb)

## Model performance

The target was the historical approval decision (`Approval`). F1 balances precision and recall for the approved class (`Yes`).

| Model | Train F1 | Validation F1 | Test F1 | Test accuracy | Depth | Leaves |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [Unpruned baseline](notebooks/07_base_tree.ipynb) | 1.0000 | 0.8584 | 0.8385 | 82.08% | 22 | 515 |
| [Pre-pruned tree](notebooks/08_pre_pruning.ipynb) | 0.9010 | **0.8968** | **0.8858** | **86.92%** | 7 | 38 |
| [Post-pruned tree](notebooks/09_post_pruning.ipynb) | 0.9038 | 0.8917 | 0.8772 | 86.17% | 9 | 28 |

The baseline fit the training data perfectly, but its F1 dropped sharply on validation data. Both pruning strategies narrowed that gap.

- **Pre-pruning** limited tree depth and required minimum sample counts for splits and leaves. It achieved the highest validation and test F1.
- **Post-pruning** used cost-complexity pruning to remove branches after training. It produced the fewest leaves and finished 0.75 percentage points behind the pre-pruned tree on test accuracy.

## What shaped the predictions?

The [interpretation notebook](notebooks/11_interpretation.ipynb) examines the **post-pruned tree**. Credit score accounted for 59.6% of its feature importance and debt-to-income ratio for 25.6%. Annual income, prior default, and revolving credit utilization rounded out the top five. These values describe how the tree split the data. They do not establish why the bank approved individual applications.

The notebook also compares predicted and historical approval rates by gender. The largest predicted gap was 15.66 percentage points, compared with 7.00 points in the historical decisions. The smallest group included only 24 applicants, so the estimate warrants further investigation.

## Underwriting applications and limits

An analyst could trace an application through the tree to review the rules behind a prediction. This case study explored how those explanations could support consistent reviews, reduce manual processing, and help document decisions for compliance review.

The model predicts past approval decisions. It does not estimate repayment risk. The study did not measure operational savings or establish fairness or regulatory compliance.

## Reproduce the analysis

The project uses Python, pandas, NumPy, scikit-learn, Matplotlib, Seaborn, and Jupyter. I used OpenAI Codex to accelerate implementation across the machine learning workflow.

1. Place the case study dataset at `data/raw/Liberty_Heritage_Data.csv`. The raw CSV is excluded from version control.
2. From the repository root, create a virtual environment and launch Jupyter.

   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   python -m pip install -r requirements.txt
   jupyter notebook
   ```

   On macOS or Linux, use `source .venv/bin/activate` for the activation step.

3. Run the [notebooks](notebooks/) in numerical order. Earlier notebooks generate the datasets used by later steps.

| Notebooks | Workflow |
| --- | --- |
| [01](notebooks/01_data_understanding.ipynb)–[03](notebooks/03_eda.ipynb) | Inspect applicant data, check data quality, and explore approval patterns |
| [04](notebooks/04_preprocessing.ipynb)–[05](notebooks/05_split_and_encode.ipynb) | Engineer features, split the data, and encode predictors |
| [06](notebooks/06_baselines.ipynb)–[09](notebooks/09_post_pruning.ipynb) | Establish simple benchmarks and train the three decision trees |
| [10](notebooks/10_compare.ipynb)–[11](notebooks/11_interpretation.ipynb) | Compare performance, visualize splits, and review group approval rates |
