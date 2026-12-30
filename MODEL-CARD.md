# Model card: Health AI Testing Lab v1.0
**Intended use:** education in how binary classification, threshold selection, calibration, synthetic distribution shift and model explanations work. Audience: adult students/developers learning ML. **Not intended:** any patient-level decision, individual disease prediction, diagnosis, screening, triage, treatment, clinical use or health-provider decision support.

## Inputs and labels
The four integer signals represent fictional dimensionless features on 0–100; they are not medical measurements and have no medical units or corresponding clinical thresholds. Each context uses independently seeded beta-distributed inputs. A fictional label generator combines weighted signals, an interaction, independent noise and stochastic Bernoulli draws. The labels are explicitly synthetic binary classes, not real clinical outcomes. There is no data from real people.

## Reproducibility
Seed base 4801, context seeds 4801,4901,5001. Every scenario: 2,400 generated training rows, 800 disjoint held-out rows with another RNG seed, and 600 generated shift rows using different beta parameters, another seed and a different intercept. All synthetic rows derive from the same invented design. The shift challenge is not external or prospective clinical validation. We did not tune the chosen decision threshold against these results; changes in UI are for learning, not selection of a clinical threshold.

Algorithms: regularized scikit-learn logistic regression (features scaled by 100, max_iter 1500) and random forest (32 trees, max depth 5, min_samples_leaf 24). The exported Go core runs logistic sigmoid and averages tree leaf frequencies. Forest thresholds use scikit-learn float32 input behavior. Learner sees actual model parameters, not a language-model guess.

## Evaluation
ROC AUC, Brier score and log loss are computed in Python; interactive threshold counts, accuracy, precision, sensitivity/recall, specificity, F1, AUC and reliability bins are computed by Go. Accuracy is the share of generated labels predicted correctly, not disease diagnosis accuracy. AUC ranges from 0–1, ties weighted equally. Brier is mean squared error for the synthetic label. Zero-denominator precision or recall is shown as 0 by convention; AUC undefined if either actual class absent. Calibration bins report only nonempty bin statistics. Logistic contributions are signed terms in log-odds, not causal contributions. Random forest importance is global, not case-specific. The case reference is known only if the original fictional signals are unchanged.

## Limitations
Generated labels are intentionally noisy and dependent on the artificial data mechanism. No human subjects, clinical population, actual clinical reference standard, independent validation, fairness claim, clinical threshold, uncertainty interval for real people or regulatory approval. These metrics cannot be interpreted as real-world disease prediction accuracy. Perturbation is illustrative, not a clinical counterfactual. Do not use real personal or clinical measurements. No medical decisions. Public educational release, with no clinical use.

## Measured synthetic performance at 0.50 threshold

| Scenario | Model | Test accuracy | Test AUC | Test Brier | Shift accuracy | Shift AUC | Shift Brier |
|---|---|---:|---:|---:|---:|---:|---:|
| Metabolic pattern | logistic | 63.5% | 0.682 | 0.226 | 78.3% | 0.750 | 0.158 |
| Metabolic pattern | forest | 64.8% | 0.683 | 0.226 | 77.5% | 0.733 | 0.163 |
| Cardiovascular pattern | logistic | 64.1% | 0.705 | 0.220 | 76.0% | 0.667 | 0.178 |
| Cardiovascular pattern | forest | 63.9% | 0.700 | 0.221 | 75.8% | 0.658 | 0.186 |
| Respiratory pattern | logistic | 64.5% | 0.689 | 0.223 | 74.7% | 0.722 | 0.181 |
| Respiratory pattern | forest | 63.4% | 0.680 | 0.226 | 74.2% | 0.718 | 0.186 |

All numbers above are generated-label performance, not medical accuracy. Native Go and actual browser WebAssembly inference matched Python on 96 test cases. Go WebAssembly evaluation matched Python metrics for all 12 context/model/dataset combinations.

Retest: eight WebAssembly test groups pass, including 96 original Python parity comparisons, 24 preset/model parity comparisons, 60 threshold sweeps, 96 corner-case predictions and metric parity in all 12 context/model/dataset combinations.
