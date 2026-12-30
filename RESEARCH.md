# Product research and implementation decisions
Health AI Testing Lab uses real ML algorithms on simulated data. It does not reproduce a clinical risk calculator or pretend to be one.

| Reference | Observed product/research principle | Implemented here |
| --- | --- | --- |
| [CDC Prediabetes Risk Test](https://www.cdc.gov/diabetes/takethetest/about-the-test.html) | Screening tools have an explicit purpose and need an appropriate validation basis; risk scores are not diagnoses. | Simple context selection, clearly fictional signals, warning next to scores; no patient screening. |
| [NIDDK Diabetes Tests & Diagnosis](https://www.niddk.nih.gov/health-information/diabetes/overview/tests-diagnosis) | Clinical diabetes diagnosis depends on appropriate testing and professional assessment. | No health measurements or disease diagnosis; link to authoritative information instead. |
| [TRIPOD+AI scope](https://www.tripod-statement.org/scope/) | Accurate reporting of model development, intended outcome and evaluation allows readers to judge the work. | Model card with training/test/shift split, algorithm details, outcome definition, reproducible seed and limitations. No TRIPOD compliance claim. |
| [FDA AI medical-device performance](https://www.fda.gov/medical-devices/medical-device-regulatory-science-research-programs-conducted-osel/evaluation-methods-artificial-intelligence-ai-enabled-medical-devices-performance-assessment-and) | Performance metrics should be suited to the intended context, and uncertainty matters. | Multiple metrics, threshold exploration, calibration and synthetic distribution shift; explicitly no medical device claims. |
| [scikit-learn evaluation](https://scikit-learn.org/stable/modules/model_evaluation.html) | Classification performance includes decision metrics and probability metrics. | Held-out confusion matrix, ROC AUC, Brier, log loss, and score calibration bins. |

These sources were checked for conceptual direction, not copied into a product or used to validate the synthetic outcome. Before any clinical product could be considered, domain experts would need to define intended use and lawful data collection, clinically meaningful reference labels, independent external evaluation and applicable approvals. Such work is outside this project.

## Product features
Simple navigation, explicit scope, local case presets, no sensitive data fields, transparent score/label distinction, selected-algorithm explanations, comparison, dataset shift, user-controlled threshold, export of fictional data, responsive light/dark UI. No third-party medical API. The free build runs in current browsers with a Go WebAssembly engine.
