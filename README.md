# Health AI Testing Lab v1.0

[Release and authorship record](RELEASE.md) · [Live release record](https://vaibhavlande54.github.io/health-ai-testing-lab/release.html) · [Citation](CITATION.cff)

**Created by Vaibhav Lande. Educational release. Licensed GPL v3.**

[Open the live lab](https://vaibhavlande54.github.io/health-ai-testing-lab/) · [Model card](MODEL-CARD.md) · [Research](RESEARCH.md) Real machine learning, implemented with Python for training and Go for model inference and evaluation. No patient data or clinical diagnosis.

Health AI Testing Lab enables learners to compare two trained classifiers in three fictional health research contexts and audit model behavior. The model scores a generated binary label, not a person's disease probability. Its artificial, unitless 0–100 inputs are not equivalent to patient measurements. Never enter patient measurements or use it for health decisions.

## How to use

1. Open the website and select a simulated context (metabolic, cardiovascular or respiratory).
2. Select one of four generated examples. Choose Logistic Regression or Random Forest, and run the model.
3. Change fictional signals to explore a hypothetical case. The original reference label is hidden for altered cases.
4. Switch from the held-out set to the simulated shifted challenge and vary the decision threshold. Inspect confusion matrix, calibration, accuracy, precision, recall, specificity, F1, AUC and Brier loss.
5. Download the generated dataset, experiment report or evaluation metrics.

Example: select Metabolic pattern, Case 02, Logistic Regression, and switch threshold from 0.50 to 0.70. Compare false positives and false negatives. These errors are against fictional labels, not medical outcomes.

## Source and technologies

- Python 3 and scikit-learn train 6 actual classifiers on reproducible synthetic data. Logistic regression and a forest of 32 shallow trees per scenario.
- Go implements inference, forest traversal, confusion counts, threshold metrics, AUC with tie-aware rank sums, Brier loss, and 10-bin calibration. It is compiled into WebAssembly and executes in the browser. Go native tests and Python-to-Go parity checks are provided.
- HTML/CSS/JavaScript present the controls, model explanations and downloadable reports. JS only renders and invokes the Go core; it is not the prediction engine.
- The model bundle contains learned parameters, invented scenarios and held-out model outputs. There is no personal data, API key, remote model, account requirement or external inference.
- The Go runtime's permissive notices appear in GO-RUNTIME-LICENSE and dist/GO-RUNTIME-LICENSE.txt.
- User interface defaults to dark theme; only theme preference persists locally. In-browser downloads are generated locally.

## Run locally

Prebuilt static files are included. Serve from the project root:
```sh
python -m http.server 8080 --directory dist
```
Open http://localhost:8080. A modern browser with WebAssembly and native gzip decompression is required. The bundled compressed Go module reduces download size.

Retrain:
```sh
python -m pip install -r requirements.txt
python ml/train.py
```
Training CSVs are automatically generated under ml/ and the portable model and parity samples are regenerated.

Build/test Go with a regular Go toolchain (tested on Go 1.27.5):
```sh
cd goengine
go test ./...
GOOS=js GOARCH=wasm go build -buildvcs=false -trimpath -ldflags="-s -w" -o ../dist/engine.wasm ./cmd/web
gzip -n -9 -f ../dist/engine.wasm
cp "$(go env GOROOT)/lib/wasm/wasm_exec.js" ../dist/
cd ..
node --test tests/wasm.test.mjs
```

## Scope and safety
Educational simulation only. There is no clinical dataset, patient input, medical risk assessment, screening, diagnosis, prognosis, treatment recommendation, clinical accuracy or regulatory clearance. Do not substitute for a qualified healthcare professional.

See MODEL-CARD.md, RESEARCH.md and tests for intended use, evaluation and sources. GPL-3.0-only for original project code. Third-party Go notices are preserved.
