# CMBS entity resolution — reproducible public SEC pilot

This project tests three ways to link the same reported commercial real estate property or named collateral complex across CMBS trusts: deterministic address/name rules, a hybrid with a local MiniLM sentence encoder, and selective local LLM adjudication. It is a **completed exploratory pilot with measured execution results**, not an independently validated publication benchmark.

## What is included

- **34 original public SEC EX-102 XML exhibits** from a comparable 17 January 2025 reporting period, archived with URLs, accession numbers, trust identifiers and SHA-256 checksums. The search response is also preserved.
- A parser for property records nested within mortgage assets. It preserves each filing, trust, asset number, original property fields and record path.
- A 421-pair provisional ("silver") evaluation set: 132 development pairs / 289 test pairs. All source records are retained; rows with insufficient basic identity fields are excluded from candidate retrieval.
- Geographic candidate blocking, conservative address rules, fuzzy scoring, a pinned sentence embedding model, a development-calibrated hybrid threshold and local LLM adjudication.
- Actual test predictions, per-pair scores, model output/reasons/token counts, errors, run summary and metrics, plus twelve automated tests.
- An ablation that removes the embeddings, and a check of the LLM's stated reasons against the records. Neither needs a model download.
- A blind reviewer queue and a script for creating separate reviewed labels without overwriting the pilot labels.

Model binaries are deliberately excluded from the repository because they total about 1.2 GB. Download scripts retrieve pinned Hugging Face revisions and record checksums. No employer or client data is included.

## Windows setup

Clone the repository and run the commands below from the project folder. The run script is written for PowerShell; the measured run itself was performed on a Linux CPU environment. Windows-specific installation and wall times may differ.

Install Python 3.12 (64-bit) if it is not already installed. From PowerShell:

```powershell
cd cmbs_entity_resolution
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip install --only-binary=llama-cpp-python --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu -r requirements-llm.txt
```

If a matching llama-cpp CPU wheel is unavailable on your machine, use the instructions at https://github.com/abetlen/llama-cpp-python for a compatible wheel or CMake/C++ build; the rules and embeddings can run independently without it.

The data files are already included. To repeat the original experiment without re-downloading SEC filings:

```powershell
.\.venv\Scripts\python.exe parse_data.py
.\.venv\Scripts\python.exe build_labels.py
.\.venv\Scripts\python.exe download_model.py
.\.venv\Scripts\python.exe download_llm.py
.\.venv\Scripts\python.exe benchmark.py
.\.venv\Scripts\python.exe ablation_no_embeddings.py
.\.venv\Scripts\python.exe check_llm_reasons.py
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Or run `powershell -ExecutionPolicy Bypass -File .\run.ps1` (process-local execution-policy override only). Use `-SkipLlm` to run only A and A+B. Downloading models requires internet access and roughly 1.2 GB free disk space, in addition to the Python environment. The local LLM needs sufficient RAM. No OpenAI or other paid API key is necessary.

To reconstruct the SEC collection, set your own SEC request contact information and run the download script. The script caches existing verified exhibits and uses a global interval of 1.2 seconds between request starts.

```powershell
$env:SEC_USER_AGENT = "My CMBS Research Project your-email@example.com"
.\.venv\Scripts\python.exe download_data.py
```

Use a real contact email in place of the placeholder for SEC fair-access requests. Do not add private credentials to this project.

## Results from the completed pilot

Read `PILOT_RESULTS.md` for the measured outcomes, actual misses, limitations and numerical summary. The model thresholds were calibrated only on the development split before test predictions were calculated. Test label counts, predictions and timing are stored in `results/run_summary.json`. The model manifests store the exact model revisions.

### Follow-up checks

To repeat only the two follow-up checks on the saved results, install `requirements.txt` and run:

```powershell
.\.venv\Scripts\python.exe ablation_no_embeddings.py
.\.venv\Scripts\python.exe check_llm_reasons.py
```

The ablation shows that most of the gain from A to A+B comes from the weighted text score, not from the embeddings alone. See "Follow-up checks" in `PILOT_RESULTS.md`.

## Review before publication

The silver pairs are generated from **concordant independent filing attributes**, including origination date, valuation date and amount, securitization area/unit count, year built and state. A positive fingerprint alone is not conclusive evidence of physical building identity. Negative selection also uses distinct addresses, location, loan and physical-size evidence. Some reported assets are named complexes with several addresses. This pilot therefore examines reported property or complex identity, not parcel/individual-building identity in every case. It is an intentionally enriched, nonrepresentative sample, so do not interpret its precision as market-wide precision.

The models only receive identity text and property type (not the non-geographic matching fingerprint inputs, such as loan origination, valuation, area or year built). Geography is used for candidate blocking. The test is split by grouped record identities to avoid known record leakage; this cannot eliminate unknown duplicate identities.

For independent verification:
1. Have a domain reviewer work from `data/review_queue_blind.csv`, ideally without access to provisional labels or predictions.
2. Fill `reviewer_label` with MATCH, NONMATCH, or REVIEW. Add reviewer name, evidence URL where relevant and evidence notes. Compare source exhibits and corroborate with independent prospectus or property evidence when needed. Do not force a label on ambiguities.
3. Save the CSV as UTF-8. Run:

```powershell
.\.venv\Scripts\python.exe apply_review.py
.\.venv\Scripts\python.exe benchmark.py --labels data/reviewed_labels.csv
```

4. Preserve the initial `results/` and model manifests as the pilot evidence; copy results to a new run-specific directory before re-running if you need to compare versions. For publication, select a fresh, independently reviewed holdout cohort and lock the pipeline, thresholds and uncertainty-routing policy before inspecting that holdout. Report exclusions, reviewer agreement and review workload separately; validate on a less artificially enriched sample.

The LLM response is constrained to structured JSON, but its explanations have not been independently verified. Never auto-merge financial collateral based solely on these outputs; source conflicts, cluster-level consistency, source lineage and reversible identity mappings are required.

## File map

| File | Purpose |
|---|---|
| download_data.py | SEC cohort discovery, rate limiting, archival and checksums |
| parse_data.py | SEC XML to property rows with source identifiers |
| build_labels.py | Reproducible provisional pair selection and blind review queue |
| download_model.py | Pin/download MiniLM tokenizer and ONNX model |
| download_llm.py | Pin/download Qwen2.5-1.5B-Instruct Q4_K_M GGUF |
| benchmark.py | Methods A/B/C, holdout evaluation, timings, detailed predictions and errors |
| ablation_no_embeddings.py | A+B scoring with the embedding term removed |
| check_llm_reasons.py | Compare LLM MATCH reasons with the name and address fields |
| apply_review.py | Convert independent reviewer labels to separate benchmark |
| run.ps1 | Windows setup and repeatable run helper |
| data/filings_manifest.csv | Exact source exhibits, date, byte counts and SHA-256 |
| data/properties.csv | Extracted property rows |
| data/silver_labels.csv | Provisional labels and development/test assignment |
| data/review_queue_blind.csv | Reviewer-ready pair records without provisional labels/results |
| results/metrics.csv | Measured aggregate metrics |
| results/test_predictions.csv | Full pair-level decisions, similarity scores and LLM output |
| results/errors.csv | False positives, false negatives and original SEC source URLs |
| results/run_summary.json | Dataset, threshold, blocking, latency and evaluation metadata |
| results/ablation_no_embeddings.csv | Ablation metrics for four address/name weightings |
| results/ablation_disagreements.csv | Test pairs the ablation and hybrid decide differently |
| results/llm_reason_check.csv | Field-by-field check of each LLM reason |
| results/tests.log | Unit-test evidence |
| PILOT_RESULTS.md | Human-readable report of measured outcomes |

## Sources and model references

- SEC EDGAR developer and fair-access information: https://www.sec.gov/about/developer-resources
- Archived filing search: https://efts.sec.gov/LATEST/search-index?forms=ABS-EE&startdt=2025-01-01&enddt=2025-01-31&q=CMBS
- SEC asset data file guidance: https://www.sec.gov/rules-regulations/staff-guidance/corporation-finance-interpretations/information-form-abs-ee-filings
- MiniLM model card: https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2 (pinned SHA in model manifest; attention-mask pooling and normalized cosine embeddings)
- Qwen quantized instruction model: https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF (pinned SHA in LLM manifest)
- llama-cpp-python: https://github.com/abetlen/llama-cpp-python

This is an exploratory reference implementation, not a production credit system.
