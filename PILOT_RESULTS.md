# Measured CMBS entity resolution pilot

**Status: actual completed model runs against provisional silver labels, not an independently hand-labeled gold-standard test.** All values reported here are measured.

## Data and evaluation

- 34 CMBS Form ABS-EE EX-102 filings with indexed reporting period ending 17 January 2025, retrieved from SEC EDGAR on 24 December 2026; source XML and checksums are included.
- 3,684 extracted property observations; 3,355 eligible for matching (329 lacked sufficient basic identity information).
- 421 provisional labeled cross-trust pairs: 105 positive and 316 negative pairs.
- Development set: 132 pairs (33 provisional positives, 99 provisional negatives).
- Test set: 289 pairs (72 provisional positives, 217 provisional negatives). The negative set includes 144 deliberately difficult local pairs, 72 additional local pairs and one same-name/different-state pair.
- The positive reference label requires concordant origination date, valuation date and amount, securitization size (area or unit count), year built and state. A single harder pair per corroborated property group is retained. Negative labels require distinct simple addresses and different origination/valuation, plus different state or material physical-size differences. Labels need independent domain validation.
- Matched fingerprint and exact-address groups remain in one split; no source record appears in both partitions. The hybrid threshold was selected on development data using F0.5 (precision-weighted) and frozen at 0.81. The LLM was called only for unresolved hybrid scores within 0.075 of that threshold.

## Candidate reduction

With 3,355 eligible observations, an exhaustive comparison would consider 5,626,335 unordered pairs. Of these, 5,428,591 cross-trust pairs are relevant to this task. Geographic blocking (same five-digit ZIP OR same city/state) produced **14,271 cross-trust candidate pairs**, a 99.737% reduction relative to all cross-trust pairs. Full-cohort blocking took approximately 0.0155 seconds on the measured host. The blocker retained 72/72 positive silver pairs in the test; this does not establish its recall for undocumented duplicate properties outside the sampled pairs.

## Experimental results

All methods evaluated the same 289 held-out pairs. TP = true positive; FP = false positive; FN = false negative; TN = true negative relative to the provisional labels.

| Method | TP | FP | FN | TN | Precision | Recall | F1 | Measured elapsed time | External API cost |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A — Rules | 55 | 0 | 17 | 217 | 100.00% | 76.39% | 86.61% | 0.0028 s | $0.00 |
| A+B — Rules + MiniLM | 67 | 0 | 5 | 217 | 100.00% | 93.06% | 96.40% | 0.5217 s | $0.00 |
| A+B+C — Selective local LLM | 69 | 0 | 3 | 217 | 100.00% | 95.83% | 97.87% | 49.8790 s | $0.00 |

Run on Linux/x86-64, Python 3.12.16, 9 available CPU cores (models configured for up to 6 threads), ONNX Runtime CPU MiniLM, and local Qwen2.5-1.5B-Instruct Q4_K_M using llama-cpp-python. Stage timings are cumulative **warm-stage times on the labeled test pairs**, not full-corpus processing times. Filing retrieval, XML parsing, label generation, and development evaluation are excluded; embedding and LLM model initialization took about 0.205 s and 0.915 s, respectively, and are separate. Model downloads are also excluded. All models were run locally, so there were no per-request API fees; compute, download, and labor are not free.

The embedding step encoded 246 distinct observations across 223 unresolved test pairs. It recovered 12 additional provisional true matches at no observed additional false positives. The LLM saw 14 of 289 test pairs (4.84%), including 10 provisional positive and 4 provisional negative pairs, with 3,483 input tokens and 545 output tokens in total. It generated 9 MATCH and 5 NONMATCH decisions (no abstentions). It recovered three additional provisional matches and reversed one previously accepted provisional match, for a net gain of two. Recall increased by 2.78 percentage points over A+B. LLM generation alone took 49.36 s, or about 3.53 s per adjudication.

## Follow-up checks

Both checks reuse the saved pairs and predictions. No model was rerun.

**Ablation without embeddings.** The same unresolved pairs were scored on address and name similarity only, with the cutoff chosen on the development pairs by the same F0.5 rule.

| Method | Cutoff | TP | FP | FN | Precision | Recall |
|---|---:|---:|---:|---:|---:|---:|
| A — Rules | — | 55 | 0 | 17 | 100.00% | 76.39% |
| Text score, hybrid weights without embeddings (0.55 / 0.15) | 0.75 | 69 | 2 | 3 | 97.18% | 95.83% |
| A+B — Rules + MiniLM | 0.81 | 67 | 0 | 5 | 100.00% | 93.06% |

Other address/name weights gave: 0.70 / 0.30, 69 TP and 1 FP; 0.50 / 0.50, 65 TP and 1 FP; address only, 61 TP and 0 FP.

Most of the gain over rules therefore comes from combining address and name similarity in a tuned score. The embedding term rejected both false matches, which were pairs of numbered Manhattan streets (132 West 36th / 2 West 46th; 29 West 27th / 27 East 7th). It also rejected two provisional matches that the text score accepted (AM Castle; US Border Patrol / GSA). The methods differ on only four of 289 pairs, too few to say which is better in general.

**LLM reasons.** All nine MATCH reasons say the two records have the same name and address. After the pipeline's own normalization, every one of those claims is contradicted by at least one field: names differ in four pairs and addresses in six, with one pair differing in both. Some differences are only formatting. The decisions agree with the provisional labels, but the reasons should not be used as evidence.

**Interpretation:** On this pilot, a tuned address-and-name score provides most of the additional recall over rules. Embeddings trade a little recall for fewer false matches in this sample. Selective LLM adjudication improves recall incrementally, but costs approximately 49 additional seconds for 14 calls on this CPU. The LLM is useful for ambiguous aliases and secondary addresses, but is not a replacement for careful verification. A 100% observed precision on an intentionally constructed, finite silver sample must not be interpreted as zero operational false-merge risk or guaranteed production precision.

## Six measured error or decision-change examples

The following are real extracted SEC property descriptions. "Correct/incorrect" here means relative to the provisional labels, not independently established gold truth. Each source is linked in the review queue and predictions/error CSVs.

| Reported property | Distinct descriptions | Observed outcome |
|---|---|---|
| Sugar Land Town Square | 15958 City Walk vs 2150 Town Square Place, Sugar Land, TX | Missed by all methods. Same name but different reported addresses; hybrid score 0.656 fell below the uncertainty band. |
| Forsythia | 1475–1540 Bunchline & 7821–7855 Talon Ct vs 1481 Bunch Line Drive, Westerville, OH | Missed by all methods; score 0.683 fell below the uncertainty band. Multi-address complex and a single-address description need independent corroboration. |
| Houma Crossing | Multi-address Martin Luther King Jr. Boulevard descriptions; ZIP 70001 vs 70360 | A+B accepted; LLM changed it to NONMATCH because addresses differed. Potential LLM over-rejection of a truncated address list and mismatched ZIP. |
| VersaFlex | 686 S Adams Street vs 686 South Adams Street 33 Shawnee Avenue, Kansas City, KS | A+B rejected; LLM MATCH. The second record adds another address, but its explanation overstates literal address equality. |
| AM Castle | AM Castle - Wichita vs GNL Industrial Portfolio - (AM Castle - Wichita); Hydraulic Street vs Hydraulic Avenue | A+B rejected; LLM MATCH. Similar collateral name with portfolio prefix and different street suffix; independent reviewer must check. |
| US Border Patrol / U.S. General Services Administration | Same 312 Highway 11 East, International Falls, MN; different property names | A+B rejected; LLM MATCH, supported by matching location, but its explanation incorrectly says names agree. This is a reason-validation failure, even though its decision agrees with the provisional label. |

### Source identifiers for the cases

- Sugar Land Town Square: BBCMS 2023-5C23 (#5) [EX-102](https://www.sec.gov/Archives/edgar/data/1998392/000188852425001205/exh_102.xml) and BBCMS 2024-C24 (#19-A-1-2) [EX-102](https://www.sec.gov/Archives/edgar/data/2006370/000188852425001239/exh_102.xml).
- Houma Crossing: BBCMS 2023-C22 (#1) [EX-102](https://www.sec.gov/Archives/edgar/data/1994342/000188852425001235/exh_102.xml) and BBCMS 2024-C24 (#4-A-10) [EX-102](https://www.sec.gov/Archives/edgar/data/2006370/000188852425001239/exh_102.xml).
- VersaFlex and AM Castle: BBCMS 2024-5C29 (#22A-15, different property nodes within the same asset) [EX-102](https://www.sec.gov/Archives/edgar/data/2034721/000188852425001312/exh_102.xml) and BMO 2024-5C5 (#19, different property nodes) [EX-102](https://www.sec.gov/Archives/edgar/data/2027304/000188852425001358/exh_102.xml).
- US Border Patrol / U.S. GSA and Forsythia: CSAIL 2017-CX10 (#2 and #12) [EX-102](https://www.sec.gov/Archives/edgar/data/1720474/000188852425001448/exh_102.xml) and CSAIL 2018-CX11 (#1 and #35) [EX-102](https://www.sec.gov/Archives/edgar/data/1732963/000188852425001462/exh_102.xml).

## Publication caveats

This pilot uses public source observations, not synthetic records, and the algorithms were actually executed. However, it is not an independently hand-labeled benchmark: only a specific January 2025 cohort was selected, corroborating attributes produce proxy labels, many positive pairs are obvious repeated collateral, hard negatives were algorithmically selected, and some properties are multi-building complexes. This may inflate precision and impair generalization. The LLM is a small quantized local model; it is not representative of all commercial LLMs. The same experiment with a paid model would have a different latency/cost profile. Explanations can be wrong even when decisions agree with silver labels.

Before a strong claim of accuracy is submitted, obtain independent labels (preferably a fresh locked holdout), confirm the intended entity granularity, document errors and abstentions, evaluate a representative sample, retain source provenance, and compare the incremental benefit with actual operational review cost.

## Reproducibility evidence

See `data/filings_manifest.csv`, `data/model/model_manifest.json`, `data/model/llm_manifest.json`, `results/development_thresholds.csv`, `results/test_predictions.csv`, `results/errors.csv`, `results/metrics.csv`, `results/ablation_no_embeddings.csv`, `results/ablation_disagreements.csv`, `results/llm_reason_check.csv`, `results/run_summary.json`, `results/benchmark.log` and `results/tests.log`. Twelve automated tests passed, including recomputation of the stored metrics and of the ablation from pair-level decisions. The follow-up checks and the latest test log were run on 24 December 2026 with Python 3.13, NumPy 2.5.5 and RapidFuzz 4.0.1; the original benchmark run used Python 3.12.16.
