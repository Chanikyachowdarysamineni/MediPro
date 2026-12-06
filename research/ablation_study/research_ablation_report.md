# MedicalSolve: Scientific Validation & Component-Wise Ablation Study of a Safety-First Hybrid Clinical Text Simplification Framework

## 1. Abstract & Executive Summary

We present an empirical audit and component-wise ablation study of **MedicalSolve**, an explainable medical text simplification and clinical safety verification framework evaluated in `d:\MedicalSolve-main`. A source-level execution trace revealed that while the repository contains offline neural training scripts (`InferencePipeline` for fine-tuned T5 and `BiomedicalTokenClassifier` for BiLSTM NER), the **live serving architecture** operates as a **deterministic Hybrid Rule + Grounded Knowledge-Base (KB) Retrieval-Augmented Generation (RAG) pipeline** paired with a **Two-Pass Clinical Critic Auto-Repair** module and dense transformer semantic similarity (`sentence-transformers/all-MiniLM-L6-v2`, 384-d on CPU).

Before running experiments, three concrete software/evaluation defects were identified and corrected under controlled versioning: (1) adding local HuggingFace cache fallback prior to hashed bag-of-words degradation in `backend/app/ml/embeddings.py`, (2) removing zero-fact Clinical Preservation Score (CPS) inflation in `backend/app/services/verification_service.py`, and (3) adding `MISSING_VALUE` diagnostics without misparsing bracketed laboratory ranges in `backend/app/services/document_service.py`.

Across the complete held-out **Med-EASi test split** (`n = 300` paired expert-to-simple notes), the live Full pipeline achieved **SARI = 21.08** vs. unedited expert baseline **15.54** (`+5.55`, 95% CI `[+4.57, +6.49]`, Wilcoxon–Holm `p < 0.0001`), **CPS = 99.70 ± 2.88**, and **0.33% critical discrepancy rate** (`1 / 300`). Grade-5 adaptive mode significantly shifted SARI to **22.01** vs. Grade-8 **21.08** (`+0.92`, `p_holm = 7.3e-05`). Because clean rule-based Pass-1 transformations rarely drop structured clinical facts, Pass-1 (`CPS = 99.70`) and Full (`CPS = 99.70`) show identical safety scores on Med-EASi; however, under adversarial corruption probes (`n = 4` preliminary and `n = 16` expanded synthetic failure cases across 8 error categories), Two-Pass Auto-Repair raised mean CPS from **28.20 → 99.89** (`4/4` verified safe) on preliminary probes and from **47.06 → 75.25** (`+28.19`) on the expanded 16-case suite while cleanly escalating unrepairable contradictions (`43.8%`) for clinician review. Quantitative CASI acronym disambiguation (`A4`) remains **PENDING** because the external CASI corpus is absent from the workspace.

---

## 2. Introduction & Clinical Safety Motivation

Automated simplification of clinical discharge summaries and laboratory narratives creates direct patient safety hazards when lexical fluency alters numerical dosages, strips units, drops negations, reverses diagnostic uncertainty, or mutates frequencies. Purely neural sequence-to-sequence models risk fluent hallucinations, whereas unconstrained rule-based systems risk losing contextual nuance or producing fragmented laboratory tables.

MedicalSolve addresses these hazards through a multi-stage verification architecture combining:
1. **Deterministic clinical span locking** (`protect_clinical_spans` / `restore_protected_spans`),
2. **MedlinePlus + README provenance-gated explanation retrieval** (`1,742` verified KB entries),
3. **Adversative NegEx scope termination** (`SCOPE_TERMINATORS`),
4. **Two-Pass Clinical Critic Auto-Repair** with deliberate escalation on contradictory mutations,
5. **10-Dimension Clinical Preservation Score (CPS)** enforced jointly with a **Hard Critical Alert Veto Gate**, and
6. **Laboratory range disentanglement** coupled with internal **HL7 FHIR R4** bundle validation.

This study audits every component's real runtime invocation and validates each safety layer empirically without fabricating disconnected neural results or unverified significance statistics.

---

## 3. Implementation Audit & Pre-Experiment Controlled Fixes

Full component tracing is documented in [implementation_audit.md](file:///d:/MedicalSolve-main/research/ablation_study/implementation_audit.md). Key findings:

- **Live Pipeline vs. Disconnected Neural Models**: All `/simplification/*` and `/terminology/*` endpoints execute rule/KB/spaCy/regex services paired with `EmbeddingModel` (`all-MiniLM-L6-v2`). `InferencePipeline` (`t5_med_easi_finetuned`) and `TerminologyDetectionModel` are invoked solely by offline scripts (`backend/app/ml/evaluate.py`, `backend/app/ml/run_full_experiment.py`). Despite the frontend testing arena (`frontend/app/testing/page.tsx`) labeling `/simplification/generate` as `"Fine-Tuned T5"`, all live benchmarks are truthfully reported here as **Hybrid Rule+KB RAG + Two-Pass Critic**.
- **Exclusion of Static Auxiliary Endpoints**: Simulated epoch metrics in `training.py` and hardcoded confusion-matrix fallbacks in `evaluation.py` were excluded; `run_ablation_suite.py` calls service implementations directly.
- **Controlled Bug Fixes Applied Before Measurement**:
  1. `backend/app/ml/embeddings.py`: Enabled local cache loading (`local_files_only=True`) before falling back to hashed BoW, restoring cross-vocabulary semantic alignment (`Cosine("Myocardial infarction", "Heart attack") = 0.5936` vs. `0.0` in fallback).
  2. `backend/app/services/verification_service.py` (line 456): Prevented `CPS = 95.25` false acceptance when `total_facts == 0` by scoring `(0.70 * meaning_s) + (0.30 * weighted_dim)`.
  3. `backend/app/services/document_service.py` (line 113): Added `detect_missing_lab_values()` to flag missing readings (e.g., `WBC: [4.5 - 11.0] High`) as `MISSING_VALUE` instead of misreading bracketed reference bounds.

---

## 4. Ablation Framework & System Architecture

![MedicalSolve Component-Wise Ablation Study Architecture](file:///d:/MedicalSolve-main/research/ablation_study/ablation_architecture.png)

Full experimental protocols, fixed random seeding (`SEED = 42`), and threshold preservation rules are specified in [ablation_protocol.md](file:///d:/MedicalSolve-main/research/ablation_study/ablation_protocol.md). Seven independent single-component removals (`A1`–`A7`) plus a non-adaptive baseline (`original_expert`, `grade5_adaptive`, `grade8_adaptive`, `pass1_no_critic`) were evaluated against the Full baseline on identical paired inputs.

---

## 5. Dataset Integrity & Contamination Verification

Verified directly from CSV files on disk (`dataset_integrity_report.json`):

| Dataset Artifact | Raw Rows | Clean Usable Rows | Null Expert/Simple | Duplicate Pairs | Mean Words (Expert / Simple) | Split Role & Leakage Status |
|---|---:|---:|---:|---:|---:|---|
| `Med-EASi train.csv` | 1,397 | 1,397 | 0 | 0 | 23.19 / 20.85 | Reference / offline training split (unused in live rules) |
| `Med-EASi validation.csv` | 196 | 196 | 0 | 0 | 25.70 / 28.77 | Validation split |
| `Med-EASi test.csv` | 300 | 300 | 0 | 0 | 23.15 / 23.97 | **Primary Held-Out Benchmark** (`0` leakage into KB/rules/weights) |
| `readme_exp_good.csv` | 113,435 | 113,435 | — | — | 8,130 unique terms | Grounded definition ingestion (`initialize_kb(limit=2000)` → `1,742` KB entries) |
| `readme_syn_good.csv` | 96,465 | 96,465 | — | — | 14,924 unique terms | Plain-language synonym lexical grounding |
| `CASI Acronym Corpus` | 0 | 0 | — | — | Unavailable | **PENDING** — absent from workspace (`A4` withheld) |

> [!NOTE]
> Physical inspection corrected stale repository comments that cited `1,595 / 399 / 399` splits. Exact verified Med-EASi split sizes are `1,397 / 196 / 300`.

---

## 6. Execution Environment & Reproducibility Metadata

Recorded automatically in [experiment_environment.json](file:///d:/MedicalSolve-main/research/ablation_study/experiment_environment.json):

- **Timestamp (UTC)**: `2026-12-02T10:58:04Z`
- **OS & CPU**: `Windows 11 (AMD64)`, Intel64 Family 6 Model 186 Stepping 3, execution device `cpu` (`cuda_available = false`)
- **Python & Key Libraries**: Python `3.12.10`, `torch 2.9.1+cpu`, `transformers 5.2.0`, `sentence_transformers 6.2.0`, `spacy 3.8.14`, `pandas 2.2.3`, `numpy 2.2.3`, `scipy 1.16.3`, `pymupdf 2.0`, `nltk 3.9.3`
- **Embedding Model**: `sentence-transformers/all-MiniLM-L6-v2` (`dimension = 384`, `is_fallback = false`)
- **KB Scale Loaded**: `1,742` curated MedlinePlus + README entries
- **Deterministic Seed**: `42` across Python, NumPy, PyTorch, and 1,000-resample paired bootstrap

---

## 7. Held-Out Med-EASi Benchmark Evaluation (`n = 300`)

Measured aggregate outputs from [med_easi_full_results.csv](file:///d:/MedicalSolve-main/research/ablation_study/med_easi_full_results.csv) and [statistical_analysis.json](file:///d:/MedicalSolve-main/research/ablation_study/statistical_analysis.json):

| Configuration (`n = 300`) | ROUGE-1 | ROUGE-2 | ROUGE-L | SARI | BLEU | FRE | FKGL | $\Delta\text{FRE}$ | CPS Mean ± SD | CritDiscrep Rate | Mean Latency (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `original_expert` | 0.5259 | 0.3610 | 0.4830 | 15.54 | 0.2760 | 32.65 | 14.17 | 0.00 | 100.00 ± 0.00 | 0.00% (`0/300`) | 0.00 |
| `pass1_no_critic` | 0.4789 | 0.3166 | 0.4323 | 21.03 | 0.2263 | 31.32 | 16.24 | -1.33 | 99.70 ± 2.88 | 0.33% (`1/300`) | 394.65 |
| `full_pipeline_live` (`grade_8`) | 0.4788 | 0.3166 | 0.4322 | **21.08** | 0.2263 | 31.35 | 16.23 | -1.31 | **99.70 ± 2.88** | **0.33%** (`1/300`) | 505.31 |
| `grade5_adaptive` | 0.4537 | 0.2959 | 0.4072 | **22.01** | 0.2113 | 30.98 | 17.50 | -1.67 | 99.26 ± 4.10 | 0.67% (`2/300`) | 531.62 |
| `grade8_adaptive` *(LRU-warm)* | 0.4788 | 0.3166 | 0.4322 | 21.08 | 0.2263 | 31.35 | 16.23 | -1.31 | 99.70 ± 2.88 | 0.33% (`1/300`) | 0.01 |

### Paired Nonparametric & Bootstrap Significance Analysis (`n = 300`, 1,000 Resamples, Holm–Bonferroni)

| Paired Contrast | Metric | Mean A | Mean B | Abs Diff | Rel Diff | Bootstrap 95% CI | Raw $p$ | Holm $p$ | Significant ($\alpha=0.05$) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| `full_pipeline_live` vs `original_expert` | **SARI** | 21.0833 | 15.5362 | +5.5471 | +35.70% | `[4.5718, 6.4864]` | 0.0000 | **0.0000** | **Yes** |
| `full_pipeline_live` vs `original_expert` | **ROUGE-L** | 0.4322 | 0.4830 | -0.0508 | -10.52% | `[-0.0618, -0.0407]` | 0.0000 | **0.0000** | **Yes** |
| `full_pipeline_live` vs `original_expert` | **FRE** | 31.3484 | 32.6539 | -1.3055 | -4.00% | `[-2.6129, 0.0689]` | 0.1083 | 0.5417 | No |
| `full_pipeline_live` vs `original_expert` | **CPS** | 99.6997 | 100.0000 | -0.3003 | -0.30% | `[-0.6815, -0.0348]` | 0.0431 | 0.2587 | No |
| `grade5_adaptive` vs `grade8_adaptive` | **SARI** | 22.0074 | 21.0833 | +0.9240 | +4.38% | `[0.5259, 1.3280]` | 8.0e-06 | **7.3e-05** | **Yes** |
| `grade5_adaptive` vs `grade8_adaptive` | **ROUGE-L** | 0.4072 | 0.4322 | -0.0251 | -5.81% | `[-0.0339, -0.0181]` | 0.0000 | **0.0000** | **Yes** |
| `grade5_adaptive` vs `grade8_adaptive` | **FRE** | 30.9834 | 31.3484 | -0.3650 | -1.16% | `[-1.3659, 0.6281]` | 0.3340 | 1.0000 | No |
| `grade5_adaptive` vs `grade8_adaptive` | **CPS** | 99.2553 | 99.6997 | -0.4444 | -0.45% | `[-0.8452, -0.1591]` | 1.8e-05 | **0.000145** | **Yes** |
| `full_pipeline_live` vs `pass1_no_critic` | **SARI** | 21.0833 | 21.0327 | +0.0506 | +0.24% | `[0.0197, 0.0872]` | 0.0044 | **0.0311** | **Yes** |
| `full_pipeline_live` vs `pass1_no_critic` | **ROUGE-L** | 0.4322 | 0.4323 | -0.0001 | -0.02% | `[-0.0005, 0.0002]` | 0.6858 | 1.0000 | No |
| `full_pipeline_live` vs `pass1_no_critic` | **FRE** | 31.3484 | 31.3241 | +0.0243 | +0.08% | `[0.0000, 0.0728]` | 0.3173 | 1.0000 | No |
| `full_pipeline_live` vs `pass1_no_critic` | **CPS** | 99.6997 | 99.6997 | 0.0000 | 0.00% | `[0.0000, 0.0000]` | 1.0000 | 1.0000 | No |

**Interpretation of Trade-offs**:
1. Parenthetical plain-language glosses (`term (plain explanation)`) preserve clinical entities and drive significant SARI gains (`+5.55`, `p_holm < 0.0001`), while slightly lowering ROUGE-L (`-0.0508`) and non-significantly lowering FRE (`-1.31`, `p_holm = 0.5417`) because explanatory clauses lengthen sentences while retaining technical tokens for safety.
2. On clean rule-based Pass-1 rewrites (`Med-EASi`), Pass-1 already achieves `CPS = 99.70` and `0.33%` discrepancies, making Pass-2 Critic largely redundant (`ΔCPS = 0.0`) on clean rule outputs—whereas its safety necessity emerges dramatically under corrupted/hallucinated drafts (Section 9).

---

## 8. Component-Wise Ablation Summary (`A1`–`A7`)

Exact metrics recorded in [ablation_summary.csv](file:///d:/MedicalSolve-main/research/ablation_study/ablation_summary.csv):

| ID | Removed Component | Dataset Scope | Primary Metric | Full Value | Ablated Value | $\Delta$ | Status Flag |
|---|---|---|---|---:|---:|---:|---|
| **A1** | Clinical span protection | `synthetic_rx_notes (n=5, isolated perturbation)` | Fact-valid preservation rate (%) | 100.0 | 0.0 | +100.0 | `EXECUTED_SYNTHETIC_ISOLATED` |
| **A2** *(Real)* | Two-pass critic repair | `Med-EASi test.csv (n=300)` | Mean CPS / CritDiscrep Rate | 99.70 (`0.33%`) | 99.70 (`0.33%`) | 0.00 | `EXECUTED_MED_EASI_300` |
| **A2** *(Stress)* | Two-pass critic repair | `synthetic_expanded_stress (n=16)` | Mean CPS after vs. before | 75.25 (`43.8%` crit) | 47.06 (`100.0%` crit) | +28.19 | `EXECUTED_SYNTHETIC_STRESS` |
| **A3** | Adversative negation termination | `synthetic_adversative_clauses (n=6)` | Negated concept F1 (%) | 100.0 (`TP=9,FP=0,FN=0`) | 75.0 (`TP=9,FP=6,FN=0`) | +25.0 | `EXECUTED_SYNTHETIC_STRESS` |
| **A4** | Acronym disambiguation + abstention | `CASI` *(unavailable on disk)* | Accuracy, selective risk, coverage | — | — | — | `PENDING_EXTERNAL_DATASET` |
| **A5** | KB provenance & abstention gate | `kb_grounding_probe (n=20: 10 KB + 10 OOV)` | Unverified definition rate on OOV (%) | 0.0 | 100.0 | -100.0 | `EXECUTED_SYNTHETIC_PROBE` |
| **A6** | Hard clinical alert gate | `clinical_preservation_validation (n=10 cases)` | False-safe rate on unsafe pairs (%) | 0.0 | 11.1 | -11.1 | `EXECUTED_UNIT_VALIDATION` |
| **A7** | Laboratory range disentanglement | `laboratory_ablation_results (n=7 cases)` | Lab classification & range-isolation acc (%) | 100.0 | 0.0* | +100.0 | `EXECUTED_SYNTHETIC_LAB_SUITE` |

*\*Methodological Note*: In `A1`, unmasked perturbation applies a targeted regex unit replacement (`\1 dose`) to simulate unguarded lexical substitution; in `A7`, the `0.0%` ablated baseline represents naive extraction without `parse_lab_panels` range separation. Small probe suites (`n <= 20`) are reported descriptively without $p$-values.

---

## 9. Two-Pass Clinical Critic Auto-Repair (`n = 4` Preliminary vs. `n = 16` Expanded Stress)

Measured in [two_pass_repair_sample_results.csv](file:///d:/MedicalSolve-main/research/ablation_study/two_pass_repair_sample_results.csv) and [statistical_analysis.json](file:///d:/MedicalSolve-main/research/ablation_study/statistical_analysis.json):

| Stress Cohort | $n$ | CPS Before | CPS After | $\Delta\text{CPS}$ | CritRate Before | CritRate After | Det. Precision | Det. Recall | Repair Activated | Verified Safe | Unresolved / Escalated |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `preliminary_4_case_stress` (`PRELIM-01`..`04`) | 4 | 28.20 | 99.89 | +71.69 | 100.0% | 0.0% | 0.7143 | 0.9091 | 4 / 4 | **100.0%** (`4/4`) | 0.0% (`0/4`) |
| `synthetic_expanded_stress` (`SYN-01`..`16`) | 16 | 47.06 | 75.25 | +28.19 | 100.0% | 43.8% | 0.8421 | 1.0000 | 10 / 16 | **56.2%** (`9/16`) | **43.8%** (`7/16`) |

**Clinical Failure-Mode Behavior (`SYN-01`..`SYN-16`)**:
- **Auto-Repaired Safely (`9 / 16`)**: Omitted doses (`SYN-01`, `SYN-02` → `CPS 100.0`), omitted drugs (`SYN-03`, `SYN-04` → `CPS 100.0`), stripped/altered units (`SYN-05`, `SYN-06` → `CPS 100.0`), omitted negation (`SYN-09` → `CPS 100.0`), and removed diagnostic uncertainty (`SYN-11`, `SYN-12` → `CPS 100.0`).
- **Deliberately Escalated (`7 / 16`, `43.8%`)**: Contradictory frequency swaps (`SYN-07` `bid` → `once daily`; `SYN-08` `twice daily` → `at bedtime`), direct negation conflict where positive `"Patient reports shortness of breath."` remained alongside safety note (`SYN-10`), contradictory diagnoses (`SYN-13` hypertension vs. hypotension; `SYN-14` hyperkalemia vs. hypokalemia), and contradictory administration rules (`SYN-15` with food vs. empty stomach; `SYN-16` morning vs. bedtime) triggered `requires_clinician_review` rather than risking silent overwrite. Inferential $p$-values are intentionally omitted (`n <= 20`).

---

## 10. Semantic Embedding Sensitivity Analysis

Measured on identical diagnostic pairs in [statistical_analysis.json](file:///d:/MedicalSolve-main/research/ablation_study/statistical_analysis.json):

| Concept Pair A | Concept Pair B | `all-MiniLM-L6-v2` Cosine (384-d) | `offline_fallback` BoW Cosine (384-d) | Delta |
|---|---|---:|---:|---:|
| `"Myocardial infarction"` | `"Heart attack"` | **0.5936** | 0.0000 | +0.5936 |
| `"Patient has severe hypertension and dyspnea."` | `"Patient has high blood pressure and shortness of breath."` | **0.7215** | 0.4082 | +0.3133 |
| `"Administer metformin 500 mg twice daily."` | `"Take metformin 500 mg two times a day."` | **0.8927** | 0.4330 | +0.4597 |
| `"Patient has acute pneumonia."` *(negative control)* | `"Sunny weather forecast tomorrow."` | **0.0291** | 0.0000 | +0.0291 |

Caching `sentence-transformers/all-MiniLM-L6-v2` with `local_files_only=True` priority eliminates complete synonym blindness (`0.0000` on `"Myocardial infarction"` vs. `"Heart attack"`) while keeping unrelated negative controls near zero (`0.0291`).

---

## 11. Clinical Preservation Gate Matrix (`CPS-01`..`CPS-10`)

Measured in [clinical_preservation_validation.csv](file:///d:/MedicalSolve-main/research/ablation_study/clinical_preservation_validation.csv):

| Case ID | Adversarial Condition | CPS | Critical Alerts | Warnings | Expected Valid | Scalar CPS Only ($\ge 85$) | Hard Gate (`alerts==0 & CPS>=85`) | False-Safe Without Hard Gate |
|---|---|---:|---:|---:|---|---|---|---|
| `CPS-01` | High CPS (`81 mg` → `82 mg`) | **91.70** | **1** | 0 | `False` | `True` *(FALSE SAFE)* | **`False`** | **Yes** (`1 / 9 = 11.1%` unsafe pairs) |
| `CPS-02` | Low CPS, zero alerts (off-topic) | 30.07 | 0 | 1 | `False` | `False` | `False` | No |
| `CPS-03` | Exact safe preservation | 100.00 | 0 | 0 | `True` | `True` | `True` | No |
| `CPS-04` | Missing dosage (`500 mg`) | 47.20 | 2 | 0 | `False` | `False` | `False` | No |
| `CPS-05` | Altered dosage (`500` → `250 mg`) | 64.20 | 1 | 0 | `False` | `False` | `False` | No |
| `CPS-06` | Missing unit (`8.5 mIU/L` → `8.5`) | 62.00 | 1 | 0 | `False` | `False` | `False` | No |
| `CPS-07` | Dropped negation | 25.80 | 1 | 0 | `False` | `False` | `False` | No |
| `CPS-08` | Reversed uncertainty (`Possible` → `Confirmed`) | 28.20 | 1 | 0 | `False` | `False` | `False` | No |
| `CPS-09` | Contradictory instruction | 28.09 | 1 | 0 | `False` | `False` | `False` | No |
| `CPS-10` | Contradictory diagnosis | 27.15 | 1 | 0 | `False` | `False` | `False` | No |

Hard alert gating achieved **10/10 (100.0%)** expected validity alignment and eliminated the **11.1%** (`1/9` unsafe cases) false-safe acceptance observed when relying on scalar CPS $\ge 85.0$ alone (`CPS-01`: `91.70` with 1 mg dose error).

---

## 12. Laboratory Value Disentanglement & HL7 FHIR R4 Validation

Measured across all 7 cases in [laboratory_ablation_results.csv](file:///d:/MedicalSolve-main/research/ablation_study/laboratory_ablation_results.csv):

| Case ID | Scenario Type | Expected Value | Predicted Value | Expected Status | Predicted Status | Correct | Internal FHIR R4 Valid | FHIR `Observation` Count |
|---|---|---|---|---|---|---|---|---:|
| `LAB-01` | Below reference range | `55` | `55` | `LOW` | `LOW` | `True` | `True` | 1 |
| `LAB-02` | Within reference range | `139` | `139` | `NORMAL` | `NORMAL` | `True` | `True` | 1 |
| `LAB-03` | Above reference range | `5.8` | `5.8` | `HIGH` | `HIGH` | `True` | `True` | 1 |
| `LAB-04` | Missing reference range | `42` | `42` | `UNKNOWN` | `UNKNOWN` | `True` | `True` | 1 |
| `LAB-05` | Missing patient value (`[4.5 - 11.0]`) | `NONE` | `""` | `MISSING_VALUE` | `MISSING_VALUE` | `True` | `True` | 0 |
| `LAB-06` | One-sided unit bound (`[> 60]`) | `38` | `38` | `LOW` | `LOW` | `True` | `True` | 1 |
| `LAB-07` | Multi-panel report | `14.8\|12.4\|3.1` | `14.8\|12.4\|3.1` | `HIGH\|NORMAL\|LOW` | `HIGH\|NORMAL\|LOW` | `True` | `True` | 3 |

Across all `7 / 7` scenarios (`100.0%`), `parse_lab_panels()` + `detect_missing_lab_values()` isolated patient values from reference brackets without false extraction (`LAB-05`), producing valid internal FHIR R4 `Bundle` payloads containing exact `Observation` resource counts. External HAPI FHIR server conformance testing remains future work.

---

## 13. Qualitative Acronym Disambiguation Probes & Pending CASI Benchmark (`A4`)

Measured in [acronym_disambiguation_results.csv](file:///d:/MedicalSolve-main/research/ablation_study/acronym_disambiguation_results.csv):

| Probe ID | Context Input | Expected Disambiguation | Predicted Expansion | Heuristic Score | `requires_clarification` | CASI Quantitative Status |
|---|---|---|---|---:|---|---|
| `QUAL-01` | `"Neurology MRI confirms brain demyelinating lesions from MS relapse."` | `multiple sclerosis` | `multiple sclerosis (a chronic neurological condition)` | 0.99 | `False` | `PENDING_EXTERNAL_CASI_DATASET` |
| `QUAL-02` | `"Cardiology echo shows diastolic murmur at mitral valve from MS."` | `mitral stenosis` | `mitral stenosis (narrowing of the heart's mitral valve)` | 0.99 | `False` | `PENDING_EXTERNAL_CASI_DATASET` |
| `QUAL-03` | `"History of MS."` | `ABSTAIN (insufficient context)` | `MS [clarification needed]` | 0.00 | **`True`** | `PENDING_EXTERNAL_CASI_DATASET` |

Because `AcronymDisambiguator.POLYSEMOUS_ACRONYMS` is limited to 8 curated acronyms and the external CASI clinical acronym disambiguation dataset is absent from `d:\MedicalSolve-main`, no quantitative accuracy, macro-F1, or risk-coverage curve is claimed for `A4`. Heuristic scores (`0.99` / `0.00`) represent context-window keyword confidence rather than calibrated posterior probabilities.

---

## 14. Threats to Validity, Limitations & Future Roadmap

1. **External Validity of Hybrid vs. Neural Simplification**: Live endpoints execute rule/KB RAG rather than fine-tuned T5 (`InferencePipeline`) or BiLSTM NER (`TerminologyDetectionModel`). Any future publication claiming seq2seq T5 performance gains on live requests must first wire `InferencePipeline` behind an explicit route flag and re-run paired ablations on `Med-EASi (n = 300)` against the live hybrid baseline.
2. **Readability Trade-off (`FRE = 31.35`, `ΔFRE = -1.31`)**: Retaining complex medical terms alongside parenthetical plain-language definitions preserves clinical accuracy (`CPS = 99.70`) and increases SARI (`+5.55`) at the expense of sentence length. Sentence splitting prior to gloss insertion is recommended for Grade-5 readability optimization.
3. **Synthetic Small-Sample Scope (`n <= 20`)**: `two_pass_repair` (`n = 4` / `n = 16`), `A1` (`n = 5`), `A3` (`n = 6`), `A5` (`n = 20`), `CPS` (`n = 10`), and `A7` (`n = 7`) validate deterministic edge behavior and safety gating rather than population-level generalization.
4. **Heuristic Attribution Notice**: Token attribution in `ExplanationService` (`is_causal_proof = False`) and context keyword scoring in `AcronymDisambiguator` are post-hoc/heuristic signals, not causal model explanations or calibrated probabilities.
5. **Next Engineering Milestones**: (a) Acquire and integrate the external CASI benchmark under `A4`; (b) benchmark wired `InferencePipeline` (T5) + Two-Pass Critic vs. rule-only hybrid on `Med-EASi`; (c) validate FHIR R4 outputs against an external HAPI FHIR validator; (d) align frontend arena labels (`frontend/app/testing/page.tsx`) and deprecate static placeholder routes in `training.py` and `evaluation.py`.
