# MedicalSolve Component-Wise Ablation Study Protocol (Phases 2 & 9)

## 1. Scientific Design & Reproducibility Contract

This protocol governs all controlled experiments executed by `d:\MedicalSolve-main\research\ablation_study\run_ablation_suite.py` under a strict paired single-component ablation design:

- **Fixed Random Seed**: `SEED = 42` applied across Python `random`, NumPy, and PyTorch prior to dataset loading and bootstrap resampling.
- **No Test-Set Leakage**: Med-EASi `test.csv` (`N = 300` clean paired records; verified `0` nulls, `0` duplicates) was never used to construct `CURATED_MEDLINEPLUS_KB`, tune regexes, or fit scoring weights (`DEFAULT_CPS_WEIGHTS` unchanged; `MIN_CONFIDENCE_THRESHOLD = 0.45` unchanged; `is_clinically_valid` threshold `CPS >= 85.0` and `0` critical alerts unchanged).
- **Paired Within-Subject Execution**: Every ablation arm (`A1`–`A7`) runs on the **exact same input records** as the **Full MedicalSolve Pipeline** baseline, toggling off only the target component while keeping all downstream evaluators identical.

---

## 2. Dataset Integrity & Scope Separation

| Dataset / Suite | Verified Size | Role & Provenance | Leakage / Contamination Check |
|---|---|---|---|
| **Med-EASi Test Split** (`frontend/datasets/test.csv`) | `n = 300` paired notes (`Expert`, `Simple`) | Real benchmark for full-pipeline vs. `A1`, `A2`, `Rule Baseline`, and `A6` hard-gate comparison | Never used in KB (`1,742` entries), rules, or weights; exact `idx` IDs logged in `med_easi_full_results.csv` |
| **Med-EASi Preliminary Critical Stress Set** (`STRESS-01`..`STRESS-04`) | `n = 4` adversarial cases | Isolates severe clinical corruption categories (altered dose, omitted negation, reversed uncertainty, unit omission) | Reported **separately** from expanded synthetic stress set; **no p-values claimed** (`n = 4`) |
| **Expanded Clinical Stress & Edge Suite** (`EXP-01`..`EXP-16`) | `n = 16` synthetic cases | Covers drug omission, dose mutation, duration mutation, frequency swap, unit stripping, negation reversal, uncertainty elevation, and zero-fact off-topic outputs | Explicitly labeled **synthetic adversarial probes**; used for `A1`, `A2`, `A6` stress testing |
| **Adversative NegEx Clause Probes** | `n = 6` synthetic multi-clause notes | Evaluates `A3` (`extract_negation_scope` with vs. without `SCOPE_TERMINATORS`) using token-level negation Precision / Recall / F1 | **No statistical significance claimed** (`n = 6`); descriptive reporting only |
| **MedlinePlus + README Ground-Truth & OOV Probes** | `n = 10` in-KB + `10` OOV probes | Evaluates `A5` (`verify_source_provenance` & abstention gating) on in-vocabulary grounding vs. out-of-vocabulary fabricated risk | Explicitly checks provenance rejection on ungrounded terms |
| **Laboratory & FHIR R4 Suite** | `n = 7` complex lab reports | Evaluates `A7` (`parse_lab_panels` + `detect_missing_lab_values` + `FHIRService.generate_patient_bundle` / `validate_fhir_bundle`) | Tests bracketed range interference (`[4.5 - 11.0]`), multi-panel alignment, and R4 validation |
| **Embedding Sensitivity Benchmark** | `n = 4` canonical clinical/control pairs | Compares `sentence-transformers/all-MiniLM-L6-v2` (384-d CPU) vs. `offline_fallback` hashed BoW | Measures cross-vocabulary synonym capture (`Myocardial infarction` vs. `Heart attack`) |
| **CASI Clinical Acronym Corpus** | Unavailable (`0` files on disk) | Intended benchmark for `A4` (`AcronymDisambiguator` precision/recall/risk/coverage) | Marked **PENDING**; only qualitative probes (`QUAL-01`..`QUAL-03`) executed |

---

## 3. Formal Definition of Experimental Arms (`Full` + `A1`–`A7` + `Rule Baseline`)

1. **Full Pipeline (`Full`)**:
   - Clinical span protection (`protect_clinical_spans` / `restore_protected_spans`) active
   - Grounded RAG + curated MedlinePlus/README provenance verification (`1,742` KB entries) active
   - Adversative NegEx scope termination (`SCOPE_TERMINATORS`) active
   - Two-Pass Critic Auto-Repair (`two_pass_critic_repair`) active
   - Strict 10-dimension CPS (`calculate_clinical_preservation_score`) + Hard Critical Alert Gate (`len(critical_alerts) == 0 and cps_score >= 85.0`) active
   - Laboratory reference-range disentanglement + `detect_missing_lab_values` active
2. **Pure Rule Baseline (`Rule_Only`)**:
   - Naive lexical simplification without KB RAG explanations or Two-Pass Critic repair (measured on `n = 300` Med-EASi paired inputs).
3. **`A1` — Without Clinical Span Protection (`w/o_Span_Protection`)**:
   - Disables `protect_clinical_spans` masking prior to substitution/simplification, measuring dose/unit/duration corruption rates on `n = 300` Med-EASi + synthetic stress probes.
4. **`A2` — Without Two-Pass Critic Auto-Repair (`w/o_TwoPass_Critic`)**:
   - Outputs Pass-1 simplified candidate directly without calling `two_pass_critic_repair`, measuring paired CPS delta, alert rate, SARI, ROUGE-L, and FRE on `n = 300` Med-EASi + `4` preliminary + `16` expanded stress cases.
5. **`A3` — Without Adversative Negation Scope Termination (`w/o_Adversative_NegEx`)**:
   - Bypasses `SCOPE_TERMINATORS` clause boundaries so negation triggers bleed across adversative conjunctions (`but`, `however`, `although`); evaluates negation-scope Precision, Recall, and F1 on `n = 6` multi-clause notes.
6. **`A4` — Without Acronym Disambiguation (`w/o_Acronym_Disambig`) [PENDING QUANTITATIVE]**:
   - Quantitative CASI ablation (`Accuracy`, `High-Confidence Error`, `Coverage`) withheld because the external CASI corpus is absent. Only `QUAL-01`..`QUAL-03` demonstration probes with `MIN_CONFIDENCE_THRESHOLD = 0.45` abstention behavior are logged.
7. **`A5` — Without KB Provenance & Confidence Gate (`w/o_Provenance_Gate`)**:
   - Bypasses `verify_source_provenance` and abstention checks (`abstain` disabled), measuring unsupported OOV definition emission rate vs. Full abstention across `10` in-KB + `10` OOV probes.
8. **`A6` — Without Hard Critical Alert Gate (`w/o_Hard_Alert_Gate`)**:
   - Evaluates numeric-only acceptance (`cps_score >= 85.0` ignoring `len(critical_alerts) > 0`), measuring the **False-Safe Acceptance Rate** across `Med-EASi (n = 300)` + `4` preliminary + `16` expanded stress corruptions (cases where dangerous clinical mutations still exceed `CPS = 85.0`).
9. **`A7` — Without Laboratory Reference-Range Disentangler (`w/o_Lab_Disentangler`)**:
   - Replaces `parse_lab_panels` + `detect_missing_lab_values` with naive first-number lab extraction on `n = 7` complex lab reports, comparing extracted accuracy, `MISSING_VALUE` detection, and downstream FHIR R4 `Observation` validation rate.

---

## 4. Statistical Analysis Specification (Phase 9)

- **Large Paired Samples (`n = 300`, Med-EASi)**:
  - Summary statistics: mean, standard deviation (`SD`), median, IQR, min/max.
  - Nonparametric paired hypothesis testing: **two-sided Wilcoxon signed-rank test** (`scipy.stats.wilcoxon`) on paired differences (`Full - Ablated`).
  - **95% Bootstrap Confidence Intervals**: `1,000` paired resamples (`SEED = 42`) reporting percentile 2.5th and 97.5th bounds on the mean paired difference.
  - **Multiple-Testing Control**: **Holm–Bonferroni step-down adjusted p-values** (`p_holm`) across the family of paired `n = 300` Med-EASi contrasts.
- **Small / Stress Samples (`n <= 20`)**:
  - **Strict Prohibition**: No p-values, no statistical significance claims, and no `p < 0.05` assertions are permitted or reported on `n = 4` stress cases, `n = 6` NegEx probes, `n = 7` lab cases, `n = 16` expanded stress probes, or `n = 20` provenance probes. Only exact counts, proportions, and descriptive differences are reported.

