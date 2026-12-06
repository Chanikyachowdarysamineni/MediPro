// Clinical fidelity verification — deterministic checks that compare original
// and simplified text to detect potentially dangerous changes.

export type Severity = 'info' | 'warning' | 'critical';
export type VerificationCategory =
  | 'numerical_value'
  | 'medication_preservation'
  | 'dosage_preservation'
  | 'negation_preservation'
  | 'uncertainty_preservation'
  | 'fact_omission'
  | 'contradiction'
  | 'unsupported_claim';

export interface Finding {
  category: VerificationCategory;
  severity: Severity;
  original_text: string | null;
  generated_text: string | null;
  explanation: string;
  status: 'open';
}

// Extract all numbers with optional units from text.
const NUMBER_WITH_UNIT = /(\d+(?:\.\d+)?)\s*(mg|mcg|ml|cc|mmol|mmHg|mg\/dL|mmol\/L|kg|lb|bpm|mg\/kg|units?|percent|%)?/gi;

interface ExtractedNumber {
  value: string;
  unit: string;
}

function extractNumbers(text: string): ExtractedNumber[] {
  const results: ExtractedNumber[] = [];
  let match: RegExpExecArray | null;
  NUMBER_WITH_UNIT.lastIndex = 0;
  while ((match = NUMBER_WITH_UNIT.exec(text)) !== null) {
    results.push({ value: match[1], unit: match[2] ?? '' });
  }
  return results;
}

// Negation words
const NEGATION_WORDS = /\b(no|not|never|without|denies|negative|absence of|free of|none)\b/gi;
// Uncertainty words
const UNCERTAINTY_WORDS = /\b(may|might|possible|possibly|suspected|probable|likely|suggests|rule out|r\/o|cannot rule out|uncertain|unclear|pending)\b/gi;

function findNegations(text: string): string[] {
  const matches = text.match(NEGATION_WORDS) ?? [];
  return matches.map(m => m.toLowerCase());
}
function findUncertainty(text: string): string[] {
  const matches = text.match(UNCERTAINTY_WORDS) ?? [];
  return matches.map(m => m.toLowerCase());
}

// Medication names — common drugs that must be preserved exactly.
const MEDICATIONS = [
  'metformin', 'atorvastatin', 'lisinopril', 'amlodipine', 'levothyroxine',
  'aspirin', 'albuterol', 'warfarin', 'heparin', 'insulin', 'omeprazole',
  'metoprolol', 'losartan', 'furosemide', 'hydrochlorothiazide', 'gabapentin',
  'sertraline', 'fluoxetine', 'citalopram', 'prednisone', 'ibuprofen',
  'acetaminophen', 'clopidogrel', 'digoxin', 'spironolactone', 'rosuvastatin',
];

const MEDICATION_PATTERN = new RegExp('\\b(' + MEDICATIONS.join('|') + ')\\b', 'gi');

function extractMedications(text: string): string[] {
  const matches = text.match(MEDICATION_PATTERN) ?? [];
  return Array.from(new Set(matches.map(m => m.toLowerCase())));
}

export interface ClinicalPreservationScore {
  totalFacts: number;
  preservedFacts: number;
  missingFacts: number;
  score: number;
}

export function computeClinicalPreservationScore(original: string, simplified: string): ClinicalPreservationScore {
  const originalSignals = [
    ...extractNumbers(original).map(item => `${item.value}|${item.unit.toLowerCase()}`),
    ...extractMedications(original),
    ...findNegations(original),
    ...findUncertainty(original),
  ];
  const simplifiedSignals = new Set([
    ...extractNumbers(simplified).map(item => `${item.value}|${item.unit.toLowerCase()}`),
    ...extractMedications(simplified),
    ...findNegations(simplified),
    ...findUncertainty(simplified),
  ]);
  const uniqueFacts = Array.from(new Set(originalSignals));
  const preservedFacts = uniqueFacts.filter(fact => simplifiedSignals.has(fact)).length;
  const totalFacts = uniqueFacts.length;
  return {
    totalFacts,
    preservedFacts,
    missingFacts: totalFacts - preservedFacts,
    score: totalFacts === 0 ? 100 : Math.round((preservedFacts / totalFacts) * 1000) / 10,
  };
}

export function verifyClinicalFidelity(original: string, simplified: string): Finding[] {
  const findings: Finding[] = [];

  // 1. Numerical value preservation
  const origNumbers = extractNumbers(original);
  const simpNumbers = extractNumbers(simplified);
  const simpNumSet = new Set(simpNumbers.map(n => `${n.value}|${n.unit.toLowerCase()}`));
  const missingNumbers = origNumbers.filter(n => !simpNumSet.has(`${n.value}|${n.unit.toLowerCase()}`));

  if (missingNumbers.length > 0) {
    // Check for changed values
    const origValues = origNumbers.map(n => n.value);
    const simpValues = simpNumbers.map(n => n.value);
    const missingValues = origValues.filter(v => !simpValues.includes(v));

    if (missingValues.length > 0) {
      findings.push({
        category: 'numerical_value',
        severity: 'critical',
        original_text: missingNumbers.map(n => `${n.value}${n.unit ? ' ' + n.unit : ''}`).join(', '),
        generated_text: simplified,
        explanation: `${missingValues.length} numerical value(s) from the original document were not found in the simplified text. Missing: ${missingNumbers.map(n => `${n.value}${n.unit ? ' ' + n.unit : ''}`).join(', ')}. This may indicate a clinical value was dropped or altered.`,
        status: 'open',
      });
    }
  }

  // 2. Medication preservation
  const origMeds = extractMedications(original);
  const simpMeds = extractMedications(simplified);
  const missingMeds = origMeds.filter(m => !simpMeds.includes(m));

  if (missingMeds.length > 0) {
    findings.push({
      category: 'medication_preservation',
      severity: 'critical',
      original_text: missingMeds.join(', '),
      generated_text: simplified,
      explanation: `Medication name(s) "${missingMeds.join(', ')}" appear in the original but not in the simplified text. Medication names must be preserved exactly.`,
      status: 'open',
    });
  }

  // 3. Dosage preservation (number + mg/mcg/ml immediately adjacent to a medication)
  const DOSAGE_PATTERN = /(\d+(?:\.\d+)?)\s*(mg|mcg|ml|cc|units?)\s*(?:of\s+)?(\w+)/gi;
  const origDoses: string[] = [];
  let dmatch: RegExpExecArray | null;
  DOSAGE_PATTERN.lastIndex = 0;
  while ((dmatch = DOSAGE_PATTERN.exec(original)) !== null) {
    origDoses.push(`${dmatch[1]} ${dmatch[2]}`);
  }
  const simpDoseSet = new Set<string>();
  DOSAGE_PATTERN.lastIndex = 0;
  while ((dmatch = DOSAGE_PATTERN.exec(simplified)) !== null) {
    simpDoseSet.add(`${dmatch[1]} ${dmatch[2]}`);
  }
  const missingDoses = origDoses.filter(d => !simpDoseSet.has(d));
  if (missingDoses.length > 0) {
    findings.push({
      category: 'dosage_preservation',
      severity: 'critical',
      original_text: missingDoses.join(', '),
      generated_text: simplified,
      explanation: `Dosage value(s) "${missingDoses.join(', ')}" appear in the original but not in the simplified text. Doses must be preserved exactly.`,
      status: 'open',
    });
  }

  // 4. Negation preservation
  const origNeg = findNegations(original);
  const simpNeg = findNegations(simplified);
  const missingNeg = origNeg.filter(n => !simpNeg.includes(n));
  if (missingNeg.length > 0) {
    findings.push({
      category: 'negation_preservation',
      severity: 'critical',
      original_text: missingNeg.join(', '),
      generated_text: simplified,
      explanation: `Negation word(s) "${missingNeg.join(', ')}" appear in the original but not in the simplified text. A dropped negation can change a clinical meaning entirely (e.g., "no fever" → "fever").`,
      status: 'open',
    });
  }

  // 5. Uncertainty preservation
  const origUnc = findUncertainty(original);
  const simpUnc = findUncertainty(simplified);
  const missingUnc = origUnc.filter(u => !simpUnc.includes(u));
  if (missingUnc.length > 0) {
    findings.push({
      category: 'uncertainty_preservation',
      severity: 'warning',
      original_text: missingUnc.join(', '),
      generated_text: simplified,
      explanation: `Uncertainty word(s) "${missingUnc.join(', ')}" appear in the original but not in the simplified text. The simplified text may present an uncertain finding as confirmed.`,
      status: 'open',
    });
  }

  // 6. Fact omission — compare key clinical sentences
  const origSentences = original.split(/[.!?]+/).map(s => s.trim()).filter(s => s.length > 20);
  const simpLower = simplified.toLowerCase();
  const omitted = origSentences.filter(s => {
    // Check if at least 3 consecutive significant words from the original sentence appear in simplified.
    const words = s.toLowerCase().split(/\s+/).filter(w => w.length > 4);
    for (let i = 0; i <= words.length - 3; i++) {
      const trigram = words.slice(i, i + 3).join(' ');
      if (simpLower.includes(trigram)) return false;
    }
    return true;
  });
  if (omitted.length > 0 && omitted.length <= origSentences.length) {
    findings.push({
      category: 'fact_omission',
      severity: 'warning',
      original_text: omitted.slice(0, 3).join('; '),
      generated_text: simplified,
      explanation: `${omitted.length} sentence(s) from the original document have no matching content in the simplified text. These may contain important clinical information.`,
      status: 'open',
    });
  }

  // 7. Contradiction — check if negation was added that wasn't in original
  const addedNeg = simpNeg.filter(n => !origNeg.includes(n));
  if (addedNeg.length > 0) {
    findings.push({
      category: 'contradiction',
      severity: 'critical',
      original_text: original,
      generated_text: addedNeg.join(', '),
      explanation: `Negation word(s) "${addedNeg.join(', ')}" appear in the simplified text but NOT in the original. This may introduce a contradiction by negating something that was affirmative.`,
      status: 'open',
    });
  }

  // 8. Unsupported claim — check if the simplified text contains diagnostic claims not in original
  const DIAGNOSIS_CLAIM = /\b(diagnosed with|confirmed|positive for|suffers from|has been found to have)\b/gi;
  const origClaims = (original.match(DIAGNOSIS_CLAIM) ?? []).length;
  const simpClaims = (simplified.match(DIAGNOSIS_CLAIM) ?? []).length;
  if (simpClaims > origClaims) {
    findings.push({
      category: 'unsupported_claim',
      severity: 'warning',
      original_text: original,
      generated_text: simplified,
      explanation: `The simplified text contains diagnostic claim(s) not present in the original. The simplified text may be converting an uncertain finding into a confirmed diagnosis.`,
      status: 'open',
    });
  }

  // If no findings, add a positive info
  if (findings.length === 0) {
    findings.push({
      category: 'numerical_value',
      severity: 'info',
      original_text: original,
      generated_text: simplified,
      explanation: 'Automated verification found no discrepancies in numerical values, medications, dosages, negation, or uncertainty between the original and simplified text. This does not guarantee clinical accuracy — human review is still recommended.',
      status: 'open',
    });
  }

  return findings;
}

/**
 * Asynchronously verifies clinical fidelity using the Python ML backend.
 * Falls back to deterministic rule checks if the backend is unavailable.
 */
export async function verifyClinicalFidelityAsync(
  original: string,
  simplified: string,
  simplificationId?: string
): Promise<{
  findings: Finding[];
  preservationScore: number;
  totalFacts: number;
  preservedFacts: number;
  criticalAlerts: string[];
  dimensionScores?: Record<string, number>;
  warnings?: string[];
  repairStatus?: string;
  requiresHumanReview?: boolean;
  verificationDisclaimer?: string;
}> {
  try {
    const { apiClient } = await import('@/lib/api-client');
    const res = await apiClient.verifySimplification(original, simplified, simplificationId);
    const convertedFindings: Finding[] = res.findings.map(f => ({
      category: f.category as any,
      severity: f.severity,
      original_text: f.original_text || null,
      generated_text: f.generated_text || null,
      explanation: f.explanation || '',
      status: 'open',
    }));
    return {
      findings: convertedFindings.length > 0 ? convertedFindings : verifyClinicalFidelity(original, simplified),
      preservationScore: res.preservation.score,
      totalFacts: res.preservation.total_original_facts ?? 0,
      preservedFacts: res.preservation.preserved_facts ?? 0,
      criticalAlerts: res.preservation.critical_alerts || [],
      dimensionScores: res.dimension_scores,
      warnings: res.warnings || [],
      repairStatus: res.repair_status,
      requiresHumanReview: res.requires_human_review,
      verificationDisclaimer: res.verification_disclaimer,
    };
  } catch (err) {
    console.warn('Backend verification API unavailable, using local checks:', err);
    const localCps = computeClinicalPreservationScore(original, simplified);
    return {
      findings: verifyClinicalFidelity(original, simplified),
      preservationScore: localCps.score,
      totalFacts: localCps.totalFacts,
      preservedFacts: localCps.preservedFacts,
      criticalAlerts: [],
      requiresHumanReview: true,
    };
  }
}
