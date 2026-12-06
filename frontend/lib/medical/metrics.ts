// Text simplification and classification metrics — computed from actual predictions and references.

// BLEU score (simplified corpus-level BLEU-4)
export function computeBLEU(reference: string, candidate: string): number {
  const refTokens = reference.toLowerCase().split(/\s+/).filter(Boolean);
  const candTokens = candidate.toLowerCase().split(/\s+/).filter(Boolean);
  if (candTokens.length === 0) return 0;

  const n = 4;
  let clippedCount = 0;
  let totalCount = 0;

  for (let i = 1; i <= n; i++) {
    const candNgrams = new Map<string, number>();
    const refNgrams = new Map<string, number>();

    for (let j = 0; j <= candTokens.length - i; j++) {
      const gram = candTokens.slice(j, j + i).join(' ');
      candNgrams.set(gram, (candNgrams.get(gram) ?? 0) + 1);
    }
    for (let j = 0; j <= refTokens.length - i; j++) {
      const gram = refTokens.slice(j, j + i).join(' ');
      refNgrams.set(gram, (refNgrams.get(gram) ?? 0) + 1);
    }

    let clipped = 0;
    let total = 0;
    candNgrams.forEach((count, gram) => {
      const refCount = refNgrams.get(gram) ?? 0;
      clipped += Math.min(count, refCount);
      total += count;
    });

    if (total === 0) continue;
    clippedCount += clipped;
    totalCount += total;
  }

  if (totalCount === 0) return 0;
  const precision = clippedCount / totalCount;

  // Brevity penalty
  const bp = candTokens.length > refTokens.length ? 1 : Math.exp(1 - refTokens.length / candTokens.length);
  if (precision === 0) return 0;
  return Math.round(bp * Math.pow(precision, 1 / n) * 1000) / 10;
}

// SARI score (simplified)
export function computeSARI(source: string, reference: string, candidate: string): number {
  const sourceTokens = new Set(source.toLowerCase().split(/\s+/).filter(Boolean));
  const refTokens = new Set(reference.toLowerCase().split(/\s+/).filter(Boolean));
  const candTokens = new Set(candidate.toLowerCase().split(/\s+/).filter(Boolean));

  // Added: in reference but not in source
  const added = Array.from(refTokens).filter(t => !sourceTokens.has(t));
  const addedScore = added.length > 0
    ? added.filter(t => candTokens.has(t)).length / added.length
    : 1;
  // Deleted: in source but not in reference
  const deleted = Array.from(sourceTokens).filter(t => !refTokens.has(t));
  const deletedScore = deleted.length > 0
    ? deleted.filter(t => !candTokens.has(t)).length / deleted.length
    : 1;
  // Kept: in both source and reference
  const kept = Array.from(sourceTokens).filter(t => refTokens.has(t));
  const keptScore = kept.length > 0
    ? kept.filter(t => candTokens.has(t)).length / kept.length
    : 1;

  return Math.round(((addedScore + deletedScore + keptScore) / 3) * 1000) / 10;
}

export interface RougeScores {
  rouge1: number;
  rouge2: number;
  rougeL: number;
}

function ngrams(tokens: string[], size: number): Set<string> {
  const values = new Set<string>();
  for (let index = 0; index <= tokens.length - size; index++) {
    values.add(tokens.slice(index, index + size).join(' '));
  }
  return values;
}

function f1(precision: number, recall: number): number {
  return precision + recall === 0 ? 0 : (2 * precision * recall) / (precision + recall);
}

function overlapScores(reference: string[], candidate: string[], size: number): number {
  const referenceNgrams = ngrams(reference, size);
  const candidateNgrams = ngrams(candidate, size);
  if (referenceNgrams.size === 0 || candidateNgrams.size === 0) return 0;
  let overlap = 0;
  candidateNgrams.forEach(gram => {
    if (referenceNgrams.has(gram)) overlap++;
  });
  return f1(overlap / candidateNgrams.size, overlap / referenceNgrams.size) * 100;
}

export function computeROUGEScores(reference: string, candidate: string): RougeScores {
  const referenceTokens = reference.toLowerCase().split(/\\s+/).filter(Boolean);
  const candidateTokens = candidate.toLowerCase().split(/\\s+/).filter(Boolean);
  return {
    rouge1: Math.round(overlapScores(referenceTokens, candidateTokens, 1) * 10) / 10,
    rouge2: Math.round(overlapScores(referenceTokens, candidateTokens, 2) * 10) / 10,
    rougeL: computeROUGE(reference, candidate),
  };
}

// ROUGE-L (longest common subsequence based)
export function computeROUGE(reference: string, candidate: string): number {
  const refTokens = reference.toLowerCase().split(/\s+/).filter(Boolean);
  const candTokens = candidate.toLowerCase().split(/\s+/).filter(Boolean);
  if (refTokens.length === 0 || candTokens.length === 0) return 0;

  // LCS
  const dp: number[][] = Array(refTokens.length + 1).fill(0).map(() => Array(candTokens.length + 1).fill(0));
  for (let i = 1; i <= refTokens.length; i++) {
    for (let j = 1; j <= candTokens.length; j++) {
      if (refTokens[i - 1] === candTokens[j - 1]) {
        dp[i][j] = dp[i - 1][j - 1] + 1;
      } else {
        dp[i][j] = Math.max(dp[i - 1][j], dp[i][j - 1]);
      }
    }
  }
  const lcs = dp[refTokens.length][candTokens.length];
  const recall = lcs / refTokens.length;
  const precision = lcs / candTokens.length;
  if (recall + precision === 0) return 0;
  const f1 = (2 * recall * precision) / (recall + precision);
  return Math.round(f1 * 1000) / 10;
}

// Cosine similarity over normalized bag-of-words vectors.
export function computeSemanticSimilarity(text1: string, text2: string): number {
  const tokens1 = text1.toLowerCase().split(/\s+/).filter(Boolean);
  const tokens2 = text2.toLowerCase().split(/\s+/).filter(Boolean);
  const vocabulary = new Set(tokens1.concat(tokens2));
  if (vocabulary.size === 0) return 0;
  const vector = (tokens: string[]) => {
    const counts = new Map<string, number>();
    tokens.forEach(token => counts.set(token, (counts.get(token) ?? 0) + 1));
    return Array.from(vocabulary).map(token => counts.get(token) ?? 0);
  };
  const a = vector(tokens1);
  const b = vector(tokens2);
  const dot = a.reduce((sum, value, index) => sum + value * b[index], 0);
  const magnitudeA = Math.sqrt(a.reduce((sum, value) => sum + value * value, 0));
  const magnitudeB = Math.sqrt(b.reduce((sum, value) => sum + value * value, 0));
  if (magnitudeA === 0 || magnitudeB === 0) return 0;
  return Math.round((dot / (magnitudeA * magnitudeB)) * 1000) / 10;
}

export interface ClassificationMetrics {
  truePositive: number;
  falsePositive: number;
  falseNegative: number;
  precision: number;
  recall: number;
  f1: number;
}

export function computeClassificationMetrics(actual: Set<string>, predicted: Set<string>): ClassificationMetrics {
  let truePositive = 0;
  actual.forEach(term => { if (predicted.has(term)) truePositive++; });
  let falsePositive = 0;
  predicted.forEach(term => { if (!actual.has(term)) falsePositive++; });
  let falseNegative = 0;
  actual.forEach(term => { if (!predicted.has(term)) falseNegative++; });
  const precision = truePositive + falsePositive === 0 ? 0 : truePositive / (truePositive + falsePositive);
  const recall = truePositive + falseNegative === 0 ? 0 : truePositive / (truePositive + falseNegative);
  return {
    truePositive,
    falsePositive,
    falseNegative,
    precision: Math.round(precision * 1000) / 10,
    recall: Math.round(recall * 1000) / 10,
    f1: Math.round(f1(precision, recall) * 1000) / 10,
  };
}

// Output length change percentage
export function computeLengthChange(original: string, simplified: string): number {
  if (original.length === 0) return 0;
  return Math.round(((simplified.length - original.length) / original.length) * 1000) / 10;
}

// --- Confusion Matrix ---

export interface ConfusionMatrix {
  classes: string[];
  matrix: number[][]; // matrix[actual][predicted]
  perClass: {
    precision: number;
    recall: number;
    f1: number;
    support: number;
  }[];
  accuracy: number;
  macroF1: number;
  weightedF1: number;
  balancedAccuracy: number;
  sampleCount: number;
}

export function computeConfusionMatrix(
  predictions: { actual: string; predicted: string }[]
): ConfusionMatrix {
  const classSet = new Set<string>();
  predictions.forEach(p => { classSet.add(p.actual); classSet.add(p.predicted); });
  const classes = Array.from(classSet).sort();
  const classIndex = new Map(classes.map((c, i) => [c, i]));
  const n = classes.length;
  const matrix = Array(n).fill(0).map(() => Array(n).fill(0));

  predictions.forEach(p => {
    const a = classIndex.get(p.actual)!;
    const pred = classIndex.get(p.predicted)!;
    matrix[a][pred]++;
  });

  const perClass = classes.map((_, i) => {
    const tp = matrix[i][i];
    const fp = matrix.reduce((sum, row, j) => j === i ? sum : sum + row[i], 0);
    const fn = matrix[i].reduce((sum, val, j) => j === i ? sum : sum + val, 0);
    const support = matrix[i].reduce((sum) => sum, 0);
    const precision = tp + fp > 0 ? tp / (tp + fp) : 0;
    const recall = tp + fn > 0 ? tp / (tp + fn) : 0;
    const f1 = precision + recall > 0 ? (2 * precision * recall) / (precision + recall) : 0;
    return {
      precision: Math.round(precision * 1000) / 10,
      recall: Math.round(recall * 1000) / 10,
      f1: Math.round(f1 * 1000) / 10,
      support,
    };
  });

  const total = predictions.length;
  const correct = matrix.reduce((sum, row, i) => sum + row[i], 0);
  const accuracy = total > 0 ? correct / total : 0;
  const macroF1 = perClass.reduce((s, c) => s + c.f1, 0) / (n || 1);
  const totalSupport = perClass.reduce((s, c) => s + c.support, 0) || 1;
  const weightedF1 = perClass.reduce((s, c) => s + c.f1 * c.support, 0) / totalSupport;
  const balancedAccuracy = perClass.reduce((s, c) => {
    const classTotal = matrix[perClass.indexOf(c)].reduce((sum) => sum, 0) || 1;
    return s + matrix[perClass.indexOf(c)][perClass.indexOf(c)] / classTotal;
  }, 0) / (n || 1);

  return {
    classes,
    matrix,
    perClass: perClass.map(pc => ({ ...pc, precision: pc.precision, recall: pc.recall, f1: pc.f1, support: pc.support })),
    accuracy: Math.round(accuracy * 1000) / 10,
    macroF1: Math.round(macroF1 * 10) / 10,
    weightedF1: Math.round(weightedF1 * 10) / 10,
    balancedAccuracy: Math.round(balancedAccuracy * 1000) / 10,
    sampleCount: total,
  };
}

// OCR metrics — CER and WER
export function computeCER(reference: string, hypothesis: string): number {
  const ref = reference.split('');
  const hyp = hypothesis.split('');
  if (ref.length === 0) return 0;
  const dp: number[][] = Array(ref.length + 1).fill(0).map(() => Array(hyp.length + 1).fill(0));
  for (let i = 0; i <= ref.length; i++) dp[i][0] = i;
  for (let j = 0; j <= hyp.length; j++) dp[0][j] = j;
  for (let i = 1; i <= ref.length; i++) {
    for (let j = 1; j <= hyp.length; j++) {
      const cost = ref[i - 1] === hyp[j - 1] ? 0 : 1;
      dp[i][j] = Math.min(dp[i - 1][j] + 1, dp[i][j - 1] + 1, dp[i - 1][j - 1] + cost);
    }
  }
  return Math.round((dp[ref.length][hyp.length] / ref.length) * 1000) / 10;
}

export function computeWER(reference: string, hypothesis: string): number {
  const ref = reference.split(/\s+/).filter(Boolean);
  const hyp = hypothesis.split(/\s+/).filter(Boolean);
  if (ref.length === 0) return 0;
  const dp: number[][] = Array(ref.length + 1).fill(0).map(() => Array(hyp.length + 1).fill(0));
  for (let i = 0; i <= ref.length; i++) dp[i][0] = i;
  for (let j = 0; j <= hyp.length; j++) dp[0][j] = j;
  for (let i = 1; i <= ref.length; i++) {
    for (let j = 1; j <= hyp.length; j++) {
      const cost = ref[i - 1] === hyp[j - 1] ? 0 : 1;
      dp[i][j] = Math.min(dp[i - 1][j] + 1, dp[i][j - 1] + 1, dp[i - 1][j - 1] + cost);
    }
  }
  return Math.round((dp[ref.length][hyp.length] / ref.length) * 1000) / 10;
}
