// Readability and text metrics — computed from actual text content.

export interface ReadabilityScores {
  fleschReadingEase: number;
  fleschKincaidGrade: number;
  smogIndex: number;
  colemanLiauIndex: number;
  avgSentenceLength: number;
  medicalTermDensity: number;
}

export function computeMedicalComplexityScore(text: string, complexTermCount: number): number {
  const totalTerms = text.trim().split(/\\s+/).filter(Boolean).length;
  if (totalTerms === 0) return 0;
  return Math.round((complexTermCount / totalTerms) * 1000) / 10;
}

export function computeComplexityReduction(originalScore: number, simplifiedScore: number): number {
  if (originalScore === 0) return 0;
  return Math.round(((originalScore - simplifiedScore) / originalScore) * 1000) / 10;
}

function countSyllables(word: string): number {
  word = word.toLowerCase().replace(/[^a-z]/g, '');
  if (word.length <= 3) return 1;
  word = word.replace(/(?:[^laeiouy]es|ed|[^laeiouy]e)$/i, '');
  word = word.replace(/^y/i, '');
  const matches = word.match(/[aeiouy]{1,2}/gi);
  return matches ? matches.length : 1;
}

function countWords(text: string): number {
  const words = text.trim().split(/\s+/).filter(Boolean);
  return words.length;
}

function countSentences(text: string): number {
  const sentences = text.split(/[.!?]+/).filter(s => s.trim().length > 0);
  return Math.max(sentences.length, 1);
}

export function computeReadability(text: string, medicalTermCount: number): ReadabilityScores {
  const words = text.trim().split(/\s+/).filter(Boolean);
  const wordCount = Math.max(words.length, 1);
  const sentenceCount = countSentences(text);
  const syllableCount = words.reduce((sum, w) => sum + countSyllables(w), 0);
  const charCount = text.replace(/\s/g, '').length;

  const fleschReadingEase = 206.835 - 1.015 * (wordCount / sentenceCount) - 84.6 * (syllableCount / wordCount);
  const fleschKincaidGrade = 0.39 * (wordCount / sentenceCount) + 11.8 * (syllableCount / wordCount) - 15.59;

  // SMOG requires counting polysyllabic words (3+ syllables)
  const polysyllabic = words.filter(w => countSyllables(w) >= 3).length;
  const smogIndex = 1.043 * Math.sqrt(polysyllabic * (30 / sentenceCount)) + 3.1291;

  // Coleman-Liau
  const L = (charCount / wordCount) * 100;
  const S = (sentenceCount / wordCount) * 100;
  const colemanLiauIndex = 0.0588 * L - 0.296 * S - 15.8;

  return {
    fleschReadingEase: Math.round(fleschReadingEase * 10) / 10,
    fleschKincaidGrade: Math.round(fleschKincaidGrade * 10) / 10,
    smogIndex: Math.round(smogIndex * 10) / 10,
    colemanLiauIndex: Math.round(colemanLiauIndex * 10) / 10,
    avgSentenceLength: Math.round((wordCount / sentenceCount) * 10) / 10,
    medicalTermDensity: Math.round((medicalTermCount / wordCount) * 1000) / 10,
  };
}
