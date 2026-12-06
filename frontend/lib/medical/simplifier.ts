import { MEDICAL_DICTIONARY, detectMedicalTerms, type DetectedTerm } from './dictionary';
import { apiClient } from '@/lib/api-client';

const TERM_PATTERN = new RegExp(
  '\\b(' + MEDICAL_DICTIONARY.map(e => e.term.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')).join('|') + ')\\b',
  'gi'
);

function splitSentences(text: string): string[] {
  return text
    .replace(/\s+/g, ' ')
    .split(/(?<=[.!?])\s+(?=[A-Z0-9])/)
    .map(s => s.trim())
    .filter(Boolean);
}

function simplifySentence(sentence: string): string {
  let result = sentence;
  TERM_PATTERN.lastIndex = 0;
  result = result.replace(TERM_PATTERN, (match) => {
    const entry = MEDICAL_DICTIONARY.find(e => e.term.toLowerCase() === match.toLowerCase());
    if (!entry) return match;
    return entry.plain;
  });

  const words = result.split(/\s+/);
  if (words.length > 35) {
    const connectors = /\b(and|which|because|while|although|however)\b/i;
    for (let i = 25; i < words.length - 10; i++) {
      if (connectors.test(words[i])) {
        const first = words.slice(0, i).join(' ');
        const rest = words.slice(i).join(' ');
        result = first + '. ' + rest.charAt(0).toUpperCase() + rest.slice(1);
        break;
      }
    }
  }
  return result;
}

export interface SimplificationResult {
  simplified: string;
  detectedTerms: DetectedTerm[];
  simplificationId?: string;
}

/**
 * Synchronous rule-based simplification fallback.
 */
export function simplifyText(original: string): SimplificationResult {
  const sentences = splitSentences(original);
  const simplified = sentences.map(simplifySentence).join(' ');
  const detectedTerms = detectMedicalTerms(original);
  return { simplified, detectedTerms };
}

/**
 * Primary asynchronous simplification connected to the Python NLP & ML Backend.
 * Falls back to local rule-based simplification if backend is unreachable.
 */
export async function simplifyTextAsync(
  original: string, 
  documentId?: string, 
  userId?: string,
  audienceLevel: string = 'grade_8',
  language: string = 'en'
): Promise<SimplificationResult> {
  try {
    const res = await apiClient.generateSimplification(original, documentId, userId, audienceLevel, language);
    return {
      simplified: res.simplified_text,
      detectedTerms: res.detected_terms.map(t => ({
        term: t.term,
        plain: t.plain_language || t.term,
        definition: t.definition || '',
        category: (t.category as any) || 'general',
        source_title: t.source_title || 'MedlinePlus Medical Encyclopedia',
        source_url: t.source_url || 'https://medlineplus.gov/',
        context: t.context || '',
      })),
      simplificationId: res.id,
    };
  } catch (err) {
    console.warn('Backend simplification service unavailable, using local engine:', err);
    return simplifyText(original);
  }
}
