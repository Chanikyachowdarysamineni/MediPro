// Medical terminology dictionary — jargon-to-plain-language mappings with definitions.
// Sourced from common medical knowledge. Each entry has a plain definition and a MedlinePlus-style source URL.

export interface MedicalTermEntry {
  term: string;
  plain: string;
  definition: string;
  source_title: string;
  source_url: string;
  category: 'diagnosis' | 'medication' | 'procedure' | 'lab' | 'anatomy' | 'symptom' | 'general';
}

export const MEDICAL_DICTIONARY: MedicalTermEntry[] = [
  { term: 'hypertension', plain: 'high blood pressure', definition: 'A condition where the force of blood against your artery walls is consistently too high.', source_title: 'MedlinePlus — High Blood Pressure', source_url: 'https://medlineplus.gov/highbloodpressure.html', category: 'diagnosis' },
  { term: 'hypotension', plain: 'low blood pressure', definition: 'Blood pressure that is lower than normal, which can cause dizziness or fainting.', source_title: 'MedlinePlus — Low Blood Pressure', source_url: 'https://medlineplus.gov/lowbloodpressure.html', category: 'diagnosis' },
  { term: 'myocardial infarction', plain: 'heart attack', definition: 'A heart attack happens when blood flow to part of the heart muscle is blocked.', source_title: 'MedlinePlus — Heart Attack', source_url: 'https://medlineplus.gov/heartattack.html', category: 'diagnosis' },
  { term: 'cerebrovascular accident', plain: 'stroke', definition: 'A stroke occurs when blood flow to part of the brain stops, causing brain cells to die.', source_title: 'MedlinePlus — Stroke', source_url: 'https://medlineplus.gov/stroke.html', category: 'diagnosis' },
  { term: 'type 2 diabetes', plain: 'type 2 diabetes', definition: 'A condition where your body does not use insulin properly, causing high blood sugar.', source_title: 'MedlinePlus — Type 2 Diabetes', source_url: 'https://medlineplus.gov/diabetestype2.html', category: 'diagnosis' },
  { term: 'hyperlipidemia', plain: 'high cholesterol', definition: 'High levels of fats (cholesterol) in your blood, which raises the risk of heart disease.', source_title: 'MedlinePlus — Cholesterol', source_url: 'https://medlineplus.gov/cholesterol.html', category: 'diagnosis' },
  { term: 'anemia', plain: 'low red blood cell count', definition: 'A condition where your blood has fewer red blood cells than normal, causing tiredness.', source_title: 'MedlinePlus — Anemia', source_url: 'https://medlineplus.gov/anemia.html', category: 'diagnosis' },
  { term: 'arrhythmia', plain: 'irregular heartbeat', definition: 'A problem with the rate or rhythm of your heartbeat.', source_title: 'MedlinePlus — Arrhythmia', source_url: 'https://medlineplus.gov/arrhythmia.html', category: 'diagnosis' },
  { term: 'dyspnea', plain: 'shortness of breath', definition: 'Difficulty breathing or feeling like you cannot get enough air.', source_title: 'MedlinePlus — Breathing Problems', source_url: 'https://medlineplus.gov/breathingproblems.html', category: 'symptom' },
  { term: 'edema', plain: 'swelling', definition: 'Swelling caused by extra fluid trapped in your body tissues.', source_title: 'MedlinePlus — Edema', source_url: 'https://medlineplus.gov/edema.html', category: 'symptom' },
  { term: 'erythema', plain: 'redness of the skin', definition: 'Redness of the skin caused by increased blood flow.', source_title: 'MedlinePlus — Skin Conditions', source_url: 'https://medlineplus.gov/skinconditions.html', category: 'symptom' },
  { term: 'pruritus', plain: 'itching', definition: 'An uncomfortable sensation that makes you want to scratch your skin.', source_title: 'MedlinePlus — Itching', source_url: 'https://medlineplus.gov/itching.html', category: 'symptom' },
  { term: 'fatigue', plain: 'extreme tiredness', definition: 'A feeling of constant tiredness or lack of energy that is not relieved by rest.', source_title: 'MedlinePlus — Fatigue', source_url: 'https://medlineplus.gov/fatigue.html', category: 'symptom' },
  { term: 'nausea', plain: 'feeling sick to your stomach', definition: 'An uneasy feeling in the stomach that may come before vomiting.', source_title: 'MedlinePlus — Nausea and Vomiting', source_url: 'https://medlineplus.gov/nauseaandvomiting.html', category: 'symptom' },
  { term: 'febrile', plain: 'fever-related', definition: 'Related to or caused by a fever.', source_title: 'MedlinePlus — Fever', source_url: 'https://medlineplus.gov/fever.html', category: 'symptom' },
  { term: 'metformin', plain: 'metformin (a diabetes medicine)', definition: 'A medicine used to lower blood sugar in people with type 2 diabetes.', source_title: 'MedlinePlus — Metformin', source_url: 'https://medlineplus.gov/druginfo/meds/a696005.html', category: 'medication' },
  { term: 'atorvastatin', plain: 'atorvastatin (a cholesterol medicine)', definition: 'A medicine used to lower cholesterol levels and reduce heart disease risk.', source_title: 'MedlinePlus — Atorvastatin', source_url: 'https://medlineplus.gov/druginfo/meds/a600028.html', category: 'medication' },
  { term: 'lisinopril', plain: 'lisinopril (a blood pressure medicine)', definition: 'A medicine that lowers blood pressure and helps the heart work more easily.', source_title: 'MedlinePlus — Lisinopril', source_url: 'https://medlineplus.gov/druginfo/meds/a687500.html', category: 'medication' },
  { term: 'amlodipine', plain: 'amlodipine (a blood pressure medicine)', definition: 'A medicine that relaxes blood vessels to lower blood pressure.', source_title: 'MedlinePlus — Amlodipine', source_url: 'https://medlineplus.gov/druginfo/meds/a692044.html', category: 'medication' },
  { term: 'levothyroxine', plain: 'levothyroxine (a thyroid medicine)', definition: 'A medicine that replaces a hormone normally produced by your thyroid gland.', source_title: 'MedlinePlus — Levothyroxine', source_url: 'https://medlineplus.gov/druginfo/meds/a682461.html', category: 'medication' },
  { term: 'aspirin', plain: 'aspirin (a pain and blood-thinning medicine)', definition: 'A medicine that relieves pain and can help prevent blood clots.', source_title: 'MedlinePlus — Aspirin', source_url: 'https://medlineplus.gov/druginfo/meds/a682878.html', category: 'medication' },
  { term: 'albuterol', plain: 'albuterol (an inhaler medicine)', definition: 'A medicine that opens airways in the lungs to treat asthma and COPD.', source_title: 'MedlinePlus — Albuterol', source_url: 'https://medlineplus.gov/druginfo/meds/a682145.html', category: 'medication' },
  { term: 'osmolality', plain: 'concentration of particles in fluid', definition: 'A measure of how concentrated the substances are in a fluid such as blood or urine.', source_title: 'MedlinePlus — Osmolality', source_url: 'https://medlineplus.gov/osmolality.html', category: 'lab' },
  { term: 'hemoglobin a1c', plain: 'average blood sugar over 3 months', definition: 'A blood test that shows your average blood sugar level over the past 3 months.', source_title: 'MedlinePlus — A1C', source_url: 'https://medlineplus.gov/a1c.html', category: 'lab' },
  { term: 'creatinine', plain: 'a kidney function test', definition: 'A waste product from muscles; measuring it in blood shows how well your kidneys work.', source_title: 'MedlinePlus — Creatinine', source_url: 'https://medlineplus.gov/creatinine.html', category: 'lab' },
  { term: 'troponin', plain: 'a heart damage test', definition: 'A protein released when heart muscle is damaged; high levels suggest a heart attack.', source_title: 'MedlinePlus — Troponin', source_url: 'https://medlineplus.gov/troponin.html', category: 'lab' },
  { term: 'leukocyte', plain: 'white blood cell', definition: 'A type of blood cell that helps your body fight infections.', source_title: 'MedlinePlus — White Blood Cell Count', source_url: 'https://medlineplus.gov/wbccount.html', category: 'lab' },
  { term: 'thrombocyte', plain: 'blood platelet', definition: 'A cell fragment that helps your blood clot.', source_title: 'MedlinePlus — Platelet Count', source_url: 'https://medlineplus.gov/plateletcount.html', category: 'lab' },
  { term: 'erythrocyte', plain: 'red blood cell', definition: 'A blood cell that carries oxygen throughout your body.', source_title: 'MedlinePlus — Red Blood Cell Count', source_url: 'https://medlineplus.gov/rbccount.html', category: 'lab' },
  { term: 'bilateral', plain: 'on both sides', definition: 'Affecting both sides of the body or an organ.', source_title: 'MedlinePlus — Medical Encyclopedia', source_url: 'https://medlineplus.gov/encyclopedia.html', category: 'general' },
  { term: 'unilateral', plain: 'on one side', definition: 'Affecting only one side of the body or an organ.', source_title: 'MedlinePlus — Medical Encyclopedia', source_url: 'https://medlineplus.gov/encyclopedia.html', category: 'general' },
  { term: 'acute', plain: 'sudden or short-term', definition: 'A condition that starts suddenly and may be severe but is usually short-lived.', source_title: 'MedlinePlus — Acute vs. Chronic', source_url: 'https://medlineplus.gov/acutevscronic.html', category: 'general' },
  { term: 'chronic', plain: 'long-lasting', definition: 'A condition that lasts a long time or keeps coming back.', source_title: 'MedlinePlus — Acute vs. Chronic', source_url: 'https://medlineplus.gov/acutevscronic.html', category: 'general' },
  { term: 'idiopathic', plain: 'of unknown cause', definition: 'A disease or condition with no known cause.', source_title: 'MedlinePlus — Medical Encyclopedia', source_url: 'https://medlineplus.gov/encyclopedia.html', category: 'general' },
  { term: 'benign', plain: 'not cancer', definition: 'A growth or condition that is not cancer and does not spread to other parts.', source_title: 'MedlinePlus — Benign Tumors', source_url: 'https://medlineplus.gov/benigntumors.html', category: 'general' },
  { term: 'malignant', plain: 'cancerous', definition: 'A growth or condition that is cancer and can spread to other parts of the body.', source_title: 'MedlinePlus — Cancer', source_url: 'https://medlineplus.gov/cancers.html', category: 'general' },
  { term: 'metastasis', plain: 'spread of cancer', definition: 'The spread of cancer cells from where they started to other parts of the body.', source_title: 'MedlinePlus — Metastasis', source_url: 'https://medlineplus.gov/metastasis.html', category: 'general' },
  { term: 'prophylaxis', plain: 'prevention', definition: 'Action taken to prevent a disease or condition from happening.', source_title: 'MedlinePlus — Medical Encyclopedia', source_url: 'https://medlineplus.gov/encyclopedia.html', category: 'general' },
  { term: 'prn', plain: 'as needed', definition: 'A medication instruction meaning take the medicine only when you need it.', source_title: 'MedlinePlus — Medical Encyclopedia', source_url: 'https://medlineplus.gov/encyclopedia.html', category: 'general' },
  { term: 'qd', plain: 'once a day', definition: 'A medication instruction meaning take the medicine once every day.', source_title: 'MedlinePlus — Medical Encyclopedia', source_url: 'https://medlineplus.gov/encyclopedia.html', category: 'general' },
  { term: 'bid', plain: 'twice a day', definition: 'A medication instruction meaning take the medicine two times each day.', source_title: 'MedlinePlus — Medical Encyclopedia', source_url: 'https://medlineplus.gov/encyclopedia.html', category: 'general' },
  { term: 'tid', plain: 'three times a day', definition: 'A medication instruction meaning take the medicine three times each day.', source_title: 'MedlinePlus — Medical Encyclopedia', source_url: 'https://medlineplus.gov/encyclopedia.html', category: 'general' },
  { term: 'qid', plain: 'four times a day', definition: 'A medication instruction meaning take the medicine four times each day.', source_title: 'MedlinePlus — Medical Encyclopedia', source_url: 'https://medlineplus.gov/encyclopedia.html', category: 'general' },
  { term: 'noc', plain: 'at bedtime', definition: 'A medication instruction meaning take the medicine at night before sleeping.', source_title: 'MedlinePlus — Medical Encyclopedia', source_url: 'https://medlineplus.gov/encyclopedia.html', category: 'general' },
  { term: 'po', plain: 'by mouth', definition: 'A medication instruction meaning swallow the medicine by mouth.', source_title: 'MedlinePlus — Medical Encyclopedia', source_url: 'https://medlineplus.gov/encyclopedia.html', category: 'general' },
  { term: 'iv', plain: 'through a vein', definition: 'A medication route where medicine goes directly into a vein through a tube.', source_title: 'MedlinePlus — Medical Encyclopedia', source_url: 'https://medlineplus.gov/encyclopedia.html', category: 'general' },
  { term: 'im', plain: 'into a muscle', definition: 'A medication route where medicine is injected into a muscle.', source_title: 'MedlinePlus — Medical Encyclopedia', source_url: 'https://medlineplus.gov/encyclopedia.html', category: 'general' },
  { term: 'subcutaneous', plain: 'under the skin', definition: 'A medication route where medicine is injected just under the skin.', source_title: 'MedlinePlus — Medical Encyclopedia', source_url: 'https://medlineplus.gov/encyclopedia.html', category: 'general' },
  { term: 'hypertrophy', plain: 'enlargement of tissue', definition: 'An increase in the size of an organ or tissue due to growth of its cells.', source_title: 'MedlinePlus — Medical Encyclopedia', source_url: 'https://medlineplus.gov/encyclopedia.html', category: 'general' },
  { term: 'atrophy', plain: 'wasting away of tissue', definition: 'A decrease in size or wasting away of a body part or tissue.', source_title: 'MedlinePlus — Medical Encyclopedia', source_url: 'https://medlineplus.gov/encyclopedia.html', category: 'general' },
  { term: 'necrosis', plain: 'tissue death', definition: 'Death of cells or tissues in a living body.', source_title: 'MedlinePlus — Medical Encyclopedia', source_url: 'https://medlineplus.gov/encyclopedia.html', category: 'general' },
  { term: 'stenosis', plain: 'narrowing', definition: 'An abnormal narrowing of a passage in the body, such as a blood vessel or spine.', source_title: 'MedlinePlus — Medical Encyclopedia', source_url: 'https://medlineplus.gov/encyclopedia.html', category: 'general' },
  { term: 'occlusion', plain: 'blockage', definition: 'A complete or partial blockage of a passage, such as a blood vessel or tooth.', source_title: 'MedlinePlus — Medical Encyclopedia', source_url: 'https://medlineplus.gov/encyclopedia.html', category: 'general' },
  { term: 'effusion', plain: 'fluid buildup', definition: 'Fluid that collects in a body space, such as around the lungs or in a joint.', source_title: 'MedlinePlus — Medical Encyclopedia', source_url: 'https://medlineplus.gov/encyclopedia.html', category: 'general' },
  { term: 'lesion', plain: 'abnormal area of tissue', definition: 'An area of tissue that has been damaged or changed by disease or injury.', source_title: 'MedlinePlus — Medical Encyclopedia', source_url: 'https://medlineplus.gov/encyclopedia.html', category: 'general' },
  { term: 'nodule', plain: 'small lump', definition: 'A small, solid growth of tissue, usually less than 1 centimeter across.', source_title: 'MedlinePlus — Medical Encyclopedia', source_url: 'https://medlineplus.gov/encyclopedia.html', category: 'general' },
  { term: 'polyp', plain: 'small growth', definition: 'A small abnormal growth sticking out from a mucous membrane.', source_title: 'MedlinePlus — Medical Encyclopedia', source_url: 'https://medlineplus.gov/encyclopedia.html', category: 'general' },
  { term: 'exacerbation', plain: 'worsening of symptoms', definition: 'A sudden worsening of a chronic condition.', source_title: 'MedlinePlus — Medical Encyclopedia', source_url: 'https://medlineplus.gov/encyclopedia.html', category: 'general' },
  { term: 'remission', plain: 'symptoms are reduced or gone', definition: 'A period when the signs and symptoms of a disease decrease or disappear.', source_title: 'MedlinePlus — Medical Encyclopedia', source_url: 'https://medlineplus.gov/encyclopedia.html', category: 'general' },
  { term: 'ambulatory', plain: 'able to walk', definition: 'Able to walk and not confined to bed.', source_title: 'MedlinePlus — Medical Encyclopedia', source_url: 'https://medlineplus.gov/encyclopedia.html', category: 'general' },
  { term: 'afebrile', plain: 'no fever', definition: 'Having a normal body temperature, with no fever.', source_title: 'MedlinePlus — Medical Encyclopedia', source_url: 'https://medlineplus.gov/encyclopedia.html', category: 'symptom' },
  { term: 'euthyroid', plain: 'normal thyroid function', definition: 'Having normal thyroid hormone levels.', source_title: 'MedlinePlus — Thyroid Diseases', source_url: 'https://medlineplus.gov/thyroiddiseases.html', category: 'lab' },
];

const DICTIONARY_MAP = new Map(MEDICAL_DICTIONARY.map(e => [e.term.toLowerCase(), e]));

export function lookupTerm(term: string): MedicalTermEntry | null {
  const key = term.toLowerCase().trim();
  return DICTIONARY_MAP.get(key) ?? null;
}

// Regex to detect candidate difficult terms: words with Greek/Latin medical roots.
const TERM_PATTERN = new RegExp(
  '\\b(' + MEDICAL_DICTIONARY.map(e => e.term.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')).join('|') + ')\\b',
  'gi'
);

export interface DetectedTerm extends MedicalTermEntry {
  context: string;
}

export function detectMedicalTerms(text: string): DetectedTerm[] {
  const results: DetectedTerm[] = [];
  const seen = new Set<string>();
  let match: RegExpExecArray | null;
  TERM_PATTERN.lastIndex = 0;
  while ((match = TERM_PATTERN.exec(text)) !== null) {
    const matched = match[0].toLowerCase();
    if (seen.has(matched)) continue;
    seen.add(matched);
    const entry = DICTIONARY_MAP.get(matched);
    if (!entry) continue;
    const start = Math.max(0, match.index - 40);
    const end = Math.min(text.length, match.index + match[0].length + 40);
    results.push({ ...entry, context: text.slice(start, end).trim() });
  }
  return results;
}
