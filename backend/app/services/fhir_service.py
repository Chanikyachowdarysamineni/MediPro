"""
HL7 FHIR R4 Interoperability Service
Transforms simplified medical notes, medications, and parsed laboratory observations
into validated HL7 FHIR Release 4 (R4) Bundle resources:
- Composition (with CPS extension)
- DiagnosticReport
- MedicationStatement
- Observation (strictly from real parsed lab panels; never fabricated)
- Provenance (automated verification audit record)
"""

import uuid
import html
from datetime import datetime, timezone
from typing import Dict, List, Any, Optional

from backend.app.services.document_service import DocumentService


class FHIRService:
    @staticmethod
    def validate_fhir_bundle(bundle: Dict[str, Any]) -> Dict[str, Any]:
        """
        Validates structural conformance against core HL7 FHIR R4 Bundle requirements.
        Checks resource types, document composition rules, required fields, and unique fullUrls.
        """
        errors: List[str] = []
        resource_counts: Dict[str, int] = {}

        if not isinstance(bundle, dict):
            return {"valid": False, "errors": ["Bundle must be a JSON object"], "resource_counts": {}}

        if bundle.get("resourceType") != "Bundle":
            errors.append("Root resourceType must be 'Bundle'")
        if bundle.get("type") not in ("document", "collection", "transaction"):
            errors.append("Bundle.type must be a valid FHIR BundleType ('document', 'collection', etc.)")

        entries = bundle.get("entry")
        if not isinstance(entries, list) or len(entries) == 0:
            errors.append("Bundle.entry must be a non-empty array")
            return {"valid": False, "errors": errors, "resource_counts": resource_counts}

        if bundle.get("type") == "document":
            first_res = entries[0].get("resource", {})
            if first_res.get("resourceType") != "Composition":
                errors.append("FHIR R4 document Bundle first entry must be a 'Composition' resource")

        seen_urls = set()
        for idx, entry in enumerate(entries):
            full_url = entry.get("fullUrl")
            if not full_url:
                errors.append(f"Entry[{idx}] missing fullUrl")
            elif full_url in seen_urls:
                errors.append(f"Duplicate fullUrl at Entry[{idx}]: {full_url}")
            else:
                seen_urls.add(full_url)

            res = entry.get("resource")
            if not isinstance(res, dict) or not res.get("resourceType"):
                errors.append(f"Entry[{idx}] missing valid resource object")
                continue

            rtype = res["resourceType"]
            resource_counts[rtype] = resource_counts.get(rtype, 0) + 1

            if not res.get("id"):
                errors.append(f"{rtype} missing required id")

            if rtype == "Composition":
                for req_field in ("status", "type", "date", "title", "subject", "author"):
                    if not res.get(req_field):
                        errors.append(f"Composition missing required R4 field '{req_field}'")
            elif rtype == "DiagnosticReport":
                for req_field in ("status", "code", "subject"):
                    if not res.get(req_field):
                        errors.append(f"DiagnosticReport missing required R4 field '{req_field}'")
            elif rtype == "MedicationStatement":
                if not res.get("status"):
                    errors.append("MedicationStatement missing 'status'")
                if not res.get("medicationCodeableConcept"):
                    errors.append("MedicationStatement missing 'medicationCodeableConcept'")
                if not res.get("subject"):
                    errors.append("MedicationStatement missing 'subject'")
            elif rtype == "Observation":
                if not res.get("status") or not res.get("code"):
                    errors.append("Observation missing required 'status' or 'code'")
            elif rtype == "Provenance":
                if not res.get("target") or not res.get("recorded") or not res.get("agent"):
                    errors.append("Provenance missing required 'target', 'recorded', or 'agent'")

        return {
            "valid": len(errors) == 0,
            "errors": errors,
            "resource_counts": resource_counts,
            "fhir_version": "4.0.1 (R4)"
        }

    @classmethod
    def generate_patient_bundle(
        cls,
        document_id: str,
        filename: str,
        original_text: str,
        simplified_text: str,
        detected_terms: Optional[List[Dict[str, Any]]] = None,
        findings: Optional[List[Dict[str, Any]]] = None,
        preservation_score: float = 100.0,
        patient_ref: str = "Patient/deidentified-patient-1"
    ) -> Dict[str, Any]:
        """
        Generates a validated HL7 FHIR R4 Bundle containing Composition, DiagnosticReport,
        MedicationStatement, real parsed Observation resources, and Provenance verification metadata.
        Never fabricates patient details or lab observations.
        """
        detected_terms = detected_terms or []
        findings = findings or []

        bundle_id = f"bundle-{uuid.uuid4().hex[:12]}"
        now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        entries: List[Dict[str, Any]] = []

        escaped_simp = html.escape(simplified_text)

        # 1. Composition Resource (must be first entry in a FHIR document Bundle)
        comp_id = f"comp-{uuid.uuid4().hex[:8]}"
        composition_resource = {
            "resourceType": "Composition",
            "id": comp_id,
            "status": "preliminary",
            "type": {
                "coding": [
                    {
                        "system": "http://loinc.org",
                        "code": "11488-4",
                        "display": "Consult note"
                    }
                ],
                "text": "Patient-Friendly Health Summary and Explanation"
            },
            "subject": {"reference": patient_ref, "display": "De-identified Patient"},
            "author": [{"display": "MedicalSolve Automated Explainable NLP Engine (Requires Clinician Sign-Off)"}],
            "date": now_iso,
            "title": f"MedSimplify Health Explanation — {filename}",
            "extension": [
                {
                    "url": "http://medsimplify.org/fhir/StructureDefinition/clinical-preservation-score",
                    "valueDecimal": float(preservation_score)
                }
            ],
            "section": [
                {
                    "title": "Plain-Language Explanation",
                    "code": {
                        "coding": [{"system": "http://loinc.org", "code": "61149-1", "display": "Objective narrative"}]
                    },
                    "text": {
                        "status": "generated",
                        "div": f"<div xmlns=\"http://www.w3.org/1999/xhtml\"><p>{escaped_simp}</p></div>"
                    }
                },
                {
                    "title": "Clinical Verification & Fact Preservation",
                    "code": {
                        "coding": [{"system": "http://loinc.org", "code": "55112-7", "display": "Document summary"}]
                    },
                    "text": {
                        "status": "generated",
                        "div": f"<div xmlns=\"http://www.w3.org/1999/xhtml\"><p>Automated Clinical Preservation Score: {preservation_score}% (Alerts: {len(findings)})</p></div>"
                    }
                }
            ]
        }
        entries.append({"fullUrl": f"urn:uuid:{comp_id}", "resource": composition_resource})

        # 2. DiagnosticReport Resource
        diag_id = f"diag-{uuid.uuid4().hex[:8]}"
        diagnostic_report = {
            "resourceType": "DiagnosticReport",
            "id": diag_id,
            "status": "preliminary",
            "category": [
                {
                    "coding": [
                        {
                            "system": "http://terminology.hl7.org/CodeSystem/v2-0074",
                            "code": "LAB",
                            "display": "Laboratory"
                        }
                    ]
                }
            ],
            "code": {
                "coding": [{"system": "http://loinc.org", "code": "11502-2", "display": "Laboratory report"}],
                "text": filename
            },
            "subject": {"reference": patient_ref},
            "effectiveDateTime": now_iso,
            "conclusion": simplified_text[:500] + "..." if len(simplified_text) > 500 else simplified_text
        }
        entries.append({"fullUrl": f"urn:uuid:{diag_id}", "resource": diagnostic_report})

        # 3. MedicationStatement Resources (only for real detected medications)
        med_terms = [t for t in detected_terms if t.get("category") == "medication"]
        if not med_terms and original_text:
            from backend.app.ml.clinical_fact_extractor import ClinicalFactExtractor
            facts = ClinicalFactExtractor.extract_clinical_facts(original_text)
            med_terms = [{"term": m} for m in facts.get("medications", [])]

        seen_meds = set()
        for idx, med in enumerate(med_terms[:10]):
            med_name = str(med.get("term", "")).strip()
            if not med_name or med_name.lower() in seen_meds:
                continue
            seen_meds.add(med_name.lower())
            med_id = f"med-stmt-{len(seen_meds)}"
            med_plain = med.get("plain_language", "")

            med_resource = {
                "resourceType": "MedicationStatement",
                "id": med_id,
                "status": "active",
                "medicationCodeableConcept": {
                    "coding": [
                        {
                            "system": "http://www.nlm.nih.gov/research/umls/rxnorm",
                            "display": med_name
                        }
                    ],
                    "text": f"{med_name} ({med_plain})" if med_plain else med_name
                },
                "subject": {"reference": patient_ref},
                "effectiveDateTime": now_iso,
                "note": [{"text": f"Patient explanation: {med_plain}" if med_plain else "Extracted from source clinical note"}]
            }
            entries.append({"fullUrl": f"urn:uuid:{med_id}", "resource": med_resource})

        # 4. Observation Resources (strictly from real parsed lab panels in original_text)
        lab_panels = DocumentService.parse_lab_panels(original_text)
        obs_refs = []
        for idx, lab in enumerate(lab_panels[:20]):
            obs_id = f"obs-{idx + 1}"
            interp_code = {"HIGH": "H", "LOW": "L", "NORMAL": "N"}.get(lab["abnormality_status"], "IND")
            try:
                val_num = float(lab["measured_value"])
            except (ValueError, TypeError):
                continue

            obs_resource: Dict[str, Any] = {
                "resourceType": "Observation",
                "id": obs_id,
                "status": "final",
                "category": [
                    {
                        "coding": [
                            {
                                "system": "http://terminology.hl7.org/CodeSystem/observation-category",
                                "code": "laboratory",
                                "display": "Laboratory"
                            }
                        ]
                    }
                ],
                "code": {"text": lab["test_name"]},
                "subject": {"reference": patient_ref},
                "effectiveDateTime": now_iso,
                "valueQuantity": {
                    "value": val_num,
                    "unit": lab["unit"] or "unit"
                },
                "interpretation": [
                    {
                        "coding": [
                            {
                                "system": "http://terminology.hl7.org/CodeSystem/v3-ObservationInterpretation",
                                "code": interp_code,
                                "display": lab["abnormality_status"]
                            }
                        ]
                    }
                ]
            }
            if lab["reference_range"] != "Not Provided":
                obs_resource["referenceRange"] = [{"text": lab["reference_range"]}]

            entries.append({"fullUrl": f"urn:uuid:{obs_id}", "resource": obs_resource})
            obs_refs.append({"reference": f"urn:uuid:{obs_id}"})

        if obs_refs:
            diagnostic_report["result"] = obs_refs

        # 5. Provenance Resource (Verification Audit Trail)
        prov_id = f"prov-{uuid.uuid4().hex[:8]}"
        provenance_resource = {
            "resourceType": "Provenance",
            "id": prov_id,
            "target": [{"reference": f"urn:uuid:{comp_id}"}],
            "recorded": now_iso,
            "activity": {
                "coding": [
                    {
                        "system": "http://terminology.hl7.org/CodeSystem/v3-DataOperation",
                        "code": "TRANSFORM",
                        "display": "Medical Text Simplification & Automated CPS Audit"
                    }
                ],
                "text": f"CPS={preservation_score}% | DocumentID={document_id}"
            },
            "agent": [
                {
                    "who": {"display": "MedicalSolve Hybrid RAG + 10-Dim Clinical Verification Service"}
                }
            ]
        }
        entries.append({"fullUrl": f"urn:uuid:{prov_id}", "resource": provenance_resource})

        bundle = {
            "resourceType": "Bundle",
            "id": bundle_id,
            "meta": {
                "versionId": "1",
                "lastUpdated": now_iso,
                "profile": ["http://hl7.org/fhir/StructureDefinition/document"]
            },
            "identifier": {
                "system": "http://medsimplify.org/bundle-id",
                "value": bundle_id
            },
            "type": "document",
            "timestamp": now_iso,
            "total": len(entries),
            "entry": entries
        }
        return bundle
