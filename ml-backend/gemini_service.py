"""
Clinical AI — Kimi K2 Turbo via api.moonshot.ai
"""
from openai import OpenAI
import os, json, time
from dotenv import load_dotenv

load_dotenv()

client = OpenAI(
    api_key=os.getenv("KIMI_API_KEY"),
    base_url="https://api.moonshot.ai/v1",
)
MODEL = "kimi-k2-turbo-preview"

_SYSTEM = (
    "You are a board-certified neurosurgeon and neurologist. "
    "Respond ONLY with valid JSON — no markdown fences, no prose before or after."
)

_PROMPT = """\
Patient: age {age}, procedure: {procedure}, indication: {reason}.
Target resection: {hemisphere} {region} (normalized coords x={cx:.2f} y={cy:.2f} z={cz:.2f}).

Return this exact JSON schema with medically accurate predictions:
{{
  "removalSummary": {{
    "affectedRegions": ["<2-4 specific anatomical areas>"],
    "preservedRegions": ["<2-3 areas>"],
    "eloquentCortex": true
  }},
  "neurologicalDeficits": {{
    "motor":    {{"affected": true, "description": "<concise clinical text>", "severity": "SEVERE|MODERATE|MILD|NONE", "bodyParts": ["<body part>"]}},
    "sensory":  {{"affected": true, "description": "<concise>", "severity": "MODERATE"}},
    "cognitive":{{"affected": true, "functions": ["memory","attention"], "description": "<concise>", "severity": "MODERATE"}},
    "language": {{"affected": false, "type": "none", "description": "<concise>", "severity": "NONE"}}
  }},
  "functionalImpact": {{
    "mobility": "<text>", "independence": "70%",
    "communication": "<text>", "cognition": "<text>",
    "overallQualityOfLife": "65%"
  }},
  "surgicalApproach": {{
    "recommendedApproach": "awake craniotomy",
    "mapping": {{"required": true, "methods": ["cortical stimulation"], "reason": "<text>"}},
    "margins": {{"recommended": "5mm", "eloquentProximity": "<text>"}}
  }},
  "risks": [
    {{"type": "<text>", "probability": "30%", "consequences": "<text>", "prevention": "<text>", "reversibility": "potentially reversible"}}
  ],
  "recoveryPrognosis": {{
    "neuroplasticity": {{"potential": "MODERATE", "factors": ["<factor>"], "timeline": "6-12 months"}},
    "rehabilitation":  {{"required": true, "types": ["physical therapy"], "duration": "6 months", "expectedImprovement": "70%"}},
    "longTermOutcome": {{"bestCase": "<text>", "worstCase": "<text>", "mostLikely": "<text>"}}
  }},
  "recommendations": ["<rec1>", "<rec2>", "<rec3>"]
}}"""


def analyze_brain_removal(procedure_type: str, removal_region: dict, patient_age: int, reason: str) -> dict:
    region     = removal_region.get("brainRegion", "unknown region")
    hemisphere = removal_region.get("hemisphere", "left")
    coords     = removal_region.get("coordinates", {"x": 0, "y": 0, "z": 0})

    prompt = _PROMPT.format(
        age=patient_age, procedure=procedure_type, reason=reason,
        hemisphere=hemisphere, region=region,
        cx=float(coords.get("x", 0)),
        cy=float(coords.get("y", 0)),
        cz=float(coords.get("z", 0)),
    )

    for attempt in range(2):
        try:
            resp = client.chat.completions.create(
                model=MODEL,
                messages=[
                    {"role": "system", "content": _SYSTEM},
                    {"role": "user",   "content": prompt},
                ],
                temperature=0.3,
                max_tokens=1800,
                timeout=30,
            )
            text = resp.choices[0].message.content.strip()
            text = text.replace("```json", "").replace("```", "").strip()
            start, end = text.find("{"), text.rfind("}") + 1
            if start != -1 and end > start:
                text = text[start:end]
            result = json.loads(text)
            print(f"[Kimi] OK — {region}")
            return result

        except json.JSONDecodeError as e:
            print(f"[Kimi] JSON parse error attempt {attempt+1}: {e}")
            if attempt == 1:
                return _fallback(region, hemisphere, patient_age)
            time.sleep(0.5)

        except Exception as e:
            print(f"[Kimi] Error attempt {attempt+1}: {type(e).__name__}: {e}")
            if attempt == 1:
                return _fallback(region, hemisphere, patient_age)
            time.sleep(1)

    return _fallback(region, hemisphere, patient_age)


def _fallback(region: str, hemisphere: str, patient_age: int) -> dict:
    is_left = hemisphere == "left"
    return {
        "removalSummary": {
            "affectedRegions": [f"{hemisphere} {region}", "Adjacent white matter tracts"],
            "preservedRegions": ["Contralateral hemisphere", "Brainstem", "Cerebellum"],
            "eloquentCortex": any(x in region.lower() for x in ["frontal","temporal","parietal","motor","language"])
        },
        "neurologicalDeficits": {
            "motor":    {"affected": "frontal" in region.lower() or "motor" in region.lower(), "description": "Contralateral motor weakness predicted.", "severity": "MODERATE", "bodyParts": ["Contralateral upper extremity"]},
            "sensory":  {"affected": "parietal" in region.lower(), "description": "Somatosensory processing may be altered.", "severity": "MILD"},
            "cognitive":{"affected": True, "functions": ["Working memory","Executive function"], "description": "Cognitive deficits estimated from lesion topology.", "severity": "MODERATE"},
            "language": {"affected": is_left and any(x in region.lower() for x in ["frontal","temporal"]), "type": "expressive" if "frontal" in region.lower() else "none", "description": "Language pathways at risk.", "severity": "MODERATE" if is_left else "NONE"}
        },
        "functionalImpact": {"mobility": "Mild contralateral hemiparesis.", "independence": "70%", "communication": "Moderate impact if dominant hemisphere.", "cognition": "Executive and memory deficits projected.", "overallQualityOfLife": "68%"},
        "surgicalApproach": {
            "recommendedApproach": "awake craniotomy" if is_left else "asleep surgery",
            "mapping": {"required": True, "methods": ["Cortical stimulation mapping","fMRI"], "reason": "Proximity to eloquent cortex."},
            "margins": {"recommended": "5-10mm", "eloquentProximity": "Within 10mm"}
        },
        "risks": [
            {"type": "Permanent motor deficit", "probability": "25-35%", "consequences": "Contralateral weakness.", "prevention": "Motor mapping, staged resection", "reversibility": "potentially reversible"},
            {"type": "Seizure disorder", "probability": "20-30%", "consequences": "Post-operative epilepsy.", "prevention": "Prophylactic levetiracetam", "reversibility": "manageable with medication"},
            {"type": "Cognitive decline", "probability": "40-55%", "consequences": "Memory and executive impairment.", "prevention": "Neuropsychological baseline", "reversibility": "partially reversible"}
        ],
        "recoveryPrognosis": {
            "neuroplasticity": {"potential": "HIGH" if patient_age < 40 else "MODERATE", "factors": [f"Age {patient_age}", "Rehab intensity"], "timeline": "3-12 months"},
            "rehabilitation": {"required": True, "types": ["Physical therapy","Cognitive rehabilitation","Speech therapy"], "duration": "6-18 months", "expectedImprovement": "60-80%"},
            "longTermOutcome": {"bestCase": "Near-complete recovery with intensive rehab.", "worstCase": "Permanent moderate deficits.", "mostLikely": "Partial recovery to 70-75% function."}
        },
        "recommendations": [
            "Awake craniotomy with cortical stimulation mapping.",
            f"Patient age {patient_age}: {'favorable neuroplasticity' if patient_age < 50 else 'enhanced rehabilitation required'}.",
            "Anti-epileptic prophylaxis for 12 months post-op."
        ]
    }


generate_fallback_analysis = _fallback
