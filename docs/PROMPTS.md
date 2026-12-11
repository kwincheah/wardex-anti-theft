# Wardex — Model Prompts Reference

Extracted from source on 2026-12-01. The pipeline has two language-model steps; only the second one
uses a natural-language prompt, the first is a structured-questions API call.

| Stage | Component | Provider / model | Prompt surface |
|---|---|---|---|
| 1 | Pose + context objects + BoT-SORT + behaviour gate | local ONNX | none (no LLM) |
| 1.5 | **Decision Gate** (pre-filter) | Google `gemini-decision-1` (Gemini Decisions API) | structured `questions` object |
| 2 | **Cloud VLM audit** | Gemini / OpenAI / DeepSeek / Anthropic / OpenRouter / Ollama / LM Studio / custom | system + user prompt, strict JSON |

---

## 1. Stage 2 — Cloud VLM prompt

Source of truth: `ai_engine/vlm/prompt_builder.py` (used by `ai_engine/vlm/vlm_worker.py`).
An identical copy ships with the Apex plugin: `ApexVision/plugins/theft_recognition_plugin/vlm_core.py`.

### System prompt

```text
You are an objective retail CCTV reviewer. Judge strictly from what is visibly shown in the clip.

Rules:
- Only classify "high_risk_concealment_attempt" (confidence_score >= 0.65) when you clearly see a store item removed or held AND physically placed into a personal bag, pocket, or clothing without returning it or carrying it openly.
- Normal browsing, inspecting/returning items, placing items into a store basket/cart (including dark or low baskets near the floor), carrying items openly, using a phone/wallet/keys, paying at checkout, or unclear/occluded hand movement -> "regular_browsing" (confidence_score <= 0.40).
- Store staff restocking, organizing boxes/crates, or cleaning -> "staff_stocking" (staff_or_byob_indicator=true, confidence_score <= 0.15).
- Calibrate confidence_score as concealment probability (0.00-1.00). Never output >= 0.65 for "regular_browsing" or "staff_stocking".

Return ONLY strict JSON matching this schema:
{
  "person_detected": true,
  "object_seen_in_hand": "brief description of held item or none",
  "hand_target_area": "shelf | basket_or_cart | personal_bag | pocket_or_clothing | open_air | floor_or_out_of_frame | unclear",
  "item_removed_from_shelf": "yes | no | unclear",
  "visible_destination": "returned_to_shelf | store_basket_or_cart | personal_bag_or_clothing | carried_openly | unclear",
  "likely_personal_object": false,
  "staff_or_byob_indicator": false,
  "behavior_category": "high_risk_concealment_attempt | regular_browsing | staff_stocking",
  "confidence_score": 0.00,
  "justification": "Brief 1-2 sentence explanation of what is visibly seen."
}
```

### User prompt

```text
Review this ~10-second CCTV clip for shoplifting or concealment.
Track the main shopper's hands, whether any store item leaves a shelf/display, and its final destination (returned to shelf, store basket/cart, carried openly, or concealed into personal bag/pocket/clothing).
Evaluate objectively and return ONLY the JSON object.
```

### How it is sent

- System prompt → `systemInstruction` for Gemini, `system` message for OpenAI-compatible/Anthropic APIs.
- Media: native 10 s MP4 when `use_native_video` is on and the model supports it (Gemini / OpenRouter Gemini),
  otherwise up to `max_sequence_frames` (14) chronological key frames at `video_fps` (2.0).
- `media_resolution` (`low`/`medium`/`high`) and `thinking_level` are request parameters, not prompt text.
- `build_vlm_prompts(candidate)` deliberately ignores the Stage-1 candidate, so the prompt is unbiased by
  upstream metadata.
### Post-processing (4-fact audit consistency gate)

The JSON above is not trusted blindly. `evaluate_four_fact_verdict(verdict, alert_threshold_pct)` in the
Apex plugin (`plugins/theft_recognition_plugin/vlm_core.py`, surfaced via `vlm_audit_tool.py`) decides:

1. `SUPPRESSED_BY_VLM` — `behavior_category != "high_risk_concealment_attempt"` or
   `confidence_score * 100 < alert_threshold_pct` (default 65).
2. `SUPPRESSED_BY_4FACT` — any of:
   `visible_destination` ∈ {returned_to_shelf, store_basket_or_cart, carried_openly, unclear};
   `item_removed_from_shelf == "no"`; `likely_personal_object == true`; `staff_or_byob_indicator == true`;
   or `object_seen_in_hand` is a non-merchandise token (empty hand / none / bag / basket / cart /
   phone / wallet / cash / receipt / keys / glasses / unclear / obscured).
3. `ALERT` — otherwise; `justification` is then shown verbatim in the alert card ("AI AUDIT SUMMARY").

So the system prompt's JSON schema is the actual decision contract: every field feeds the gate.

---

## 2. Stage 1.5 — Decision Gate "prompt"

Source of truth: `ApexVision/apex_vision/core/decision_engine.py` (`DEFAULT_*`, `DecisionConfig.build_questions`),
node wrapper `ApexVision/apex_vision/tools/decision_gate.py`, wire config `ai_engine/config.py::DecisionGateConfig`.

There is no free-text prompt: the Gemini Decisions API takes `{model, input, questions}` where `input`
is the unbiased clip and `questions` is a structured object. Two questions are sent:

### Question 1 — `concealment_attempt` (type `noul`)

| Field | Default text |
|---|---|
| `instructions` | Does this video clip show a shopper concealing a store item into a personal bag, pocket, or clothing without returning it to the shelf or placing it into a store basket? |
| `criteria.true_description` | A store item is visibly taken or held and placed into a personal bag, pocket, or under clothing. |
| `criteria.false_description` | Normal shopping, inspecting and returning items, placing items into a store basket/cart, carrying items openly, handling personal phone/wallet, or unclear/occluded motion. |

### Question 2 — `suspicion_level` (type `score`)

| Field | Default text |
|---|---|
| `instructions` | Rate the likelihood of active shoplifting concealment visible in this video clip. |
| `criteria` (rubric, lowest → highest) | 1. Normal browsing, empty hands, or placing item in store basket/cart<br>2. Ambiguous or occluded hand movement near body with no clear item concealment<br>3. Store item held near personal bag or clothing with plausible concealment motion<br>4. Clear removal of store item and physical concealment into personal bag, pocket, or clothing |

### Request payload produced

```json
{
  "model": "gemini-decision-1",
  "input": [
    { "type": "video", "data": "<base64 mp4>", "mime_type": "video/mp4", "resolution": "low" }
  ],
  "questions": {
    "concealment_attempt": {
      "type": "noul",
      "instructions": "Does this video clip show a shopper concealing a store item into a personal bag, pocket, or clothing without returning it to the shelf or placing it into a store basket?",
      "criteria": {
        "true_description": "A store item is visibly taken or held and placed into a personal bag, pocket, or under clothing.",
        "false_description": "Normal shopping, inspecting and returning items, placing items into a store basket/cart, carrying items openly, handling personal phone/wallet, or unclear/occluded motion."
      }
    },
    "suspicion_level": {
      "type": "score",
      "instructions": "Rate the likelihood of active shoplifting concealment visible in this video clip.",
      "criteria": [
        "Normal browsing, empty hands, or placing item in store basket/cart",
        "Ambiguous or occluded hand movement near body with no clear item concealment",
        "Store item held near personal bag or clothing with plausible concealment motion",
        "Clear removal of store item and physical concealment into personal bag, pocket, or clothing"
      ]
    }
  }
}
```

### Escalation rule

`evaluate_decision_escalation()` escalates to Stage 2 when **any** configured question passes:

- `noul >= noul_threshold` (default `0.50`), or
- `score >= score_threshold` (default `1.50`), or
- a `choice` question returns one of `choice_positive_labels` with `confidence >= noul_threshold`.

On API error the gate returns `fail_open` (default `false` → drop the candidate).
`custom_questions_json` can replace the whole questions object (noul / choice / score) if a flow needs
something else; it is not exposed in the desktop UI.

---

## 3. Live configuration snapshot

From `runtime_data/cameras.json` (regenerated from the SQLite settings row on every save):

```json
"vlm": {
  "provider": "custom", "model_name": "", "base_url": "",
  "timeout_sec": 120, "media_resolution": "medium", "thinking_level": "minimal",
  "alert_threshold_pct": 65, "use_native_video": true,
  "video_fps": 2.0, "max_sequence_frames": 14,
  "decision_gate": {
    "enabled": false, "provider": "google", "model_name": "gemini-decision-1",
    "resolution": "low", "noul_threshold": 0.5, "score_threshold": 1.5, "fail_open": false,
    "noul_instructions": "Does this video clip show a shopper concealing a store item into a personal bag, pocket, or clothing without returning it to the shelf or placing it into a store basket?",
    "score_instructions": "Rate the likelihood of active shoplifting concealment visible in this video clip.",
    "score_rubric": []
  }
}
```

Notes: the gate is currently **off** (every Stage-1 candidate goes straight to Stage 2); `score_rubric` is
empty, so the engine falls back to the four default rubric levels (it requires at least two entries).
`cameras.json` also contains the model API key in plaintext because the Python engine needs it — keep the
file private (the SQLite copy is DPAPI-encrypted).

---

## 4. Where to change these

| What | Where |
|---|---|
| Alert threshold, native video, resolution, thinking, timeout | Admin Settings → **Cloud VLM** |
| Decision gate on/off, thresholds, instructions, rubric | Admin Settings → **Cloud VLM → Decision Gate** |
| Text of the Stage-2 system/user prompt | `ai_engine/vlm/prompt_builder.py` (and the mirrored `vlm_core.py` in the Apex plugin) |
| Decision-gate defaults & true/false criteria | `ApexVision/apex_vision/core/decision_engine.py` |
| Persistence path | SQLite `SETTINGS` → `CamerasJsonWriter` → `runtime_data/cameras.json` → engine |
