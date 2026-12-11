"""Objective retail CCTV audit prompt builder for multi-frame / video VLM verification."""
from __future__ import annotations

from typing import Any, Dict, Tuple


SYSTEM_PROMPT = """You are an objective retail CCTV reviewer. Judge strictly from what is visibly shown in the clip.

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
}"""

USER_PROMPT = (
    "Review this ~10-second CCTV clip for shoplifting or concealment.\n"
    "Track the main shopper's hands, whether any store item leaves a shelf/display, and its final destination "
    "(returned to shelf, store basket/cart, carried openly, or concealed into personal bag/pocket/clothing).\n"
    "Evaluate objectively and return ONLY the JSON object."
)


def build_vlm_prompts(candidate: Dict[str, Any]) -> Tuple[str, str]:
    _ = candidate
    return SYSTEM_PROMPT, USER_PROMPT
