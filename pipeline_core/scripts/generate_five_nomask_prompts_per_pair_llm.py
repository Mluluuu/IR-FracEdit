#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

project_root_for_import = Path(__file__).resolve().parents[2]

MAX_CLIP_TOKENS = 77
UNKNOWN_TEXT = {"", "unknown", "unk", "none", "null", "nan", "n/a", "na"}
COMPASS_NAMES = {
    "N": "north",
    "NE": "northeast",
    "E": "east",
    "SE": "southeast",
    "S": "south",
    "SW": "southwest",
    "W": "west",
    "NW": "northwest",
}
COUNT_WORDS = {
    1: ("one", "single", "a"),
    2: ("two", "pair"),
    3: ("three",),
    4: ("four",),
    5: ("five",),
    6: ("six",),
    7: ("seven",),
    8: ("eight",),
    9: ("nine",),
    10: ("ten",),
}
MASK_FORBIDDEN = re.compile(
    r"\b(mask|masked|masking|roi|marked region|marked area|selected region|"
    r"selected area|within the region|in the region|defined mask|indicated mask)\b",
    re.I,
)
FRACTURE_COUNT_PAT = re.compile(
    r"\b(one|two|three|four|five|six|seven|eight|nine|ten|\d+)\b"
    r"\s+(?:(?:distinct|visible|separate)\s+)?fractur",
    re.I,
)


def load_api_config(config_path: Path) -> Dict[str, str]:
    cfg: Dict[str, Any] = {}
    if config_path.exists():
        cfg = json.loads(config_path.read_text(encoding="utf-8"))
        if not isinstance(cfg, dict):
            raise ValueError(f"API config must be a JSON object: {config_path}")

    def _get(*names: str) -> str:
        for name in names:
            value = cfg.get(name)
            if isinstance(value, str) and value.strip():
                return value.strip()
        return ""

    api_base = (
        _get("api_base", "base_url", "openai_base_url")
        or os.environ.get("LLM_API_BASE")
        or os.environ.get("OPENAI_BASE_URL")
        or "https://api.moonshot.cn/v1"
    )
    api_key = (
        _get("api_key", "key", "openai_api_key")
        or os.environ.get("LLM_API_KEY")
        or os.environ.get("OPENAI_API_KEY")
        or ""
    )
    model = _get("model", "model_name") or os.environ.get("LLM_MODEL") or "moonshot-v1-8k"
    return {"api_base": api_base, "api_key": api_key, "model": model}


def is_known_text(v: Any) -> bool:
    if v is None:
        return False
    if not isinstance(v, str):
        return True
    return v.strip().lower() not in UNKNOWN_TEXT


def norm_text(v: Any) -> str:
    if not isinstance(v, str):
        return str(v)
    return v.strip().lower().replace("_", " ")


def angle_bucket(deg: float) -> str:
    x = float(deg)
    d_end = min(x, 180.0 - x)
    if d_end < 30.0:
        return "low-angle"
    if d_end < 60.0:
        return "moderate-angle"
    return "high-angle"


def angle_fuzzy(deg: float) -> Dict[str, str]:
    d_raw = float(deg)
    d5 = int(round(d_raw / 5.0) * 5)
    d5 = max(0, min(180, d5))
    low = max(0, d5 - 5)
    high = min(180, d5 + 5)
    return {
        "approx": f"around {d5} degrees",
        "range": f"{low}-{high} degrees",
        "bucket": angle_bucket(d_raw),
        "degrees_rounded_5": d5,
    }


def aperture_bin(v: Any) -> str | None:
    if not isinstance(v, (int, float)):
        return None
    x = float(v)
    if x < 3.0:
        return "narrow aperture"
    if x < 6.0:
        return "medium aperture"
    return "wide aperture"


def summarize_instance(inst: Dict[str, Any]) -> Dict[str, Any]:
    attrs = inst.get("attrs") or {}
    analysis = attrs.get("fracture_analysis") or {}
    semantic = analysis.get("semantic_labels") or {}
    out: Dict[str, Any] = {}

    continuity = semantic.get("continuity", analysis.get("continuity", attrs.get("continuity")))
    if is_known_text(continuity):
        out["continuity"] = norm_text(continuity)

    width = semantic.get("normal_mean_width_px")
    if is_known_text(width):
        width_name = norm_text(width)
        out["aperture"] = {
            "narrow": "narrow aperture",
            "medium": "medium aperture",
            "wide": "wide aperture",
        }.get(width_name, f"{width_name} aperture")

    dip_class = semantic.get("apparent_dip_px_deg")
    if is_known_text(dip_class):
        out["dip_class"] = norm_text(dip_class)

    dip_angle = analysis.get("apparent_dip_px_deg", attrs.get("fit_angle_deg"))
    if isinstance(dip_angle, (int, float)):
        out["dip_angle"] = angle_fuzzy(float(dip_angle))

    direction = semantic.get("relative_dip_direction_deg")
    direction_angle = analysis.get("relative_dip_direction_deg")
    if is_known_text(direction) or isinstance(direction_angle, (int, float)):
        direction_spec: Dict[str, Any] = {}
        if is_known_text(direction):
            compass = str(direction).strip().upper()
            direction_spec["direction"] = COMPASS_NAMES.get(compass, norm_text(direction))
        if isinstance(direction_angle, (int, float)):
            rounded = int(round(float(direction_angle) / 5.0) * 5) % 360
            direction_spec["approx"] = f"around {rounded} degrees"
            direction_spec["degrees_rounded_5"] = rounded
        out["dip_direction"] = direction_spec

    return out


def selected_instances_from_meta(meta: Dict[str, Any]) -> List[Dict[str, Any]]:
    attrs = meta.get("attrs")
    if isinstance(attrs, dict) and attrs:
        return [{"attrs": attrs}]
    if isinstance(attrs, list) and attrs:
        return [{"attrs": item if isinstance(item, dict) else {}} for item in attrs]
    return meta.get("fracture_instances") or []


def export_attrs(instances: List[Dict[str, Any]]) -> Dict[str, Any] | List[Dict[str, Any]]:
    attrs = [(inst.get("attrs") or {}) for inst in instances]
    return attrs[0] if len(attrs) == 1 else attrs


def _post_json(url: str, payload: Dict[str, Any], headers: Dict[str, str], timeout_s: int) -> Dict[str, Any]:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url=url, data=data, headers=headers, method="POST")
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        body = resp.read().decode("utf-8")
    return json.loads(body)


def _extract_text(resp: Dict[str, Any]) -> str:
    choices = resp.get("choices") or []
    if not choices:
        return ""
    msg = choices[0].get("message") or {}
    content = msg.get("content")
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts = []
        for c in content:
            if isinstance(c, dict) and c.get("type") == "text":
                parts.append(str(c.get("text") or ""))
        return "".join(parts).strip()
    return ""


def _extract_json_obj(text: str) -> Dict[str, Any]:
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```[a-zA-Z]*\n?", "", text)
        text = re.sub(r"\n?```$", "", text)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    start = text.find("{")
    if start < 0:
        raise json.JSONDecodeError("No JSON object start found", text, 0)
    depth = 0
    in_str = False
    esc = False
    end = -1
    for i, ch in enumerate(text[start:], start=start):
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                end = i + 1
                break
    if end < 0:
        raise json.JSONDecodeError("No complete JSON object found", text, start)
    return json.loads(text[start:end])


def load_clip_tokenizer(tokenizer_path: Optional[str] = None):
    try:
        from transformers import CLIPTokenizer
    except ImportError as exc:
        raise RuntimeError("transformers is required for CLIP token length validation.") from exc

    if tokenizer_path:
        return CLIPTokenizer.from_pretrained(tokenizer_path)
    default = project_root_for_import / "runs/instruct_pix2pix/run_nomask/tokenizer"
    if default.exists():
        return CLIPTokenizer.from_pretrained(str(default))
    return CLIPTokenizer.from_pretrained("openai/clip-vit-large-patch14")


def clip_token_len(tokenizer, text: str) -> int:
    return len(tokenizer(text, add_special_tokens=True)["input_ids"])


def build_indexed_fracture_spec(instance_summaries: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    spec: List[Dict[str, Any]] = []
    for i, summary in enumerate(instance_summaries, start=1):
        item: Dict[str, Any] = {"index": i}
        item.update(summary)
        spec.append(item)
    return spec


def _count_phrase(n: int) -> str:
    words = {
        1: "one fracture",
        2: "two fractures",
        3: "three fractures",
        4: "four fractures",
        5: "five fractures",
        6: "six fractures",
        7: "seven fractures",
        8: "eight fractures",
        9: "nine fractures",
        10: "ten fractures",
    }
    return words.get(n, f"{n} fractures")


def choose_random_prompt(prompts: List[str], pair_id: str, seed: int) -> str:
    if not prompts:
        return ""
    rng = random.Random(f"{seed}:{pair_id}")
    return prompts[rng.randrange(len(prompts))]


def _semantic_keywords(summary: Dict[str, Any]) -> List[str]:
    keywords: List[str] = []
    continuity = summary.get("continuity")
    if isinstance(continuity, str) and continuity.strip():
        keywords.append(continuity.replace("_", " ").replace("-", " "))

    aperture = summary.get("aperture")
    if isinstance(aperture, str):
        for word in ("narrow", "medium", "wide"):
            if word in aperture:
                keywords.append(word)

    angle = summary.get("dip_angle")
    if isinstance(angle, dict):
        approx = angle.get("approx")
        if isinstance(approx, str) and approx.strip():
            keywords.append(approx)

    dip_class = summary.get("dip_class")
    if isinstance(dip_class, str) and dip_class.strip():
        keywords.append(dip_class.replace("_", " "))

    direction = summary.get("dip_direction")
    if isinstance(direction, dict):
        direction_name = direction.get("direction")
        if isinstance(direction_name, str) and direction_name.strip():
            keywords.append(direction_name)
    return keywords


def _keyword_in_text(keyword: str, text: str) -> bool:
    norm_kw = keyword.lower().replace("_", " ").replace("-", " ")
    norm_text = text.lower().replace("_", " ").replace("-", " ")
    return norm_kw in norm_text


def _trim_to_token_limit(text: str, tokenizer, max_tokens: int = MAX_CLIP_TOKENS) -> str:
    candidate = re.sub(r"\s+", " ", text).strip()
    if clip_token_len(tokenizer, candidate) <= max_tokens:
        return candidate
    words = candidate.split()
    while len(words) > 6:
        words = words[:-1]
        candidate = " ".join(words).rstrip(".,;:") + "."
        if clip_token_len(tokenizer, candidate) <= max_tokens:
            return candidate
    return candidate


def _attribute_fragments(spec: Dict[str, Any]) -> Dict[str, str]:
    fragments: Dict[str, str] = {}
    continuity = spec.get("continuity")
    if isinstance(continuity, str) and continuity.strip():
        fragments["continuity"] = continuity.replace("_", "-").replace("semi-continuous", "partly continuous")
    aperture = spec.get("aperture")
    if isinstance(aperture, str) and aperture.strip():
        fragments["aperture"] = aperture

    dip_class = spec.get("dip_class")
    angle = spec.get("dip_angle")
    dip_style = ""
    if isinstance(dip_class, str) and dip_class.strip():
        dip_name = dip_class.replace("_", " ").replace("-", " ")
        if "horizontal" in dip_name:
            dip_style = "nearly horizontal"
        elif "low angle" in dip_name:
            dip_style = "gently dipping"
        elif "high angle" in dip_name:
            dip_style = "steeply dipping"
    dip_approx = ""
    if isinstance(angle, dict):
        approx = angle.get("approx")
        if isinstance(approx, str) and approx.strip():
            dip_approx = approx
    if dip_style and dip_approx:
        fragments["dip"] = f"{dip_style} at {dip_approx}"
    elif dip_style:
        fragments["dip"] = dip_style
    elif dip_approx:
        fragments["dip"] = f"dipping at {dip_approx}"

    direction = spec.get("dip_direction")
    if isinstance(direction, dict):
        direction_name = direction.get("direction")
        approx = direction.get("approx")
        direction_parts = [
            str(x).strip()
            for x in (direction_name, approx)
            if isinstance(x, str) and x.strip()
        ]
        if direction_parts:
            fragments["direction"] = "dipping toward the " + " at ".join(direction_parts)
    return fragments


def _ordered_detail_keys(available: List[str], detail_level: int, salt: str) -> List[str]:
    priority_by_level = {
        1: ["aperture", "dip", "direction", "continuity"],
        2: ["dip", "direction", "aperture", "continuity"],
        3: ["direction", "continuity", "dip", "aperture"],
        4: ["continuity", "aperture", "direction", "dip"],
        5: ["dip", "direction", "aperture", "continuity"],
    }
    target_count = {1: 2, 2: 3, 3: 3, 4: 4, 5: 4}.get(detail_level, 4)
    base = [key for key in priority_by_level.get(detail_level, available) if key in available]
    base.extend(key for key in available if key not in base)
    chosen = base[: min(target_count, len(base))]
    rng = random.Random(f"{salt}:{detail_level}")
    rng.shuffle(chosen)
    if len(chosen) > 1:
        shift = (detail_level - 1) % len(chosen)
        chosen = chosen[shift:] + chosen[:shift]
    return chosen


def _compact_fracture_desc(spec: Dict[str, Any], detail_level: int, salt: str = "") -> str:
    fragments = _attribute_fragments(spec)
    keys = _ordered_detail_keys(list(fragments), detail_level, salt or str(spec.get("index", "")))
    parts = [fragments[key] for key in keys]
    return ", ".join(parts) if parts else "fracture"


def build_template_nomask_prompts(
    fracture_count: int,
    fracture_spec: List[Dict[str, Any]],
    tokenizer,
) -> List[str]:
    if fracture_count == 1:
        spec = fracture_spec[0]
        continuity = str(spec.get("continuity") or "").replace("_", "-")
        continuity = continuity.replace("semi-continuous", "partly continuous")
        aperture = str(spec.get("aperture") or "")
        dip_class = str(spec.get("dip_class") or "").replace("_", " ").replace("-", " ")
        if "high angle" in dip_class:
            dip_style = "at a steep angle"
            dip_adverb = "steeply"
        elif "low angle" in dip_class:
            dip_style = "at a gentle angle"
            dip_adverb = "gently"
        else:
            dip_style = "at a near-horizontal angle"
            dip_adverb = "nearly horizontally"
        dip_angle = spec.get("dip_angle") or {}
        dip_approx = str(dip_angle.get("approx") or "")
        direction = spec.get("dip_direction") or {}
        direction_name = str(direction.get("direction") or "")
        direction_approx = str(direction.get("approx") or "")

        continuity_prefix = f"{continuity} " if continuity else ""
        aperture_clause = f" with a {aperture}" if aperture else ""
        direction_clause = f" toward the {direction_name}" if direction_name else ""
        azimuth_clause = f" with an azimuth of {direction_approx}" if direction_approx else ""
        dip_numeric_clause = f" with a dip angle of {dip_approx}" if dip_approx else ""
        prompts = [
            f"Generate a {continuity_prefix}natural fracture{aperture_clause}, dipping {dip_adverb}.",
            f"Add a natural fracture{aperture_clause} that dips{direction_clause} {dip_style}.",
            f"Create one {continuity_prefix}fracture dipping{direction_clause}{dip_numeric_clause}.",
            f"Introduce a natural {continuity_prefix}fracture{aperture_clause}, dipping{direction_clause} {dip_style}{azimuth_clause}.",
            f"Edit the image to contain a {continuity_prefix}natural fracture{aperture_clause}, dipping{direction_clause}{dip_numeric_clause}.",
        ]
        return [_trim_to_token_limit(text, tokenizer) for text in prompts]

    count_phrase = _count_phrase(fracture_count)
    openers = [
        f"Add {count_phrase}",
        f"Introduce {count_phrase}",
        f"Edit the image to show {count_phrase}",
        f"Enhance {count_phrase} in the image",
        f"Render {count_phrase}",
    ]

    prompts: List[str] = []
    for level, opener in enumerate(openers, start=1):
        detail = level
        if fracture_count > 3:
            detail = min(detail, 3)
        if fracture_count == 1:
            desc = _compact_fracture_desc(fracture_spec[0], detail, f"single:{level}")
            text = f"{opener} with {desc}."
        elif fracture_count <= 3:
            chunks = []
            for spec in fracture_spec:
                index = spec["index"]
                desc = _compact_fracture_desc(spec, detail, f"multi:{level}:{index}")
                chunks.append(f"fracture {index}: {desc}")
            text = f"{opener}: " + "; ".join(chunks) + "."
        else:
            chunks = []
            for spec in fracture_spec:
                index = spec["index"]
                desc = _compact_fracture_desc(spec, detail, f"compact:{level}:{index}")
                chunks.append(f"F{index} {desc}")
            text = f"{opener} with traits " + ", ".join(chunks) + "."
        prompts.append(_trim_to_token_limit(text, tokenizer))
    return prompts


def validate_prompt(
    prompt: str,
    fracture_count: int,
    instance_summaries: List[Dict[str, Any]],
    tokenizer,
) -> Tuple[bool, str]:
    text = re.sub(r"\s+", " ", prompt).strip()
    if not text:
        return False, "empty prompt"

    if MASK_FORBIDDEN.search(text):
        return False, "contains mask/region wording"

    tok_len = clip_token_len(tokenizer, text)
    if tok_len > MAX_CLIP_TOKENS:
        return False, f"token length {tok_len} > {MAX_CLIP_TOKENS}"

    pl = text.lower()
    normalized = pl.replace("_", " ").replace("-", " ")
    if re.search(r"\b(?:conductive|conductivity|resistive|resistivity)\b", normalized):
        return False, "must not describe conductivity/resistivity"
    awkward_phrases = (
        "discontinuous continuity",
        "continuous continuity",
        "semi continuous continuity",
        "wide width",
        "medium width",
        "narrow width",
        "dip class",
        "high angle fracture",
        "low angle fracture",
        "dip direction",
        "with steeply dipping",
        "with gently dipping",
        "with nearly horizontal",
        "with dipping toward",
        "fracture with continuous",
        "fracture with discontinuous",
        "fracture with partly continuous",
    )
    found_awkward = [phrase for phrase in awkward_phrases if phrase in normalized]
    if found_awkward:
        return False, f"contains unnatural attribute wording: {found_awkward}"
    direction_abbreviations = re.findall(r"\b(?:N|NE|E|SE|S|SW|W|NW)\b", text)
    if direction_abbreviations:
        return False, f"uses abbreviated dip direction: {direction_abbreviations}"
    matches = [m.group(1).lower() for m in FRACTURE_COUNT_PAT.finditer(pl)]
    numeric_matches: List[int] = []
    for m in matches:
        if m.isdigit():
            numeric_matches.append(int(m))
        else:
            word_to_num = {w: n for n, words in COUNT_WORDS.items() for w in words}
            if m in word_to_num:
                numeric_matches.append(word_to_num[m])

    if fracture_count == 1:
        if numeric_matches and any(x != 1 for x in numeric_matches):
            return False, f"expected 1 fracture, found counts {numeric_matches}"
        if re.search(r"\b(two|three|four|five|six|seven|eight|nine|ten)\b.*\bfractur", pl):
            return False, "mentions multiple fractures but only one exists"
    else:
        if not numeric_matches:
            return False, f"expected explicit count {fracture_count}, none found"
        if fracture_count not in numeric_matches:
            return False, f"expected count {fracture_count}, found {numeric_matches}"

    if fracture_count == 1:
        keywords = _semantic_keywords(instance_summaries[0])
        missing = [kw for kw in keywords if not _keyword_in_text(kw, pl)]
        if keywords and len(keywords) == len(missing):
            return False, f"missing key attributes: {missing[:4]}"
    else:
        for summary in instance_summaries:
            keywords = _semantic_keywords(summary)
            if not keywords:
                continue
            if not any(_keyword_in_text(kw, pl) for kw in keywords[:2]):
                return False, f"missing attributes for fracture: {keywords[:3]}"

    supplied_angles: set[int] = set()
    for summary in instance_summaries:
        dip_angle = summary.get("dip_angle")
        if isinstance(dip_angle, dict) and isinstance(dip_angle.get("degrees_rounded_5"), int):
            supplied_angles.add(int(dip_angle["degrees_rounded_5"]))
        direction = summary.get("dip_direction")
        if isinstance(direction, dict) and isinstance(direction.get("degrees_rounded_5"), int):
            supplied_angles.add(int(direction["degrees_rounded_5"]))
        dip_class = str(summary.get("dip_class") or "").replace("_", " ").replace("-", " ")
        if "high angle" in dip_class and (
            "low angle" in normalized
            or "moderate angle" in normalized
            or "gentle angle" in normalized
            or "gently dipping" in normalized
            or "near horizontal" in normalized
        ):
            return False, f"contradicts semantic dip class {dip_class}"
        if "low angle" in dip_class and (
            "high angle" in normalized
            or "moderate angle" in normalized
            or "steep angle" in normalized
            or "steeply dipping" in normalized
        ):
            return False, f"contradicts semantic dip class {dip_class}"
        if "horizontal" in dip_class and any(
            phrase in normalized
            for phrase in (
                "low angle",
                "moderate angle",
                "high angle",
                "steep angle",
                "steeply dipping",
                "gentle angle",
                "gently dipping",
            )
        ):
            return False, f"contradicts semantic dip class {dip_class}"

    mentioned_angles = {
        int(value)
        for value in re.findall(r"\b(\d{1,3})\s*(?:degrees?|°)", text, flags=re.I)
    }
    unexpected_angles = sorted(mentioned_angles - supplied_angles)
    if unexpected_angles:
        return False, f"uses angles not supplied by meta: {unexpected_angles}"

    return True, "ok"


def _extract_prompts(text: str) -> List[str]:
    prompts: List[str] = []
    try:
        obj = _extract_json_obj(text)
        for key in ["prompts", "prompt_list", "edit_prompts_5_nomask", "results", "output"]:
            v = obj.get(key)
            if isinstance(v, list):
                prompts = [str(x) for x in v if isinstance(x, str) and str(x).strip()]
                if prompts:
                    break
    except Exception:  # noqa: BLE001
        prompts = []

    if not prompts:
        lines = [re.sub(r"^\s*\d+[).:\-]\s*", "", x).strip() for x in text.splitlines()]
        prompts = [x for x in lines if x]
    cleaned = []
    for p in prompts:
        s = re.sub(r"\s+", " ", p).strip()
        s = re.sub(r"^\s*\d+[).:\-]\s*", "", s).strip()
        if s:
            cleaned.append(s)
    return cleaned


def llm_generate_nomask_prompts(
    api_base: str,
    api_key: str,
    model: str,
    pair_id: str,
    fracture_count: int,
    fracture_spec: List[Dict[str, Any]],
    timeout_s: int,
    temperature: float,
    tokenizer,
    validation_feedback: str = "",
) -> List[str]:
    url = api_base.rstrip("/") + "/chat/completions"
    sys_prompt = (
        "You are an expert dataset prompt writer for geological fracture image editing. "
        "Write fluent, natural instructions, not mechanical attribute lists. "
        "Preferred style: 'Generate a continuous natural fracture with a "
        "narrow aperture, dipping toward the northeast at a steep angle.'"
    )
    count_hint = _count_phrase(fracture_count)
    user_prompt = (
        "Generate EXACTLY 5 English image-editing prompts for ONE fracture sample.\n"
        "The 5 prompts must differ in detail level, not just wording:\n"
        "- prompt1: concise, count plus the most salient fracture traits.\n"
        "- prompt2: basic, mention count and two or three core traits.\n"
        "- prompt3: medium, include count plus most available traits.\n"
        "- prompt4: rich, include all available traits in a natural sentence.\n"
        "- prompt5: most descriptive, include all available traits with fuzzy angle wording when available.\n\n"
        "Hard constraints:\n"
        f"1) There are EXACTLY {fracture_count} fracture(s). Every prompt MUST state this count explicitly "
        f"(e.g. '{count_hint}'). Never invent a different count.\n"
        "2) Use ONLY the attributes listed in fracture_spec below. Do NOT invent or change attributes.\n"
        "3) Vary both sentence structure and attribute order across the 5 prompts.\n"
        "4) For multiple fractures, describe each fracture's attributes clearly; merge shared traits when possible.\n"
        "5) Do NOT mention mask, ROI, marked region, selected area, or any spatial region constraint.\n"
        "6) Do NOT mention image id / patch id / sample id / well info.\n"
        "7) Preserve semantic_labels for width, dip class, dip direction, and continuity. "
        "When using numeric dip or dip-direction angles, use ONLY the supplied rounded values; "
        "all numeric angles are rounded to the nearest 5 degrees.\n"
        "8) Do NOT describe conductivity or resistivity; all samples are highly conductive, "
        "so this attribute is implicit. Express aperture naturally as 'narrow/medium/wide aperture'. "
        "Use natural phrases such as "
        "'continuous fracture', 'gently dipping', or 'steeply dipping'; never say "
        "'discontinuous continuity', 'dip class', or 'wide width'.\n"
        "9) Spell out dip directions in full (north, northeast, east, southeast, south, "
        "southwest, west, northwest); never use N/NE/E/SE/S/SW/W/NW abbreviations. "
        "Dip direction and dip angle may each be expressed qualitatively, numerically, or both.\n"
        f"10) CRITICAL: each prompt must be <= {MAX_CLIP_TOKENS} CLIP tokens (roughly <= 55 words). "
        "Shorter is better for high fracture counts.\n"
        "11) Each prompt must be one single line of English text.\n"
        "Return ONLY strict JSON: {\"prompts\": [\"...\", \"...\", \"...\", \"...\", \"...\"]}\n\n"
        f"pair_id(for context only, DO NOT copy to output): {pair_id}\n"
        f"fracture_count: {fracture_count}\n"
        f"fracture_spec: {json.dumps(fracture_spec, ensure_ascii=False)}"
    )
    if validation_feedback:
        user_prompt += f"\n\nPrevious attempt failed validation:\n{validation_feedback}\nFix all issues."

    headers = {"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"}

    for attempt in [1, 2]:
        if attempt == 1:
            messages = [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": user_prompt},
            ]
        else:
            fallback_user = (
                "Return EXACTLY 5 one-line English prompts.\n"
                "Output format must be plain text with 5 numbered lines only:\n"
                "1) ...\n2) ...\n3) ...\n4) ...\n5) ...\n"
                "No JSON, no explanation, no extra lines.\n\n"
                + user_prompt
            )
            messages = [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": fallback_user},
            ]

        payload = {"model": model, "temperature": temperature, "messages": messages}
        resp = _post_json(url=url, payload=payload, headers=headers, timeout_s=timeout_s)
        text = _extract_text(resp)
        cleaned = _extract_prompts(text)
        if len(cleaned) < 5:
            continue

        valid: List[str] = []
        feedback_parts: List[str] = []
        for idx, p in enumerate(cleaned[:5], start=1):
            ok, reason = validate_prompt(p, fracture_count, fracture_spec, tokenizer)
            if ok:
                valid.append(p)
            else:
                feedback_parts.append(f"prompt{idx}: {reason}; text={p[:120]}")
        if len(valid) == 5:
            return valid
        validation_feedback = "; ".join(feedback_parts)

    raise RuntimeError(f"LLM output failed validation. {validation_feedback}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate edit_prompts_5_nomask (no ROI wording) per pair via LLM with attribute/count/token checks."
    )
    parser.add_argument("--dataset-root", type=str, default="dataset/voc_fracture_edited_pairs_lama_dilate5")
    parser.add_argument("--api-config", type=str, default="llm_api.json")
    parser.add_argument("--tokenizer-path", type=str, default=None)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--timeout-s", type=int, default=60)
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--sleep-ms", type=int, default=0)
    parser.add_argument("--progress-every", type=int, default=10)
    parser.add_argument("--max-retries", type=int, default=3)
    parser.add_argument("--selection-seed", type=int, default=42)
    parser.add_argument("--only-missing", action="store_true", help="Skip samples that already have 5 valid nomask prompts.")
    parser.add_argument("--template-only", action="store_true", help="Build prompts from labels without calling LLM.")
    parser.add_argument(
        "--template-fallback",
        action="store_true",
        default=True,
        help="Use template prompts when LLM generation fails (default: on).",
    )
    parser.add_argument("--no-template-fallback", action="store_false", dest="template_fallback")
    parser.add_argument("--validate-only", action="store_true", help="Only audit existing edit_prompts_5_nomask.")
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parents[2]
    api_config_path = Path(args.api_config)
    if not api_config_path.is_absolute():
        api_config_path = project_root / api_config_path
    api_cfg = load_api_config(api_config_path)
    api_key = api_cfg["api_key"]
    api_base = api_cfg["api_base"]
    model = api_cfg["model"]
    if not args.validate_only and not args.template_only and not api_key:
        raise RuntimeError(f"Missing api_key in {api_config_path} or LLM_API_KEY/OPENAI_API_KEY.")

    dataset_root = project_root / args.dataset_root
    meta_dir = dataset_root / "meta"
    pairs_index_path = dataset_root / "pairs_index.json"
    tokenizer = load_clip_tokenizer(args.tokenizer_path)

    pairs = json.loads(pairs_index_path.read_text(encoding="utf-8"))
    pair_map = {str(x.get("pair_id")): x for x in pairs}

    meta_files = sorted(meta_dir.glob("*.json"))
    if args.offset > 0:
        meta_files = meta_files[args.offset :]
    if args.max_samples is not None:
        meta_files = meta_files[: args.max_samples]

    changed = 0
    failed = 0
    skipped = 0
    invalid_existing = 0
    missing_source = 0
    errors: List[Dict[str, str]] = []

    for i, p in enumerate(meta_files, start=1):
        meta = json.loads(p.read_text(encoding="utf-8"))
        pair_id = str(meta.get("pair_id") or p.stem)

        try:
            selected = selected_instances_from_meta(meta)
            if not selected:
                source_rel = meta.get("source_patch_json")
                if not source_rel:
                    missing_source += 1
                    continue
                source_path = project_root / str(source_rel)
                if not source_path.exists():
                    missing_source += 1
                    continue

                source = json.loads(source_path.read_text(encoding="utf-8"))
                src_instances = source.get("instances") or []
                id_set = set(meta.get("instance_ids") or [])
                selected = [x for x in src_instances if str(x.get("instance_id")) in id_set] if id_set else src_instances
            if not selected:
                selected = src_instances
            instance_summaries = [summarize_instance(inst) for inst in selected]
            attrs = export_attrs(selected)
            fracture_count = len(instance_summaries)
            fracture_spec = build_indexed_fracture_spec(instance_summaries)

            existing = meta.get("edit_prompts_5_nomask") or []
            existing_valid = len(existing) == 5 and all(
                validate_prompt(pr, fracture_count, instance_summaries, tokenizer)[0] for pr in existing
            )

            if args.validate_only:
                if not existing_valid:
                    invalid_existing += 1
                    errors.append({"pair_id": pair_id, "error": "invalid or missing edit_prompts_5_nomask"})
                continue

            if args.only_missing and existing_valid:
                selected_prompt = choose_random_prompt(existing, pair_id, args.selection_seed)
                if selected_prompt and meta.get("edit_prompt") != selected_prompt:
                    meta["edit_prompt"] = selected_prompt
                    p.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
                    if pair_id in pair_map:
                        pair_map[pair_id]["edit_prompt"] = selected_prompt
                skipped += 1
                continue

            prompts5: Optional[List[str]] = None
            last_err = ""
            if args.template_only:
                prompts5 = build_template_nomask_prompts(fracture_count, fracture_spec, tokenizer)
            else:
                for attempt in range(1, args.max_retries + 1):
                    try:
                        prompts5 = llm_generate_nomask_prompts(
                            api_base=api_base,
                            api_key=api_key or "",
                            model=model,
                            pair_id=pair_id,
                            fracture_count=fracture_count,
                            fracture_spec=fracture_spec,
                            timeout_s=args.timeout_s,
                            temperature=args.temperature,
                            tokenizer=tokenizer,
                            validation_feedback=last_err,
                        )
                        break
                    except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, RuntimeError) as e:
                        last_err = str(e)
                        if attempt == args.max_retries and args.template_fallback:
                            prompts5 = build_template_nomask_prompts(fracture_count, fracture_spec, tokenizer)
                            break
                        if attempt == args.max_retries:
                            raise

            if prompts5 is None:
                raise RuntimeError(last_err or "failed to generate prompts")

            if not all(validate_prompt(pr, fracture_count, instance_summaries, tokenizer)[0] for pr in prompts5):
                raise RuntimeError("generated prompts failed final validation")

            meta["edit_prompts_5_nomask"] = prompts5
            meta["edit_prompt"] = choose_random_prompt(prompts5, pair_id, args.selection_seed)
            meta["fracture_count"] = len(selected)
            meta["attrs"] = attrs
            meta.pop("fracture_instances", None)
            p.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

            if pair_id in pair_map:
                pair_map[pair_id]["edit_prompts_5_nomask"] = prompts5
                pair_map[pair_id]["edit_prompt"] = meta["edit_prompt"]
                pair_map[pair_id]["fracture_count"] = len(selected)
                pair_map[pair_id]["attrs"] = attrs
                pair_map[pair_id].pop("fracture_instances", None)

            changed += 1
        except Exception as e:  # noqa: BLE001
            failed += 1
            errors.append({"pair_id": pair_id, "error": str(e)})

        if args.progress_every > 0 and i % args.progress_every == 0:
            print(
                json.dumps(
                    {
                        "progress": f"{i}/{len(meta_files)}",
                        "changed": changed,
                        "failed": failed,
                        "skipped": skipped,
                        "missing_source": missing_source,
                    },
                    ensure_ascii=False,
                ),
                flush=True,
            )
        if args.sleep_ms > 0:
            time.sleep(args.sleep_ms / 1000.0)

    if not args.validate_only:
        pairs_index_path.write_text(json.dumps(pairs, ensure_ascii=False, indent=2), encoding="utf-8")
    summary = {
        "status": "ok",
        "dataset_root": str(dataset_root),
        "total_meta": len(meta_files),
        "changed_pairs": changed,
        "failed_pairs": failed,
        "skipped_pairs": skipped,
        "invalid_existing": invalid_existing,
        "missing_source": missing_source,
        "validate_only": bool(args.validate_only),
        "template_only": bool(args.template_only),
        "max_clip_tokens": MAX_CLIP_TOKENS,
        "api_base": api_base,
        "model": model,
    }
    summary_name = (
        "prompt_5_nomask_validation_summary.json"
        if args.validate_only
        else "prompt_5_nomask_llm_summary.json"
    )
    (dataset_root / summary_name).write_text(
        json.dumps({"summary": summary, "errors": errors[:200]}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
