# backend/test_agent.py
import os
import json
import uuid
import textwrap
import logging
import re
from typing import List, Dict, Any

import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, pipeline

# KB retrieval (RAG)
from embeddings_hf import query_kb_hf as query_kb

LOG = logging.getLogger(__name__)
LOG.setLevel(os.environ.get("LOGLEVEL", "INFO"))

# Config: choose model via env var
TEST_LLM_MODEL = os.getenv("TEST_LLM_MODEL", "google/flan-t5-small")
# For now we use local pipeline. If you want to use a remote HF Inference API,
# set USE_HF_INFERENCE_API = True and adapt _call_llm accordingly (not implemented here).
USE_HF_INFERENCE_API = os.getenv("USE_HF_INFERENCE_API", "false").lower() in ("1", "true", "yes")
HF_HUB_API_TOKEN = os.getenv("HF_HUB_API_TOKEN", None)

# Device selection
USE_CUDA = torch.cuda.is_available()
DEVICE = 0 if USE_CUDA else -1

# Pipeline globals
_tokenizer = None
_model = None
_generator = None

def _init_local_model():
    """Lazy-init the local HF model and pipeline for deterministic generation."""
    global _tokenizer, _model, _generator
    if _generator is not None:
        return
    LOG.info("Loading local generation model: %s (device=%s)", TEST_LLM_MODEL, "cuda" if USE_CUDA else "cpu")
    try:
        _tokenizer = AutoTokenizer.from_pretrained(TEST_LLM_MODEL, use_fast=True)
        _model = AutoModelForSeq2SeqLM.from_pretrained(TEST_LLM_MODEL)
        if USE_CUDA:
            _model = _model.to("cuda")
        _generator = pipeline(
            "text2text-generation",
            model=_model,
            tokenizer=_tokenizer,
            device=0 if USE_CUDA else -1,
        )
    except Exception as e:
        LOG.exception("Failed to load local LLM model '%s': %s", TEST_LLM_MODEL, e)
        raise

# -------------------------
# Prompting & LLM utilities
# -------------------------
def _build_prompt(query: str, grounded_chunks: List[Dict[str, Any]], max_cases: int = 20) -> str:
    """
    Stricter prompt: include explicit BEGIN_JSON / END_JSON markers and a concrete example.
    Keep context truncated to avoid echoing long docs.
    """
    # concise context: top 6 chunks truncated
    ctx_items = []
    for i, c in enumerate(grounded_chunks[:6]):
        source = c.get("source", "unknown")
        score = c.get("score", 0.0)
        text = (c.get("text", "") or "")[:700].strip()
        ctx_items.append(f"--- CHUNK {i+1} (source: {source}, score: {score:.4f}) ---\n{text}")
    context_block = "\n\n".join(ctx_items) if ctx_items else "(no context found)"

    instruction = textwrap.dedent(f"""
    You are a QA test-case generation expert. Use ONLY the CONTEXT below. DO NOT INVENT FEATURES.
    The user request: "{query}"

    IMPORTANT — RESPONSE FORMAT:
    1) Return ONLY a JSON array between the exact markers BEGIN_JSON and END_JSON (nothing else).
    2) Example (must follow schema exactly):
    BEGIN_JSON
    [
      {{
        "Test_ID":"TC-001",
        "Feature":"Discount Code",
        "Priority":"High",
        "Test_Type":"Positive",
        "Preconditions":"Cart has items",
        "Test_Steps":["Add item A to cart","Go to checkout","Enter SAVE15","Click Apply"],
        "Expected_Result":"Total price reduced by 15%.",
        "Grounded_In":["product_specs.md"],
        "Notes":""
      }}
    ]
    END_JSON

    Keys required for each object: Test_ID, Feature, Priority, Test_Type, Preconditions, Test_Steps, Expected_Result, Grounded_In, Notes (optional).
    Provide at most {max_cases} test cases. Use the CONTEXT to justify Grounded_In values.
    Now produce the JSON array ONLY, enclosed strictly between BEGIN_JSON and END_JSON.
    """)

    prompt = f"{instruction}\n\nCONTEXT:\n{context_block}\n\nReturn output now."
    return prompt


def _call_llm(prompt: str, max_length: int = 1024, num_beams: int = 4, temperature: float = 0.0) -> str:
    """
    Generate text with deterministic settings to reduce repetition.
    Uses local HF pipeline loaded in _init_local_model().
    """
    if USE_HF_INFERENCE_API:
        # NOTE: Inference API flow not implemented here. For local usage we always call the local pipeline.
        LOG.warning("USE_HF_INFERENCE_API is set but not implemented; falling back to local pipeline.")
    _init_local_model()
    try:
        gen = _generator(
            prompt,
            max_length=max_length,
            do_sample=True,
            num_beams=num_beams,
            temperature=temperature,
            early_stopping=True,
        )
        return gen[0]["generated_text"]
    except Exception as e:
        LOG.exception("LLM generation failed: %s", e)
        raise


def _try_parse_json(raw: str):
    """
    Extract JSON array delimited by BEGIN_JSON / END_JSON markers if present,
    otherwise fallback to first JSON array detection and fixes.
    """
    if not raw or not isinstance(raw, str):
        return None

    # Try to find marker-delimited JSON first
    marker_match = re.search(r"BEGIN_JSON(.*)END_JSON", raw, flags=re.DOTALL | re.IGNORECASE)
    if marker_match:
        candidate = marker_match.group(1).strip()
    else:
        # fallback: find first '[' ... ']' span
        first = raw.find('[')
        last = raw.rfind(']')
        if first >= 0 and last > first:
            candidate = raw[first:last+1]
        else:
            return None

    # Try direct parse
    try:
        return json.loads(candidate)
    except Exception:
        pass

    # Attempt fixes: single->double quotes, remove trailing commas
    cand2 = candidate.replace("'", '"')
    cand2 = re.sub(r',\s*}', '}', cand2)
    cand2 = re.sub(r',\s*\]', ']', cand2)
    try:
        return json.loads(cand2)
    except Exception:
        return None

# -------------------------
# Rule-based fallback
# -------------------------
def rule_based_generate(query: str, grounded: List[Dict], max_cases: int = 20):
    """
    Build simple deterministic test cases from grounded snippets.
    Looks for common patterns:
      - Discount codes like SAVE15 and percentage discounts
      - Shipping costs (express $10)
      - Validation messages (Enter a valid email...)
    Returns a parsed list of test-case dicts.
    """
    tests = []
    gid = 1

    # helper to add a test
    def add_test(feature, priority, ttype, pre, steps, expected, grounded_in):
        nonlocal gid
        tid = f"TC-RB-{gid:03d}"
        gid += 1
        tests.append({
            "Test_ID": tid,
            "Feature": feature,
            "Priority": priority,
            "Test_Type": ttype,
            "Preconditions": pre,
            "Test_Steps": steps,
            "Expected_Result": expected,
            "Grounded_In": grounded_in,
            "Notes": ""
        })

    # gather text from grounded snippets
    joined = "\n".join([g.get("text", "") for g in grounded]).lower()

    # discount code detection
    if "save15" in joined or "15%" in joined or "15 percent" in joined:
        # positive case
        grounded_sources_pos = list({g.get("source") for g in grounded if "save15" in (g.get("text","").lower() or "") or "15%" in (g.get("text","").lower() or "") or "15 percent" in (g.get("text","").lower() or "")})
        add_test(
            feature="Discount Code",
            priority="High",
            ttype="Positive",
            pre="Cart has at least one item",
            steps=["Add an item to cart", "Go to checkout", "Enter coupon code SAVE15", "Click Apply"],
            expected="Total price reduced by 15% and discount line shows SAVE15",
            grounded_in=grounded_sources_pos or ["product_specs.md"]
        )
        # negative case: invalid code
        grounded_sources_coupon = list({g.get("source") for g in grounded if "coupon" in (g.get("text","").lower() or "") or "discount" in (g.get("text","").lower() or "")})
        add_test(
            feature="Discount Code",
            priority="Medium",
            ttype="Negative",
            pre="Cart has at least one item",
            steps=["Add an item to cart", "Go to checkout", "Enter coupon code INVALID", "Click Apply"],
            expected="Error message 'Invalid or expired coupon.' is shown and no discount applied",
            grounded_in=grounded_sources_coupon or ["product_specs.md"]
        )

    # shipping rules
    if "express" in joined or "standard shipping" in joined:
        grounded_sources_ship = list({g.get("source") for g in grounded if "express" in (g.get("text","").lower() or "") or "standard" in (g.get("text","").lower() or "")})
        add_test(
            feature="Shipping",
            priority="Medium",
            ttype="Positive",
            pre="Cart has items",
            steps=["Add an item to cart", "Go to checkout", "Select Express shipping"],
            expected="Shipping cost of $10 is added to total",
            grounded_in=grounded_sources_ship or ["product_specs.md"]
        )

    # form validation messages detection
    if "enter a valid email" in joined or "validation errors must be displayed in red" in joined or "required" in joined:
        grounded_sources_val = list({g.get("source") for g in grounded if "email" in (g.get("text","").lower() or "") or "validation" in (g.get("text","").lower() or "") or "required" in (g.get("text","").lower() or "")})
        # invalid email negative test
        add_test(
            feature="Form Validation",
            priority="High",
            ttype="Negative",
            pre="On checkout page",
            steps=["Leave name blank", "Enter invalid email 'not-an-email'", "Leave address blank", "Click Pay Now"],
            expected="Inline error messages are shown in red under each offending field, e.g., 'Enter a valid email address.'",
            grounded_in=grounded_sources_val or ["ui_ux_guide.txt", "product_specs.md"]
        )

    # fallback: if no rules matched, create a minimal generic test
    if not tests:
        add_test(
            feature="General Checkout",
            priority="Medium",
            ttype="Positive",
            pre="Cart has items",
            steps=["Add item to cart", "Fill required user details", "Select shipping and payment", "Click Pay Now"],
            expected="If form is valid, 'Payment Successful!' message is displayed.",
            grounded_in=list({g.get("source") for g in grounded}) or ["product_specs.md"]
        )

    # limit to max_cases
    return tests[:max_cases]

# -------------------------
# Main orchestration
# -------------------------
def generate_test_cases(query: str, top_k: int = 6, max_cases: int = 20) -> Dict[str, Any]:
    """
    High-level function to produce structured test cases.
    Steps:
      1. Retrieve top_k grounded chunks from KB
      2. Build a constrained prompt and call LLM
      3. Parse LLM JSON output into list of test cases
      4. Retry/repair. If still failing, fall back to rule-based generator.
    Returns dict: { "query":..., "raw":..., "parsed": [...], "grounded": [...] }
    """
    if not query or not isinstance(query, str):
        return {"error": "Missing or invalid query"}

    # 1) retrieve grounded context
    try:
        grounded = query_kb(query, top_k=top_k)
    except Exception as e:
        LOG.exception("Error while querying KB: %s", e)
        grounded = []

    # 2) build prompt
    prompt = _build_prompt(query, grounded, max_cases=max_cases)

    # 3) call LLM
    try:
        raw = _call_llm(prompt, max_length=1024, num_beams=4, temperature=0.0)
    except Exception as e:
        LOG.exception("LLM call failed on first attempt: %s", e)
        raw = ""

    # 4) parse LLM JSON (first attempt)
    parsed = _try_parse_json(raw)
    if parsed is None:
        # try repair via short re-prompt
        repair_prompt = (
            "The previous output did not contain valid JSON. Ignore everything else — return ONLY the JSON array "
            "between BEGIN_JSON and END_JSON markers, following the schema exactly.\n\n"
            "PREVIOUS_OUTPUT:\n" + (raw or "") + "\n\nRETURN ONLY THE JSON ARRAY NOW."
        )
        try:
            raw2 = _call_llm(repair_prompt, max_length=1024, num_beams=4, temperature=0.0)
            parsed = _try_parse_json(raw2)
            if parsed is not None:
                raw = raw + "\n\n----REPAIRED OUTPUT----\n\n" + raw2
        except Exception as e:
            LOG.exception("LLM repair attempt failed: %s", e)
            parsed = None

    # If LLM failed twice, fall back to deterministic rule-based generator
    if parsed is None:
        LOG.warning("LLM failed to produce parseable JSON. Falling back to rule-based generator.")
        parsed = rule_based_generate(query, grounded, max_cases=max_cases)
        return {"query": query, "raw": raw, "parsed": parsed, "grounded": grounded, "fallback": "rule_based"}

    # 5) Validate / sanitize parsed items and add unique Test_ID if missing
    sanitized = []
    for i, item in enumerate(parsed):
        if not isinstance(item, dict):
            continue
        test_id = item.get("Test_ID") or f"TC-{str(uuid.uuid4())[:8].upper()}"
        feature = item.get("Feature", "Unknown Feature")
        priority = item.get("Priority", "Medium")
        test_type = item.get("Test_Type", "Positive")
        preconditions = item.get("Preconditions", "")
        steps = item.get("Test_Steps", [])
        expected = item.get("Expected_Result", "")
        grounded_in = item.get("Grounded_In", [])
        notes = item.get("Notes", "")

        # ensure Test_Steps is a list
        if isinstance(steps, str):
            steps = [s.strip() for s in steps.splitlines() if s.strip()]

        # ensure Grounded_In is a list
        if isinstance(grounded_in, str):
            grounded_in = [grounded_in]

        sanitized.append({
            "Test_ID": test_id,
            "Feature": feature,
            "Priority": priority,
            "Test_Type": test_type,
            "Preconditions": preconditions,
            "Test_Steps": steps,
            "Expected_Result": expected,
            "Grounded_In": grounded_in,
            "Notes": notes
        })

    return {"query": query, "raw": raw, "parsed": sanitized, "grounded": grounded}
