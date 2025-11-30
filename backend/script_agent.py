# backend/script_agent.py
import os
import json
import textwrap
import logging
from typing import Dict, Any, List
from bs4 import BeautifulSoup

# reuse KB query from embeddings_hf
from embeddings_hf import query_kb_hf as query_kb

import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, pipeline

LOG = logging.getLogger(__name__)

# Config via env
SCRIPT_LLM_MODEL = os.getenv("SCRIPT_LLM_MODEL", "google/flan-t5-small")
USE_CUDA = torch.cuda.is_available()
DEVICE = 0 if USE_CUDA else -1

# lazy init for HF generation pipeline
_generator = None
_tokenizer = None
_model = None

def _init_generator():
    global _generator, _tokenizer, _model
    if _generator is not None:
        return
    LOG.info("Loading script LLM model: %s", SCRIPT_LLM_MODEL)
    _tokenizer = AutoTokenizer.from_pretrained(SCRIPT_LLM_MODEL, use_fast=True)
    _model = AutoModelForSeq2SeqLM.from_pretrained(SCRIPT_LLM_MODEL)
    if USE_CUDA:
        _model = _model.to("cuda")
    _generator = pipeline(
        "text2text-generation",
        model=_model,
        tokenizer=_tokenizer,
        device=0 if USE_CUDA else -1,
        # leave generation args to caller
    )

def _extract_selectors_from_html(html_text: str) -> Dict[str, Any]:
    """
    Parse HTML and return:
      - list of ids -> element tag
      - list of names -> element tag
      - common buttons and inputs with sample selectors
    """
    soup = BeautifulSoup(html_text, "html.parser")
    id_map = {}
    name_map = {}
    inputs = []
    buttons = []
    anchors = []
    selects = []

    # find elements with id/name
    for el in soup.find_all(True):
        if el.has_attr("id"):
            id_map[el["id"]] = el.name
        if el.has_attr("name"):
            name_map[el["name"]] = el.name

    # common elements
    for el in soup.select("input, button, textarea, select"):
        tag = el.name
        el_id = el.get("id")
        el_name = el.get("name")
        el_type = el.get("type", "")
        text = (el.get_text(strip=True) or "")
        entry = {"tag": tag, "id": el_id, "name": el_name, "type": el_type, "text": text}
        if tag == "input" or tag == "textarea":
            inputs.append(entry)
        elif tag == "select":
            selects.append(entry)
        elif tag == "button":
            buttons.append(entry)

    for a in soup.find_all("a"):
        anchors.append({"href": a.get("href"), "text": a.get_text(strip=True)})

    # Compose sample selectors (prioritize id, then name, then CSS by type/text)
    sample_selectors = []
    for el in inputs + buttons + selects:
        if el["id"]:
            sel = f'#{el["id"]}'
        elif el["name"]:
            sel = f'[name="{el["name"]}"]'
        elif el["text"]:
            # escape quotes
            txt = el["text"].replace('"', '\\"')
            sel = f'button:contains("{txt}")' if el["tag"] == "button" else f'[type="{el.get("type","")}"]'
        else:
            sel = el["tag"]
        sample_selectors.append({"tag": el["tag"], "selector": sel, "id": el["id"], "name": el["name"], "text": el["text"]})

    return {
        "id_map": id_map,
        "name_map": name_map,
        "inputs": inputs,
        "buttons": buttons,
        "selects": selects,
        "anchors": anchors,
        "sample_selectors": sample_selectors
    }

def _build_prompt_for_script(testcase: Dict[str, Any], html_text: str, grounded_chunks: List[Dict], selectors_info: Dict[str, Any]) -> str:
    """
    Build a precise prompt instructing the model to produce runnable Selenium Python code.
    """
    # short metadata about testcase
    tc_pretty = json.dumps(testcase, indent=2, ensure_ascii=False)

    # prepare context: top grounded chunks truncated
    ctx_items = []
    for i, c in enumerate(grounded_chunks):
        source = c.get("source", "unknown")
        score = c.get("score", 0.0)
        text = c.get("text", "")[:1200]
        ctx_items.append(f"--- CHUNK {i+1} (source: {source}, score: {score:.4f}) ---\n{text}")
    context_block = "\n\n".join(ctx_items) if ctx_items else "(no context found)"

    # selectors summary
    selectors_lines = []
    selectors_lines.append("IDs found (id -> tag):")
    for k, v in selectors_info.get("id_map", {}).items():
        selectors_lines.append(f"- {k} -> {v}")
    selectors_lines.append("")
    selectors_lines.append("Names found (name -> tag):")
    for k, v in selectors_info.get("name_map", {}).items():
        selectors_lines.append(f"- {k} -> {v}")
    selectors_lines.append("")
    selectors_lines.append("Sample element selectors (prioritized):")
    for s in selectors_info.get("sample_selectors", []):
        selectors_lines.append(f"- tag={s['tag']}, selector={s['selector']}, id={s['id']}, name={s['name']}, text={s['text'][:50]}")

    selectors_text = "\n".join(selectors_lines)

    instruction = textwrap.dedent(f"""
    You are an expert Selenium (Python) automation engineer. Generate a complete, runnable Python Selenium script that implements the following TEST CASE.

    IMPORTANT RULES (must follow exactly):
    1) Use ONLY the selectors (IDs, names, or CSS selectors) that exist in the provided HTML. Prefer ID selectors (e.g., '#myId') if available; otherwise use name selectors (e.g., '[name="foo"]'), then CSS selectors.
    2) The script must be fully executable as-is (imports, driver setup, waits, actions, assertions, teardown).
    3) Use explicit waits (WebDriverWait) for elements to appear/clickable. Do NOT use arbitrary time.sleep except for a short last-step pause for demo.
    4) Add clear inline comments mapping each test step to the Test_Steps in the test case.
    5) Use assertions to verify Expected_Result. If multiple assertions are needed, include them.
    6) If the Test_Steps involve form submission or a 'Pay Now' button that shows 'Payment Successful!', the script should assert that text is visible.
    7) At the top, include a short "SELECTOR MAP" comment listing the selectors used and the source filenames grounding behavior.
    8) Do NOT invent fields or pages not present in the HTML; if the test requires an element that does not exist, include a commented fallback that searches by label text and indicate it in comments.

    Provide only the Python script in your response (no extra prose).
    """)

    prompt = f"""
    {instruction}

    TEST CASE (JSON):
    {tc_pretty}

    GROUNDED DOCS (use only these to justify logic):
    {context_block}

    HTML SELECTORS (extracted from checkout.html):
    {selectors_text}

    FULL HTML (for reference, truncated to 20000 chars):
    {html_text[:20000]}

    Now generate the Python Selenium script.
    """
    return prompt

def generate_selenium_script_for_testcase(testcase: Dict[str, Any], uploads_dir: str) -> Dict[str, Any]:
    """
    High-level function:
      - reads checkout.html from uploads_dir
      - retrieves grounded chunks from KB based on testcase feature / expected result
      - constructs prompt including available selectors
      - calls LLM to generate script
    Returns: {"testcase":..., "raw_script": "...", "selectors": {...}, "grounded": [...]}
    """
    # sanity
    if not isinstance(testcase, dict):
        return {"error": "testcase must be a dict"}

    # 1) find checkout.html in uploads_dir
    checkout_path = None
    for fname in os.listdir(uploads_dir):
        if fname.lower().startswith("checkout") and fname.lower().endswith((".html", ".htm")):
            checkout_path = os.path.join(uploads_dir, fname)
            break
    if not checkout_path:
        # fallback: try any html file
        for fname in os.listdir(uploads_dir):
            if fname.lower().endswith((".html", ".htm")):
                checkout_path = os.path.join(uploads_dir, fname)
                break
    if not checkout_path:
        return {"error": "checkout.html not found in uploads directory", "uploads": os.listdir(uploads_dir)}

    with open(checkout_path, "r", encoding="utf-8", errors="ignore") as fh:
        html_text = fh.read()

    # 2) selectors extraction
    selectors_info = _extract_selectors_from_html(html_text)

    # 3) get grounded docs from KB (use feature + expected result as query seed)
    feature = testcase.get("Feature", "")
    expected = testcase.get("Expected_Result", "")
    query_text = f"{feature}. {expected}" if expected else feature
    grounded = query_kb(query_text, top_k=6)

    # 4) build prompt
    prompt = _build_prompt_for_script(testcase, html_text, grounded, selectors_info)

    # 5) call LLM
    try:
        _init_generator()
        # more generous length for code generation
        gen = _generator(prompt, max_length=1024, do_sample=True, num_beams=2)
        raw = gen[0]["generated_text"]
    except Exception as e:
        return {"error": f"LLM generation failed: {str(e)}", "grounded": grounded, "selectors": selectors_info}

    # 6) return raw script + metadata
    return {
        "testcase": testcase,
        "raw_script": raw,
        "selectors": selectors_info,
        "grounded": grounded,
        "checkout_path": checkout_path
    }
