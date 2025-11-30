import streamlit as st
import requests
import json
import textwrap
from typing import List, Dict


st.set_page_config(page_title="Autonomous QA Agent", layout="wide")

def get_backend_base():
    try:
        return st.secrets.get("backend_base_url", "http://localhost:8000")
    except:
        return "http://localhost:8000"

BACKEND_BASE = get_backend_base()

st.title("Autonomous QA Agent")


# ---- Upload area ----
st.header("1) Upload support documents and checkout.html")
with st.form("upload_form"):
    uploaded_files = st.file_uploader(
        "Upload support documents (md, txt, json, pdf, html). Select multiple files.",
        accept_multiple_files=True,
        type=None,
        help="Upload your product_specs.md, ui_ux_guide.txt, api_endpoints.json, and checkout.html"
    )
    submit_upload = st.form_submit_button("Upload")

if submit_upload:
    if not uploaded_files:
        st.warning("No files selected. Please choose at least one file (e.g., product_specs.md, checkout.html).")
    else:
        with st.spinner("Uploading files"):
            files = []
            for f in uploaded_files:
                # convert to tuples for requests
                files.append(("files", (f.name, f.getvalue())))
            try:
                resp = requests.post(f"{BACKEND_BASE}/ingest", files=files, timeout=60)
                resp.raise_for_status()
                data = resp.json()
                st.success(f"Ingested {data.get('files_processed', 0)} files.")
                for s in data.get("summaries", []):
                    st.markdown(f"**{s.get('filename')}** — {s.get('num_chars',0)} chars")
                    st.code(s.get("preview","")[:400] + ("..." if len(s.get("preview",""))>400 else ""))
            except Exception as e:
                st.exception(e)

# ---- Build KB ----
st.header("2) Build Knowledge Base")
col1, col2 = st.columns([1, 3])
with col1:
    chunk_size = st.number_input("Chunk size (chars)", min_value=200, max_value=2000, value=600, step=100)
    overlap = st.number_input("Chunk overlap (chars)", min_value=0, max_value=600, value=100, step=50)
    if st.button("Build KB "):
        try:
            resp = requests.post(f"{BACKEND_BASE}/build_kb", params={"chunk_size": chunk_size, "overlap": overlap}, timeout=120)
            resp.raise_for_status()
            st.success("Knowledge Base built.")
            st.json(resp.json())
        except Exception as e:
            st.exception(e)
with col2:
    st.info("Building the KB will read files from the backend uploads directory. Use *Upload* above first.")
    try:
        files_resp = requests.get(f"{BACKEND_BASE}/files", timeout=10)
        if files_resp.ok:
            uploaded = files_resp.json().get("files", [])
            st.write("Uploaded files on server:")
            for fn in uploaded:
                st.write(f"- `{fn}`")
        else:
            st.write("Could not list files on backend.")
    except Exception:
        st.write("Backend unreachable for file listing.")

st.markdown("---")

# ---- Generate Test Cases ----
st.header("3) Generate Test Cases (RAG)")
with st.form("tc_form"):
    query_text = st.text_area("Describe what test cases you want (e.g. \"discount code SAVE15: positive and negative tests\")",
                              value="Generate all positive and negative test cases for the discount code feature (SAVE15).")
    top_k = st.number_input("KB retrieval top_k", min_value=1, max_value=10, value=6)
    max_cases = st.number_input("Maximum test cases to generate", min_value=1, max_value=50, value=12)
    submit_tc = st.form_submit_button("Generate Test Cases")

if submit_tc:
    if not query_text.strip():
        st.error("Provide a query describing which test cases to generate.")
    else:
        payload = {"query": query_text, "top_k": int(top_k), "max_cases": int(max_cases)}
        with st.spinner("Generating test cases..."):
            try:
                resp = requests.post(f"{BACKEND_BASE}/generate_test_cases", json=payload, timeout=120)
                resp.raise_for_status()
                out = resp.json()
                # show raw output + parsed
                st.subheader("LLM RAW OUTPUT (for debugging)")
                st.code(out.get("raw", "<no raw>")[:4000], language="json")
                parsed = out.get("parsed", [])
                if not parsed:
                    st.warning("No parsed test cases. Check raw output above or increase top_k.")
                else:
                    st.subheader("Parsed Test Cases")
                    # display compact table and allow selection
                    for tc in parsed:
                        with st.expander(f"{tc.get('Test_ID')} — {tc.get('Feature')} ({tc.get('Test_Type')})"):
                            st.write(f"**Priority:** {tc.get('Priority')}")
                            st.write(f"**Preconditions:** {tc.get('Preconditions')}")
                            st.write("**Test Steps:**")
                            for i, s in enumerate(tc.get("Test_Steps", []) or []):
                                st.write(f"{i+1}. {s}")
                            st.write("**Expected Result:**")
                            st.write(tc.get("Expected_Result"))
                            st.write("**Grounded In:**", tc.get("Grounded_In"))
                # stash for selection
                st.session_state["last_tc_response"] = out
            except Exception as e:
                st.exception(e)

# selection + generate script
st.markdown("---")
st.header("4) Select a Test Case and Generate Selenium Script")
last = st.session_state.get("last_tc_response")
if not last:
    st.info("Generate test cases first (Step 3).")
else:
    parsed_list = last.get("parsed", [])
    if not parsed_list:
        st.warning("No parsed test cases in last response.")
    else:
        # create mapping id->testcase
        id_options = [f"{t.get('Test_ID')} | {t.get('Feature')}" for t in parsed_list]
        choice = st.selectbox("Select a test case to generate script for", options=id_options)
        chosen_idx = id_options.index(choice)
        chosen_tc = parsed_list[chosen_idx]
        st.write("Selected test case:")
        st.json(chosen_tc)

        if st.button("Generate Selenium Script"):
            with st.spinner("Generating Selenium script..."):
                try:
                    resp = requests.post(f"{BACKEND_BASE}/generate_script", json={"testcase": chosen_tc}, timeout=180)
                    resp.raise_for_status()
                    scr = resp.json()
                    # raw script may be plain text under raw_script
                    raw_script = scr.get("raw_script") or scr.get("raw", "")
                    st.subheader("Generated Python Selenium Script")
                    st.code(raw_script or "<no script returned>", language="python")

                    # Download button
                    filename = f"{chosen_tc.get('Test_ID','testcase')}.py"
                    st.download_button("Download script (.py)", data=raw_script.encode("utf-8"), file_name=filename, mime="text/x-python")

                    # show grounding & selectors
                    st.subheader("Grounding & Selector Map")
                    st.write("Selectors extracted from checkout.html:")
                    st.json(scr.get("selectors", {}))
                    st.write("Grounded KB chunks used:")
                    for g in scr.get("grounded", []):
                        with st.expander(f"{g.get('source')} (score={g.get('score'):.4f})"):
                            st.write(g.get("text"))

                    # store last script
                    st.session_state["last_generated_script"] = raw_script
                except Exception as e:
                    st.exception(e)

st.markdown("---")


st.write("Tips:")
st.write("- If selectors are missing from the generated script, inspect the SELECTOR MAP and adjust checkout.html IDs/names accordingly.")
st.write("- Use `webdriver-manager` in scripts locally to avoid manual chromedriver management (you can request the UI to use it).")

st.markdown("**Done —** use the UI to iterate: upload → build KB → generate test cases → generate script.")
