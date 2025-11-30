# backend/file_parsers.py
from pypdf import PdfReader
from bs4 import BeautifulSoup
import json

def extract_text_from_pdf(path: str) -> str:
    try:
        reader = PdfReader(path)
        parts = []
        for page in reader.pages:
            text = page.extract_text()
            if text:
                parts.append(text)
        return "\n".join(parts)
    except Exception:
        # fallback to raw binary decode (rare)
        with open(path, "rb") as fh:
            return fh.read().decode("utf-8", errors="ignore")

def extract_text_from_html(content: bytes) -> str:
    soup = BeautifulSoup(content, "html.parser")
    return soup.get_text(separator="\n", strip=True)

def extract_text_from_json(content: bytes) -> str:
    try:
        obj = json.loads(content.decode("utf-8"))
        return json.dumps(obj, indent=2)
    except Exception:
        return content.decode("utf-8", errors="ignore")

def extract_text_from_plain(content: bytes) -> str:
    return content.decode("utf-8", errors="ignore")
