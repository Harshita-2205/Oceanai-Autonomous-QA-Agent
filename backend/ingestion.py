# backend/ingestion.py
import os
from typing import List
from fastapi import UploadFile
from .file_parsers import (
    extract_text_from_pdf,
    extract_text_from_html,
    extract_text_from_plain,
    extract_text_from_json,
)

ALLOWED_EXT = ["pdf", "txt", "md", "json", "html", "htm"]

async def save_upload(upload: UploadFile, dest_dir: str) -> str:
    file_path = os.path.join(dest_dir, upload.filename)
    # save binary
    with open(file_path, "wb") as f:
        content = await upload.read()
        f.write(content)
    return file_path

async def handle_ingest(files: List[UploadFile], upload_dir: str):
    """
    Save each upload, extract text (best effort), and return summary per file.
    """
    summaries = []
    for upload in files:
        filename = upload.filename
        try:
            file_path = await save_upload(upload, upload_dir)
            ext = filename.split(".")[-1].lower()

            # open saved file content when needed
            if ext == "pdf":
                text = extract_text_from_pdf(file_path)
            elif ext in ("html", "htm"):
                with open(file_path, "rb") as fh:
                    content = fh.read()
                text = extract_text_from_html(content)
            elif ext == "json":
                with open(file_path, "rb") as fh:
                    content = fh.read()
                text = extract_text_from_json(content)
            else:
                # txt or md or others
                with open(file_path, "rb") as fh:
                    content = fh.read()
                text = extract_text_from_plain(content)

            # Create small preview
            preview = text[:1000].strip()
            summaries.append({
                "filename": filename,
                "saved_path": file_path,
                "preview": preview,
                "num_chars": len(text),
            })
        except Exception as e:
            summaries.append({
                "filename": filename,
                "error": str(e)
            })

    return {
        "status": "done",
        "files_processed": len(summaries),
        "summaries": summaries
    }
