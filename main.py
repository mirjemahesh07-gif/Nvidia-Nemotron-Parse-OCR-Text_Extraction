"""
nemotron_parse_ocr.py
---------------------
Production-ready script that extracts structured markdown from a local PDF
using the NVIDIA-hosted Nemotron Parse API (nvidia/nemotron-parse) and writes
one JSONL record per page.

Official API reference:
  https://docs.api.nvidia.com/nim/reference/nvidia-nemotron-parse
  https://docs.nvidia.com/nim/vision-language-models/1.5.0/examples/nemotron-parse/api.html

Workflow
--------
1. Read NVIDIA_API_KEY from the environment (or .env file).
2. Convert each PDF page to a PNG image at 300 DPI using PyMuPDF.
3. Base64-encode each PNG.
4. POST to https://integrate.api.nvidia.com/v1/chat/completions using the
   official hosted-API request format:
     - tools: [{"type": "function", "function": {"name": "markdown_bbox"}}]
     - messages: image_url block only (no text prompt — hosted API rejects it)
5. Parse the structured blocks from tool_calls[0].function.arguments.
6. Join block markdown in reading order to produce the page text.
7. Write one JSONL record per page to <pdf_stem>.jsonl.
8. Resume support: skip pages already written to the output file.
9. Retry transient HTTP errors with exponential back-off.

IMPORTANT — two different request formats exist for Nemotron Parse:
  Hosted API (integrate.api.nvidia.com)  → tools + image-only content  ← THIS SCRIPT
  Self-hosted vLLM                       → text prompt + image content  (different format)

Usage
-----
  set NVIDIA_API_KEY=nvapi-xxxx           # Windows
  export NVIDIA_API_KEY=nvapi-xxxx        # Linux / macOS
  python nemotron_parse_ocr.py document.pdf

Requirements
------------
  pip install pymupdf pillow openai python-dotenv
"""

import base64
import json
import logging
import os
import sys
import time
from io import BytesIO
from pathlib import Path

import fitz                     # PyMuPDF — PDF rendering
from dotenv import load_dotenv
from openai import OpenAI, APIError, APIConnectionError, RateLimitError
from PIL import Image

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

NVIDIA_BASE_URL: str = "https://integrate.api.nvidia.com/v1"
MODEL: str           = "nvidia/nemotron-parse"
DPI: int             = 300       # page render resolution
MAX_TOKENS: int      = 8995      # max tokens per page (model limit=9000, prompt uses 5)
MAX_RETRIES: int     = 5         # retry attempts on transient errors
RETRY_BASE_DELAY: float = 2.0   # initial back-off delay in seconds (doubles each retry)
API_KEY_ENV: str     = "NVIDIA_API_KEY"


# ---------------------------------------------------------------------------
# Step 1 — Client initialisation
# ---------------------------------------------------------------------------

def build_client() -> OpenAI:
    """
    Load the API key and return an OpenAI-compatible client pointed at the
    NVIDIA API Catalog. The NVIDIA endpoint is fully OpenAI-compatible.
    """
    load_dotenv()   # load .env if present — no-op if it doesn't exist

    api_key = os.environ.get(API_KEY_ENV, "").strip()
    if not api_key:
        sys.exit(
            f"[ERROR] Environment variable '{API_KEY_ENV}' is not set.\n"
            f"        Windows : set {API_KEY_ENV}=nvapi-xxxx\n"
            f"        Linux   : export {API_KEY_ENV}=nvapi-xxxx"
        )

    log.info("NVIDIA API client initialised → %s", NVIDIA_BASE_URL)
    return OpenAI(base_url=NVIDIA_BASE_URL, api_key=api_key)


# ---------------------------------------------------------------------------
# Step 2 — Render PDF pages to PNG bytes at 300 DPI
# ---------------------------------------------------------------------------

def pdf_to_page_images(pdf_path: Path) -> list[bytes]:
    """
    Render every page of the PDF to an RGB PNG at DPI resolution.

    Returns
    -------
    list[bytes]
        One PNG byte-string per page, in page order (0-indexed internally,
        converted to 1-indexed at the call site).
    """
    log.info("Opening PDF: %s", pdf_path.name)
    doc    = fitz.open(str(pdf_path))
    total  = doc.page_count
    scale  = DPI / 72.0                     # PyMuPDF native DPI is 72
    matrix = fitz.Matrix(scale, scale)

    log.info("Rendering %d page(s) at %d DPI …", total, DPI)
    images: list[bytes] = []
    for idx in range(total):
        pix = doc.load_page(idx).get_pixmap(matrix=matrix, colorspace=fitz.csRGB)
        img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
        buf = BytesIO()
        img.save(buf, format="PNG")
        images.append(buf.getvalue())
        log.debug("  Rendered page %d/%d  (%d×%d px)", idx + 1, total, pix.width, pix.height)

    doc.close()
    return images


# ---------------------------------------------------------------------------
# Step 3 — Base64-encode a PNG into a data URI
# ---------------------------------------------------------------------------

def encode_png_as_data_uri(png_bytes: bytes) -> str:
    """Return a base64 data URI string for a PNG byte blob."""
    return "data:image/png;base64," + base64.b64encode(png_bytes).decode("utf-8")


# ---------------------------------------------------------------------------
# Step 4 — Call the hosted Nemotron Parse API (with retry)
# ---------------------------------------------------------------------------

def call_nemotron_parse(client: OpenAI, image_data_uri: str, page_num: int) -> str:
    """
    Send a single page image to the hosted Nemotron Parse API and return
    the extracted markdown as a plain string.

    Request format for the HOSTED endpoint (integrate.api.nvidia.com)
    -----------------------------------------------------------------
    The hosted API differs from the self-hosted vLLM format in two ways:

    1. Tools — use the "markdown_bbox" function tool instead of a text prompt.
       The text-prompt format (</s><s><predict_bbox>...) is a vLLM-only
       artefact; the hosted endpoint rejects any text content block.

    2. Response — the result comes from tool_calls[0].function.arguments
       (a JSON string of detected blocks), NOT from message.content.

    Retry policy
    ------------
    Retries up to MAX_RETRIES times on RateLimitError and transient
    APIConnectionError/APIError with exponential back-off starting at
    RETRY_BASE_DELAY seconds. Hard 400 errors that repeat every retry
    indicate a request format problem and will exhaust retries.
    """
    attempt = 0
    delay   = RETRY_BASE_DELAY

    while True:
        attempt += 1
        try:
            log.info("  Calling Nemotron Parse — page %d (attempt %d)", page_num, attempt)

            response = client.chat.completions.create(
                model=MODEL,
                # Tool declaration — tells the hosted model to run the
                # markdown_bbox extraction pipeline on the supplied image.
                tools=[
                    {
                        "type": "function",
                        "function": {"name": "markdown_bbox"},
                    }
                ],
                messages=[
                    {
                        "role": "user",
                        "content": [
                            # Image-only content — the hosted API does not
                            # accept a text block alongside the image.
                            {
                                "type": "image_url",
                                "image_url": {"url": image_data_uri},
                            }
                        ],
                    }
                ],
                temperature=0.0,        # deterministic output
                max_tokens=MAX_TOKENS,
            )

            # --- Parse the tool-call response ---
            # The model returns a list of document blocks as JSON inside
            # tool_calls[0].function.arguments. Each block has fields such
            # as "type" (Title, Text, Table, …), "bbox", and "markdown"/"text".
            tool_calls = response.choices[0].message.tool_calls
            if not tool_calls:
                log.warning("  Page %d — empty tool_calls; returning empty string.", page_num)
                return ""

            raw_args = tool_calls[0].function.arguments

            # The API returns double-nested JSON: [[{block}, {block}, ...]]
            # json.loads gives the outer list; [0] unwraps to the flat block list.
            parsed = json.loads(raw_args)
            blocks = parsed[0] if isinstance(parsed[0], list) else parsed

            # Exclude structural artefacts that add noise to training text.
            EXCLUDE_TYPES = {"Page-footer", "Page-header", "Index"}

            # Each block has a "text" key (confirmed from live API response).
            # Join in reading order — the API guarantees reading order.
            parts: list[str] = []
            for block in blocks:
                if block.get("type") in EXCLUDE_TYPES:
                    continue
                text = block.get("text", "").strip()
                if text:
                    parts.append(text)

            content = "\n\n".join(parts)
            log.info(
                "  Page %d — %d block(s), %d chars extracted",
                page_num, len(blocks), len(content),
            )
            return content

        except RateLimitError as exc:
            if attempt > MAX_RETRIES:
                raise RuntimeError(
                    f"Page {page_num}: rate limit after {MAX_RETRIES} retries."
                ) from exc
            log.warning(
                "  Page %d: rate limit. Waiting %.1fs (retry %d/%d) …",
                page_num, delay, attempt, MAX_RETRIES,
            )
            time.sleep(delay)
            delay *= 2

        except APIError as exc:
            # 400 Bad Request is a permanent config error — never retry it.
            if exc.status_code == 400:
                raise RuntimeError(
                    f"Page {page_num}: permanent API error (400): {exc}"
                ) from exc
            if attempt > MAX_RETRIES:
                raise RuntimeError(
                    f"Page {page_num}: API error after {MAX_RETRIES} retries: {exc}"
                ) from exc
            log.warning(
                "  Page %d: transient error (%s). Waiting %.1fs (retry %d/%d) …",
                page_num, exc, delay, attempt, MAX_RETRIES,
            )
            time.sleep(delay)
            delay *= 2

        except APIConnectionError as exc:
            if attempt > MAX_RETRIES:
                raise RuntimeError(
                    f"Page {page_num}: connection error after {MAX_RETRIES} retries: {exc}"
                ) from exc
            log.warning(
                "  Page %d: connection error (%s). Waiting %.1fs (retry %d/%d) …",
                page_num, exc, delay, attempt, MAX_RETRIES,
            )
            time.sleep(delay)
            delay *= 2


# ---------------------------------------------------------------------------
# Step 5 — Resume: load already-completed page numbers from existing JSONL
# ---------------------------------------------------------------------------

def load_completed_pages(output_path: Path) -> set[int]:
    """
    Return the set of 1-based page numbers already written to the output
    file. Used to skip pages on re-runs after interruption.
    """
    if not output_path.exists():
        return set()

    completed: set[int] = set()
    with output_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                completed.add(json.loads(line)["page_number"])
            except (json.JSONDecodeError, KeyError):
                pass    # skip malformed lines

    if completed:
        log.info("Resume: %d page(s) already done — will skip.", len(completed))
    return completed


# ---------------------------------------------------------------------------
# Step 6 — Build and append one JSONL record
# ---------------------------------------------------------------------------

def build_record(pdf_name: str, page_number: int, text: str) -> dict:
    """Return the required JSONL schema dict for one page."""
    return {"pdf_name": pdf_name, "page_number": page_number, "text": text}


def append_record(record: dict, output_path: Path) -> None:
    """
    Append one JSON line to the output file immediately after each page
    is processed. This makes partial output durable across interruptions.
    """
    with output_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------

def process_pdf(pdf_path: Path) -> Path:
    """End-to-end pipeline: validate → render → call API → write JSONL."""

    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF not found: '{pdf_path}'")
    if pdf_path.suffix.lower() != ".pdf":
        raise ValueError(f"Expected a .pdf file, got: '{pdf_path.suffix}'")

    pdf_name    = pdf_path.name
    output_path = pdf_path.with_suffix(".jsonl")

    client          = build_client()
    completed_pages = load_completed_pages(output_path)
    page_images     = pdf_to_page_images(pdf_path)
    total_pages     = len(page_images)
    processed       = 0

    for page_idx, png_bytes in enumerate(page_images):
        page_number = page_idx + 1

        if page_number in completed_pages:
            log.info("Skipping page %d/%d (already done)", page_number, total_pages)
            continue

        log.info("Processing page %d/%d …", page_number, total_pages)

        image_data_uri = encode_png_as_data_uri(png_bytes)
        markdown_text  = call_nemotron_parse(client, image_data_uri, page_number)

        append_record(build_record(pdf_name, page_number, markdown_text), output_path)
        processed += 1
        log.info("Page %d/%d saved.", page_number, total_pages)

    log.info(
        "Finished. %d processed, %d skipped. Output: %s",
        processed, len(completed_pages), output_path,
    )
    return output_path


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    if len(sys.argv) != 2:
        prog = Path(sys.argv[0]).name
        sys.exit(
            f"Usage:   python {prog} <path-to-pdf>\n"
            f"Example: python {prog} ./Attention_Is_All_You_Need.pdf"
        )

    pdf_path = Path(sys.argv[1]).expanduser().resolve()

    try:
        output_path = process_pdf(pdf_path)
        print(f"\n[DONE] Output: {output_path}")
    except FileNotFoundError as exc:
        sys.exit(f"[ERROR] {exc}")
    except ValueError as exc:
        sys.exit(f"[ERROR] {exc}")
    except RuntimeError as exc:
        sys.exit(f"[ERROR] {exc}")
    except KeyboardInterrupt:
        sys.exit("\n[INTERRUPTED] Partial output preserved — re-run to resume.")
    except Exception as exc:
        sys.exit(f"[ERROR] Unexpected failure: {exc}")


if __name__ == "__main__":
    main()
