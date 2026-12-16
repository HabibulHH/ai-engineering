from pathlib import Path

from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import (
    PdfPipelineOptions,
    TableFormerMode,
)
from docling.document_converter import DocumentConverter, PdfFormatOption


def parse_pdf(pdf_path: str | Path, do_ocr: bool = True):
    """
    Convert a PDF into a structured DoclingDocument.

    OCR is enabled by default to support image-based/scanned content.
    For a known text-native PDF, set DO_OCR=false in .env to reduce runtime.
    """
    pdf_path = Path(pdf_path)
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    options = PdfPipelineOptions()
    options.do_ocr = do_ocr
    options.do_table_structure = True
    options.table_structure_options.mode = TableFormerMode.ACCURATE
    options.table_structure_options.do_cell_matching = True
    converter = DocumentConverter(
        format_options={
            InputFormat.PDF: PdfFormatOption(pipeline_options=options)
        }
    )

    print(
        "Converting PDF with OCR "
        f"{'enabled' if do_ocr else 'disabled'} and accurate table extraction..."
    )
    result = converter.convert(str(pdf_path))

    # Avoid silently indexing partial/failed conversion output.
    status = getattr(result, "status", None)
    status_name = getattr(status, "name", str(status)).upper()
    if "FAILURE" in status_name:
        raise RuntimeError(f"Docling conversion failed: {status}")

    document = result.document
    if document is None:
        raise RuntimeError("Docling returned no document.")

    for page_no in (161, 167):
        page_content = document.export_to_markdown(page_no=page_no)
        print(f"\n--- Extracted content from PDF page {page_no} ---")
        print(page_content or "[No extractable content]")

    print(f"PDF conversion complete: {len(document.pages)} pages parsed.")

    return document
