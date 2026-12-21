"""Data extraction, filtering, deduplication, and repo-level splitting."""

from docucode.data.ast_extractor import (
    extract_functions_from_file,
    extract_functions_from_source,
)
from docucode.data.filters import detect_docstring_style, filter_record, has_secret

__all__ = [
    "detect_docstring_style",
    "extract_functions_from_file",
    "extract_functions_from_source",
    "filter_record",
    "has_secret",
]
