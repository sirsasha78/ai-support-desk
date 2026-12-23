from app.prompts.support_summary.registry import (
    get_support_summary_prompt,
    list_support_summary_versions,
)

SUPPORT_SUMMARY_PROMPT = get_support_summary_prompt()

__all__ = [
    "SUPPORT_SUMMARY_PROMPT",
    "get_support_summary_prompt",
    "list_support_summary_versions",
]
