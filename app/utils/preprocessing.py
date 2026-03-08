"""
Deterministic text preprocessing for the 20 Newsgroups dataset.

Each cleaning step is documented with its rationale. The pipeline is
designed to be idempotent — applying it twice yields the same result.
"""

import re
from typing import List


def remove_email_headers(text: str) -> str:
    """Remove RFC-822 style email headers that appear at the top of newsgroup posts.

    Headers like From:, Subject:, Organization:, Lines: carry metadata
    that is irrelevant to semantic content and would pollute embeddings.
    """
    # Split on the first blank line — everything before it is header block
    parts = text.split("\n\n", 1)
    if len(parts) == 2:
        header_block, body = parts
        # Verify it looks like headers (most lines match "Key: Value")
        header_lines = header_block.strip().split("\n")
        header_pattern = re.compile(r"^[A-Za-z\-]+:\s")
        header_count = sum(1 for line in header_lines if header_pattern.match(line))
        if header_count >= 2:
            return body
    return text


def remove_quoted_replies(text: str) -> str:
    """Remove lines starting with '>' which indicate quoted replies.

    Quoted material duplicates content from earlier messages and adds
    noise to the semantic representation of the current post.
    """
    lines = text.split("\n")
    cleaned = [line for line in lines if not line.strip().startswith(">")]
    return "\n".join(cleaned)


def remove_signatures(text: str) -> str:
    """Remove email signatures delimited by '-- ' (standard sig separator).

    Signatures contain personal info (phone numbers, addresses, quotes)
    unrelated to the discussion topic.
    """
    # Standard Usenet signature delimiter is "-- " on its own line
    sig_pattern = re.compile(r"^-- ?$", re.MULTILINE)
    match = sig_pattern.search(text)
    if match:
        return text[: match.start()]
    return text


def remove_html_artifacts(text: str) -> str:
    """Strip residual HTML tags and entities.

    Some newsgroup posts contain HTML fragments from cross-posted
    web content or early HTML-formatted emails.
    """
    # Decode common HTML entities First
    text = text.replace("&amp;", "&")
    text = text.replace("&lt;", "<")
    text = text.replace("&gt;", ">")
    text = text.replace("&quot;", '"')
    text = text.replace("&nbsp;", " ")
    
    # Remove HTML tags Second, now that they are decoded
    text = re.sub(r"<[^>]+>", " ", text)
    
    return text


def remove_excess_punctuation(text: str) -> str:
    """Collapse repeated punctuation and remove decorative separators.

    Strings like '!!!!!!', '------', '======' add no semantic value
    and waste embedding capacity.
    """
    # Collapse repeated punctuation (3+ consecutive) to single occurrence
    text = re.sub(r"([!?.,;:\-=_*#~])\1{2,}", r"\1", text)
    # Remove lines that are mostly punctuation / decorative separators
    lines = text.split("\n")
    cleaned = []
    for line in lines:
        stripped = line.strip()
        if stripped and len(stripped) > 2:
            alpha_ratio = sum(c.isalnum() or c.isspace() for c in stripped) / len(
                stripped
            )
            if alpha_ratio > 0.3:
                cleaned.append(line)
        else:
            cleaned.append(line)
    return "\n".join(cleaned)


def normalize_whitespace(text: str) -> str:
    """Normalize whitespace: collapse runs of blank lines and strip trailing spaces.

    Consistent whitespace ensures embeddings are not affected by
    formatting differences between posts.
    """
    # Collapse multiple blank lines to a single one
    text = re.sub(r"\n{3,}", "\n\n", text)
    # Strip trailing whitespace from each line
    lines = [line.rstrip() for line in text.split("\n")]
    return "\n".join(lines).strip()


def clean_text(text: str) -> str:
    """Full deterministic cleaning pipeline.

    Order matters:
    1. Headers first (they may contain '>' characters that look like quotes)
    2. Quoted replies next
    3. Signatures (before punctuation cleanup so sig delimiter is intact)
    4. HTML artifacts
    5. Excess punctuation
    6. Whitespace normalization last
    """
    text = remove_email_headers(text)
    text = remove_quoted_replies(text)
    text = remove_signatures(text)
    text = remove_html_artifacts(text)
    text = remove_excess_punctuation(text)
    text = normalize_whitespace(text)
    return text


def clean_corpus(documents: List[str]) -> List[str]:
    """Apply the cleaning pipeline to a list of documents."""
    return [clean_text(doc) for doc in documents]
