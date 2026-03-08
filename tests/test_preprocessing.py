import pytest
from app.utils.preprocessing import (
    remove_email_headers,
    remove_html_artifacts,
    clean_text
)

def test_remove_headers():
    text = "From: bob@example.com\nSubject: Hello\n\nActual content here."
    cleaned = remove_email_headers(text)
    assert "Actual content here." in cleaned
    assert "From: " not in cleaned
    
def test_remove_html():
    text = "Here is an &amp; HTML &lt;b&gt;tag&lt;/b&gt;"
    cleaned = remove_html_artifacts(text)
    assert "tag" in cleaned
    assert "<b>" not in cleaned
    assert "&amp;" not in cleaned

def test_clean_text_pipeline():
    dirty = """From: alice@test.com
Subject: Test
Organization: Test

> previous reply line
This is the real text!!!======

-- 
Signature here
"""
    clean = clean_text(dirty)
    assert "alice" not in clean
    assert "previous reply" not in clean
    assert "Signature" not in clean
    assert "This is the real text!" in clean # Punctuation collapsed
