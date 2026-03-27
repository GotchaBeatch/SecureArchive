import re

def clean_text(text: str) -> str:
    """Sanitizes document content by removing redundant whitespace and artifacts."""
    # Replace multiple newlines with a single newline
    text = re.sub(r'\n{2,}', '\n', text)
    # Replace multiple spaces with a single space
    text = re.sub(r' +', ' ', text)
    # Remove leading/trailing whitespace from each line
    text = "\n".join([line.strip() for line in text.split('\n')])
    # Final cleanup of double spaces and trailing edges
    return text.strip()