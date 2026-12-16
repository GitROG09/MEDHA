import re
from typing import Any


_PATTERNS = (
    re.compile(r"AIza[0-9A-Za-z_-]{30,}"),
    re.compile(r"gsk_[A-Za-z0-9]{16,}"),
    re.compile(r"(?i)(bearer\s+)[A-Za-z0-9._~+/-]+=*"),
    re.compile(r"(?i)(api[_-]?key\s*[:=]\s*['\"]?)[^'\";\s,}]+"),
    re.compile(r"(?i)(token\s*[:=]\s*['\"]?)[^'\";\s,}]+"),
)
_SENSITIVE_KEYS = re.compile(
    r"(?i)(?:api[_-]?key|password|secret|authorization|"
    r"(?:access|refresh|auth|id|bearer)[_-]?token|token[_-]?value|^token$)"
)


def redact_text(value: str, max_length: int = 20_000) -> str:
    text = value
    for pattern in _PATTERNS:
        replacement = r"\1[REDACTED]" if any(marker in pattern.pattern.lower() for marker in ("bearer", "api", "token")) else "[REDACTED]"
        text = pattern.sub(replacement, text)
    if len(text) > max_length:
        return text[:max_length] + "...[truncated]"
    return text


def sanitize_payload(value: Any, max_length: int = 20_000) -> Any:
    if isinstance(value, dict):
        sanitized = {}
        for key, item in value.items():
            key_text = str(key)
            if _SENSITIVE_KEYS.search(key_text):
                sanitized[key_text] = "[REDACTED]" if item else item
            elif key_text == "synthesis_audit" and isinstance(item, dict):
                audit = {k: v for k, v in item.items() if k != "original_synthesis_unverified"}
                if isinstance(audit.get("findings"), list):
                    audit["findings"] = [
                        {k: v for k, v in finding.items() if k != "text"}
                        if isinstance(finding, dict) else finding
                        for finding in audit["findings"]
                    ]
                sanitized[key_text] = sanitize_payload(audit, max_length=max_length)
            else:
                sanitized[key_text] = sanitize_payload(item, max_length=max_length)
        return sanitized
    if isinstance(value, list):
        return [sanitize_payload(item, max_length=max_length) for item in value]
    if isinstance(value, str):
        return redact_text(value, max_length=max_length)
    return value
