"""Structured audit trail. On Cloud Run, JSON lines on stdout become structured Cloud Logging entries.

Query them with:  jsonPayload.component="audit"
"""
import json
import sys
from datetime import UTC, datetime

from app.security import redact


def audit(event: str, **fields) -> None:
    record = {
        "severity": "NOTICE",
        "component": "audit",
        "event": event,
        "time": datetime.now(UTC).isoformat(),
        **fields,
    }
    print(redact(json.dumps(record, default=str)), file=sys.stdout, flush=True)
