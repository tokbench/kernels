#!/usr/bin/env python3
"""Signed HMAC-SHA256 webhook notifier from peakbench-kernels CI to peakbench-platform."""

from __future__ import annotations

import hashlib
import hmac
import os
import sys
import urllib.request
from pathlib import Path


def main() -> int:
    url = os.environ.get("PLATFORM_WEBHOOK_URL", "")
    secret = os.environ.get("PLATFORM_WEBHOOK_SECRET", "").encode("utf-8")
    if not url or len(sys.argv) < 2:
        print("Skipping webhook (PLATFORM_WEBHOOK_URL unset).")
        return 0
    payload = Path(sys.argv[1]).read_bytes()
    sig = "sha256=" + hmac.new(secret, payload, hashlib.sha256).hexdigest()
    req = urllib.request.Request(
        url,
        data=payload,
        headers={"Content-Type": "application/json", "X-PeakBench-Signature-256": sig},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=20) as resp:
        print(f"Webhook delivered: HTTP {resp.status}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
