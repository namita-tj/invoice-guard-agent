"""Smoke test for a running container: python scripts/smoke_test.py [base_url].

Checks /healthz, then uploads a small text invoice (rule-based extraction, no model call) and
checks that it comes back as an invoice with a total.
"""
import json
import os
import sys
import time
import urllib.error
import urllib.request
import uuid

KEY = os.environ.get("IDP_API_KEY", "")
BASE = (sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8000").rstrip("/")
INVOICE = b"""Invoice
Invoice No: INV-2024-001
Date: 2024-03-05
Nordlicht GmbH
Item          Qty   Price
Widget         2    10.00
Total: 20.00 EUR
"""


def get(path: str) -> dict:
    req = urllib.request.Request(BASE + path, headers={"X-API-Key": KEY})
    with urllib.request.urlopen(req, timeout=10) as r:
        return json.load(r)


def upload(name: str, data: bytes) -> dict:
    boundary = uuid.uuid4().hex
    body = (f"--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"{name}\"\r\n"
            f"Content-Type: text/plain\r\n\r\n").encode() + data + f"\r\n--{boundary}--\r\n".encode()
    req = urllib.request.Request(BASE + "/documents", data=body, method="POST",
                                 headers={"Content-Type": f"multipart/form-data; boundary={boundary}",
                                          "X-API-Key": KEY})
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.load(r)


for _ in range(30):
    try:
        assert get("/healthz") == {"status": "ok"}
        break
    except Exception:
        time.sleep(2)
else:
    sys.exit("healthz never became ready")
print("healthz ok")

try:
    urllib.request.urlopen(urllib.request.Request(BASE + "/documents/x", headers={"X-API-Key": "wrong"}), timeout=10)
    sys.exit("request with a wrong key was accepted")
except urllib.error.HTTPError as e:
    assert e.code == 401, e.code
print("auth rejection ok")

doc = upload("invoice.txt", INVOICE)
print(json.dumps(doc, indent=2)[:800])
assert doc["id"] and doc["name"] == "invoice.txt", doc
assert doc["fields"]["invoice_id"] == "INV-2024-001" and doc["fields"]["total_amount"] == 20.0, doc
assert get(f"/documents/{doc['id']}")["id"] == doc["id"]
print("extraction ok")
