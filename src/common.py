"""Frozen JSON serialization and hashing helpers."""
import hashlib
import json

def js(x): return json.dumps(x, ensure_ascii=False, sort_keys=True)

def digest(x): return hashlib.sha256((x if isinstance(x, str) else js(x)).encode()).hexdigest()
