import urllib.request
import json

try:
    with urllib.request.urlopen("http://127.0.0.1:8000/health", timeout=3) as resp:
        print("Status:", resp.status)
        print("Body:", resp.read().decode("utf-8"))
except Exception as e:
    print("Health check failed:", e)
