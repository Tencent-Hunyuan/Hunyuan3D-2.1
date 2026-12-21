#!/usr/bin/env python3
"""Live API example. Export HY3D_API_KEY and run from the repository root."""

import base64
import io
import os
import sys
import time
from pathlib import Path
from uuid import UUID

import requests
from PIL import Image

API_BASE_URL = "http://127.0.0.1:8081"
POLL_TIMEOUT = 1800  # seconds; generation may take several minutes


def load_demo_image():
    image_path = Path("assets/demo.png")
    if image_path.is_file():
        data = image_path.read_bytes()
    else:
        print("Demo image not found; using a small test image.")
        buffer = io.BytesIO()
        Image.new("RGB", (256, 256), "red").save(buffer, format="PNG")
        data = buffer.getvalue()
    return base64.b64encode(data).decode("ascii")


def generate(api, payload):
    print("Submitting synchronous generation...")
    response = api.post(f"{API_BASE_URL}/generate", json=payload, timeout=(5, POLL_TIMEOUT))
    response.raise_for_status()
    path = Path(f"generated_model_{int(time.time())}.glb")
    path.write_bytes(response.content)
    print(f"Model saved to {path}")


def generate_async(api, payload):
    response = api.post(f"{API_BASE_URL}/send", json=payload, timeout=(5, 30))
    response.raise_for_status()
    uid = UUID(response.json()["uid"])
    print(f"Submitted task: {uid}")

    deadline = time.monotonic() + POLL_TIMEOUT
    while time.monotonic() < deadline:
        response = api.get(f"{API_BASE_URL}/status/{uid}", timeout=(5, 60))
        response.raise_for_status()
        result = response.json()
        status = result["status"]
        print(f"Task status: {status}")
        if status == "completed":
            path = Path(f"async_generated_model_{uid}_{int(time.time())}.glb")
            path.write_bytes(base64.b64decode(result["model_base64"], validate=True))
            print(f"Model saved to {path}")
            return
        if status == "error":
            raise RuntimeError(f"Task {uid} failed")
        if status not in ("processing", "texturing"):
            raise RuntimeError(f"Unexpected task status for {uid}")
        time.sleep(3)
    raise TimeoutError(f"Polling timed out; check {uid} again later with the same key")


def main():
    key = os.environ.get("HY3D_API_KEY", "")
    if len(key) < 32:
        sys.exit("Load HY3D_API_KEY in this shell first (see API_DOCUMENTATION.md).")
    try:
        health = requests.get(f"{API_BASE_URL}/health", timeout=(5, 10))
        health.raise_for_status()
        print(f"Health: {health.json()['status']}")
        payload = {"image": load_demo_image()}
        with requests.Session() as api:
            api.headers["Authorization"] = "Bearer " + key
            generate(api, payload)
            generate_async(api, payload)
    except requests.HTTPError as error:
        sys.exit(f"HTTP {error.response.status_code}; see API_DOCUMENTATION.md for next steps.")
    except requests.Timeout:
        sys.exit("Request timed out. If a UID was returned, check it before resubmitting.")
    except requests.RequestException:
        sys.exit(f"Could not complete request to {API_BASE_URL}. Check that the server is running.")
    except (KeyError, ValueError, OSError, RuntimeError) as error:
        sys.exit(str(error))


if __name__ == "__main__":
    main()
