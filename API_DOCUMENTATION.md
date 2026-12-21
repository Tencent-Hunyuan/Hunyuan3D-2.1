# Hunyuan3D HTTP API

## Local quickstart

Install the model and its dependencies as described in the [README](README.md). Run the commands below from the repository root. They use a POSIX shell.

1. **Create a key once.** Store it outside the checkout, readable only by your account. This command does not print the key or overwrite an existing file:

   ```sh
   (umask 077 && mkdir -p "$HOME/.config/hunyuan3d" && set -C &&
     python -c 'import secrets; print(secrets.token_urlsafe(32))' > "$HOME/.config/hunyuan3d/api.key")
   ```

2. **Load the saved key** in each shell that will start the server, run a client, or launch a notebook kernel:

   ```sh
   IFS= read -r HY3D_API_KEY < "$HOME/.config/hunyuan3d/api.key"
   export HY3D_API_KEY
   ```

3. **Start one server.** If the checkout is in a shared writable workspace, choose a private cache **before the first start**. For example, if your home directory is private, run:

   ```sh
   python api_server.py --cache-path "$HOME/.local/state/hunyuan3d"
   ```

   In a private checkout, `python api_server.py` uses `./gradio_cache`. Both commands listen on `http://127.0.0.1:8081` by default. See [cache requirements](#cache-location-and-task-ownership) rather than changing shared-directory permissions.

   If you launch with Uvicorn directly, use `uvicorn api_server:create_app --factory --host 127.0.0.1 --port 8081` (recommended) or `uvicorn api_server:app --host 127.0.0.1 --port 8081` (lazy compatibility entry point). Both use the default cache; use the Python CLI for `--cache-path` and other API-specific options. Importing `api_server` does not start a worker or load model weights. All launch methods require a valid `HY3D_API_KEY` at startup: at least 32 URL-safe ASCII characters (letters, digits, `.`, `_`, `~`, `-`).

4. From a second terminal, `curl --fail http://127.0.0.1:8081/health` should return `{"status":"healthy"}`. This is a liveness check, not a model-generation test.

The three business endpoints require `Authorization: Bearer <HY3D_API_KEY>`, including on localhost. Keep the key out of URLs, command arguments, logs, notebooks and Git; avoid shell tracing or environment dumps. Do not send a bearer key over plaintext HTTP outside loopback. For a remote deployment, restrict access and terminate TLS at a trusted reverse proxy. See the [Docker guide](docker/README.md) for local container networking.

## Endpoints

| Method and path | Authentication | Success response |
| --- | --- | --- |
| `GET /health` | None | `200` with `{"status":"healthy"}` only |
| `POST /generate` | Bearer | `200` with model file bytes (not JSON) |
| `POST /send` | Bearer | `200` with `{"uid":"..."}`; save the UID to poll later |
| `GET /status/{uid}` | Bearer, same key that submitted the task | `processing` or `texturing` while pending; `completed` with `model_base64`, or `error` on failure, in the JSON `status` field |

Both POST endpoints accept **one image per object**. The released 2.1 shape checkpoint does not combine front, side or back images; `image` is not a list or a dictionary of views. The paint stage's internally generated views do not change this contract.

Both endpoints take the same JSON object. The only required field is `image`: supply standard Base64, either bare or after a `data:image/...;base64,` prefix. MIME-style line wrapping and other ASCII whitespace are allowed in the Base64 payload; malformed Base64 is rejected. The decoded bytes must be a **BMP, GIF, JPEG, PNG, TIFF or WebP** image. Changing the prefix does not make an unsupported format valid. The output format is GLB.

**The bundled worker only uses `image`.** The HTTP schema validates all eight optional fields below for client compatibility, but none changes generation in this worker. For example, `seed` does not control reproducibility, and `texture: false` does not skip painting: the worker attempts to paint the shape and falls back to an untextured GLB if painting fails.

| Optional field (ignored by the bundled worker) | Schema default | Accepted values |
| --- | --- | --- |
| `remove_background`, `texture` | `true`, `false`, respectively | Boolean |
| `seed` | `1234` | Integer, 0 to 2³² − 1 |
| `octree_resolution` | `256` | Integer, 64–512 |
| `num_inference_steps` | `5` | Integer, 1–20 |
| `guidance_scale` | `5.0` | Number, 0.1–20.0 |
| `num_chunks` | `8000` | Integer, 1000–20000 |
| `face_count` | `40000` | Integer, 1000–100000 |

See the [Pydantic models](api_models.py) for the request and response schemas. A `type` parameter is not an output-format selector.

### Cache location and task ownership

Run **one service process per cache** on a local filesystem that supports SQLite locking. On POSIX the API-managed job directory under the cache is private (`0700`) and owned by the service account. Cache paths cannot contain symlinks or pass through non-sticky directories writable by the group or by everyone. On Windows, use a service-owned directory with private ACLs.

**After a restart:** Keep the key and the cache directory (`--cache-path`, default `./gradio_cache`) to retrieve previously completed tasks. Jobs interrupted by a crash are not resumed; check their status before resubmitting. Rotating the key changes which tasks are visible. Old output files without ownership metadata remain on disk; the API does not automatically make them available.

**Who can read a result?** A single key represents one trust boundary: anyone holding it can access tasks submitted with that key if they know the UID. Use separate instances, keys and private cache directories for mutually untrusted users. Do not serve the cache as a public static directory.

### Backup and restore

The registry records the size and SHA-256 digest of each newly completed result, so a stopped-service backup can be restored without preserving inodes.

1. **If your job registry predates result digests, upgrade it in place first.** Stop the old service and start the new version against the original trusted cache. On first startup it records the size and SHA-256 digest of completed files that still match their registered device and inode. Allow time to read those files. An old registry without digests cannot authenticate ordinary copies with new inodes, even if their names and sizes match. Keep the original; if you already copied it, upgrade the original and take a fresh backup.
2. **Back up with the service stopped.** Copy or archive the entire `api-jobs-v1` directory, including `jobs.sqlite3` and the model files. Store the backup in a trusted, private location and keep the original bearer key separately. Copying a live registry or backing up only the GLBs is not sufficient.
3. **Restore before starting the service.** Place `api-jobs-v1` under the new `--cache-path`. Preserve private permissions and service ownership, and restore the results as regular files, not links. For results with recorded digests, an ordinary file copy can change inodes: the service verifies size and content against the registry. Start with the original key and poll a known UID to check the result.

### Errors and limits

| HTTP status | Meaning | Client action |
| --- | --- | --- |
| `401` | Missing or invalid bearer key | Load the correct key; do not retry anonymously. |
| `404` on `/status/{uid}` | Task unknown or not visible to this key | Check the UID, key and cache directory. Stop polling. |
| `413` | Request body or decoded image dimensions exceed the configured limit | Resize the image or reduce the encoded payload before retrying. |
| `422` | Invalid request or image | Correct the input before resubmitting. |
| `429` | Rate limit reached or generation queue full | Back off before retrying; do not immediately repeat the request. |

| Server option | Default | What it controls |
| --- | --- | --- |
| `--limit-model-concurrency` | `1` | Maximum running generations across both POST endpoints |
| `--queue-size` | `4` | Maximum additional generations waiting to run |
| `--rate-per-minute` | `30` | Generation request rate limit per minute |
| `--max-body-bytes` | `16777216` (16 MiB) | Maximum request body size, including JSON and base64 overhead |
| `--max-image-pixels` | `16777216` | Maximum image width times height, independent of compressed file size |

The bundled worker only accepts `--limit-model-concurrency 1`: its paint pipeline shares a mutable renderer and intermediate files. For multiple GPUs, run a separate process per GPU, with its own working directory and private cache (and a separate port). Do not share a model object across concurrent jobs.

## Python examples

Load the key in the client shell as above. The following example writes the binary response directly to `output.glb` and reports HTTP errors instead of saving an error page as a model:

```python
import base64
import os
from pathlib import Path

import requests

url = "http://127.0.0.1:8081"
api = requests.Session()
api.headers["Authorization"] = "Bearer " + os.environ["HY3D_API_KEY"]
payload = {"image": base64.b64encode(Path("assets/demo.png").read_bytes()).decode("ascii")}

response = api.post(f"{url}/generate", json=payload, timeout=(5, 1800))
response.raise_for_status()
Path("output.glb").write_bytes(response.content)
```

Alternatively, reuse `api` and `payload` from the setup above. Submit once, then poll the returned UID with the same key:

```python
import time

response = api.post(f"{url}/send", json=payload, timeout=(5, 30))
response.raise_for_status()
uid = response.json()["uid"]

deadline = time.monotonic() + 1800
while time.monotonic() < deadline:
    response = api.get(f"{url}/status/{uid}", timeout=(5, 60))
    response.raise_for_status()
    result = response.json()
    if result["status"] == "completed":
        Path("async_output.glb").write_bytes(base64.b64decode(result["model_base64"], validate=True))
        break
    if result["status"] not in ("processing", "texturing"):
        raise RuntimeError("Generation failed or returned an unexpected status")
    time.sleep(3)
else:
    raise TimeoutError("Polling deadline reached; use the saved UID to check again later")
```

A client-side timeout does not mean a submitted job was cancelled. Check a known UID before submitting duplicate work. To try both request flows against a running server, see the [testing guide](API_TESTING_SUMMARY.md).

## Swagger and browser clients

Interactive docs and the OpenAPI schema are disabled by default. For local development, start `python api_server.py --enable-docs`, visit `http://127.0.0.1:8081/docs`, choose **Authorize**, and enter the key value (without the `Bearer ` prefix). Use **Try it out** under the `generation` and `status` groups to submit requests. Swagger sends the bearer header for same-origin requests; no CORS flag is needed. The read-only reference is at `/redoc` and the schema at `/openapi.json`. These documentation pages are public when enabled; endpoint authentication still applies.

Cross-origin browser access is not enabled by default. If needed, pass `--cors-origin` once for each trusted, exact origin (scheme, host and port), for example `--cors-origin http://127.0.0.1:5173`. CORS is not authentication. Never embed a shared key in a publicly distributed browser app.
