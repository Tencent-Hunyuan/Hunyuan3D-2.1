# Testing the Hunyuan3D HTTP API

1. Start the server with the [API quickstart](API_DOCUMENTATION.md#local-quickstart). Check that `curl --fail http://127.0.0.1:8081/health` returns `{"status":"healthy"}`. This checks liveness, not model generation.
2. In a second shell, load the same `HY3D_API_KEY` and run `python test_api_server.py` from the repository root. The client submits two generations: one through `/generate` and another through `/send` and `/status/{uid}`. Both GLB files are written to the current directory. For a single synchronous request, use `test_api.ipynb` instead.
3. Open the GLB in a viewer and check its material. The bundled worker can return an untextured mesh if painting fails; an HTTP `200` alone does not verify texture generation.

For request formats, error responses and cache recovery, see the [API guide](API_DOCUMENTATION.md).
