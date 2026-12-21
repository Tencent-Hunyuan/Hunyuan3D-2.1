# Docker setup

## Build from your checkout

Use the **repository root** as the build context so the image contains your local version of the API and model code:

```sh
docker build -f docker/Dockerfile -t hunyuan3d21:latest .
```

If you are already in `Hunyuan3D-2.1/docker`, run `docker build -f Dockerfile -t hunyuan3d21:latest ..` instead. The build can take more than an hour and the image can exceed 70 GB. Keep credentials outside the checkout and build context. The run examples below require NVIDIA GPU support in Docker.

The full image uses CPython 3.10 on Linux x86-64. Both paint extensions are built for that interpreter; the CUDA rasterizer uses the image's installed torch. The image also installs `bpy==4.0.0` separately from the official Blender wheel archive for optional Blender GLB conversion. If installing outside Docker, shape inference and textured OBJ output do not require `bpy`; see [Install Requirements](../README.md#install-requirements).

## Run the HTTP API

First create and export `HY3D_API_KEY` in the host shell as described in the [API quickstart](../API_DOCUMENTATION.md#local-quickstart) (POSIX shell, e.g. WSL on Windows). Then run:

```sh
docker run --name hy3d21-api --gpus all -e HY3D_API_KEY -p 127.0.0.1:8081:8081 --mount source=hy3d21-jobs,target=/workspace/Hunyuan3D-2.1/gradio_cache hunyuan3d21:latest
```

The default container command explicitly listens on `0.0.0.0:8081` **inside** the container. The `-p 127.0.0.1:8081:8081` mapping exposes it only on the host loopback interface. Do not omit the host address or attach the container to an untrusted network: peer containers may also reach its internal port. `-e HY3D_API_KEY` forwards the already-exported key by name; no secret belongs in the image, command arguments or build logs. Restrict access to Docker itself: its operators can inspect container environments.

From the host, check `http://127.0.0.1:8081/health`. Generation and task status require the bearer key, even locally. Preserve both the named volume and the key across container replacements to retrieve completed jobs. Never share the job volume between untrusted instances. For other options, see the [API guide](../API_DOCUMENTATION.md).

## Run the Gradio demo instead

The Gradio demo is a separate application; the API bearer key does not protect it. To run it on your host's loopback interface:

```sh
docker run -it --name hy3d21 -p 127.0.0.1:7860:7860 --gpus all hunyuan3d21:latest python gradio_app.py --port 7860
```

Open `http://127.0.0.1:7860` on the host. Stop the demo with `docker stop hy3d21` and reattach to the same container later with `docker start -a hy3d21`.
