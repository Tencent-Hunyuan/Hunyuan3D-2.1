# Hunyuan 3D is licensed under the TENCENT HUNYUAN NON-COMMERCIAL LICENSE AGREEMENT
# except for the third-party components listed below.
# Hunyuan 3D does not impose any additional limitations beyond what is outlined
# in the repsective licenses of these third-party components.
# Users must comply with all terms and conditions of original licenses of these third-party
# components and must ensure that the usage of the third party components adheres to
# all relevant laws and regulations.

# For avoidance of doubts, Hunyuan 3D means the large language models and
# their software and algorithms, including trained model weights, parameters (including
# optimizer states), machine-learning model code, inference-enabling code, training-enabling code,
# fine-tuning enabling code and other elements of the foregoing made publicly available
# by Tencent in accordance with TENCENT HUNYUAN COMMUNITY LICENSE AGREEMENT.

"""HTTP API for Hunyuan3D model generation."""
import argparse
import asyncio
import os
from contextlib import asynccontextmanager
from uuid import UUID

import uvicorn
from fastapi import APIRouter, Depends, FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.security import HTTPBearer
from starlette.concurrency import run_in_threadpool

from api_jobs import JobBusy, JobFailed, JobNotFound, JobService
from api_models import APIError, GenerationRequest, GenerationResponse, HealthResponse, StatusResponse
from api_security import install_security, normalize_image, validate_api_key
from constants import (API_CONTACT, API_DESCRIPTION, API_LICENSE_INFO, API_TAGS_METADATA,
                       API_TITLE, API_VERSION, DEFAULT_SAVE_DIR)


GLB_MEDIA_TYPE = 'model/gltf-binary'


class _ModelDownload(StreamingResponse):
    """Stream from the verified file handle, including on platforms without sendfile."""

    def __init__(self, model):
        self.model = model
        super().__init__(iter(lambda: model.read(64 * 1024), b''), media_type=GLB_MEDIA_TYPE,
                         headers={'Content-Length': str(os.fstat(model.fileno()).st_size)})

    async def __call__(self, scope, receive, send):
        try:
            await super().__call__(scope, receive, send)
        finally:
            self.model.close()


_INPUT_ERRORS = {code: {'model': APIError, 'description': description} for code, description in (
    (413, 'Input size limit exceeded'), (429, 'Generation capacity or rate limit reached'))}


def create_app(*, api_key=None, cache_path=DEFAULT_SAVE_DIR, worker_factory=None, worker_options=None,
               concurrency=1, queue_size=4, rate_per_minute=30, origins=(),
               max_body_bytes=16 * 1024**2, max_image_pixels=16 * 1024**2, enable_docs=False):
    key = os.environ.get('HY3D_API_KEY', '') if api_key is None else api_key
    validate_api_key(key)
    if min(concurrency, rate_per_minute, max_body_bytes, max_image_pixels) < 1 or queue_size < 0:
        raise ValueError('API limits must be positive (queue size may be zero)')
    if worker_factory is None and concurrency != 1:
        raise ValueError('The built-in renderer shares mutable state; use one generation slot per model instance')

    @asynccontextmanager
    async def lifespan(app):
        jobs = JobService(cache_path, concurrency, queue_size, rate_per_minute)
        try:
            if worker_factory is None:
                from model_worker import ModelWorker
                worker = ModelWorker(save_dir=str(jobs.output_dir), **(worker_options or {}))
            else:
                worker = worker_factory(jobs.output_dir)
            app.state.jobs, app.state.worker = jobs, worker
            yield
        finally:
            await run_in_threadpool(jobs.close)

    app = FastAPI(title=API_TITLE, description=API_DESCRIPTION, version=API_VERSION,
                  contact=API_CONTACT, license_info=API_LICENSE_INFO, openapi_tags=API_TAGS_METADATA,
                  openapi_url='/openapi.json' if enable_docs else None, lifespan=lifespan)
    install_security(app, key, list(origins), max_body_bytes, docs_enabled=enable_docs,
                     max_inflight_requests=concurrency + queue_size)
    # The middleware authenticates before body parsing; this dependency documents the scheme.
    api = APIRouter(dependencies=[Depends(HTTPBearer(auto_error=False))], responses={
        401: {'model': APIError, 'description': 'Missing or invalid bearer key'},
        422: {'model': APIError, 'description': 'Invalid request parameters or image'},
    })

    @app.exception_handler(RequestValidationError)
    async def invalid_request(request, exc):
        # In particular, do not echo Base64 images or an entire malformed request body.
        detail = 'Invalid request parameters'
        if any(error['loc'] == ('body', 'image') and error['type'] == 'string_type' for error in exc.errors()):
            detail = 'image must be one Base64 encoded reference image, not a collection of views'
        return JSONResponse({'detail': detail}, status_code=422)

    @app.exception_handler(JobBusy)
    async def busy(request, exc):
        return JSONResponse({'detail': 'Too many generation requests; try again later'}, status_code=429)

    @app.exception_handler(JobNotFound)
    async def not_found(request, exc):
        return JSONResponse({'detail': 'Task not found'}, status_code=404)

    @app.exception_handler(JobFailed)
    async def failed(request, exc):
        return JSONResponse({'status': 'error', 'message': 'Could not generate or read the model'}, status_code=500)

    def prepare(params):
        params['image'] = normalize_image(params['image'], max_image_pixels)
        return params

    def submit(request, generation):
        return app.state.jobs.submit(app.state.worker, request.state.owner, generation.model_dump(), prepare)

    @api.post('/generate', tags=['generation'], response_class=StreamingResponse, responses={
        **_INPUT_ERRORS,
        200: {'content': {GLB_MEDIA_TYPE: {'schema': {'type': 'string', 'format': 'binary'}}}},
        500: {'model': StatusResponse, 'description': 'Generation or download failed'},
    })
    async def generate_3d_model(request: Request, generation: GenerationRequest):
        """Wait for generation and return the model file."""
        uid, future = await run_in_threadpool(submit, request, generation)
        await asyncio.shield(asyncio.wrap_future(future))
        model = await run_in_threadpool(app.state.jobs.open_result, UUID(uid), request.state.owner)
        return _ModelDownload(model)

    @api.post('/send', response_model=GenerationResponse, tags=['generation'], responses=_INPUT_ERRORS)
    def send_generation_task(request: Request, generation: GenerationRequest):
        """Submit a generation task and return its UID without waiting for the GPU."""
        uid, _ = submit(request, generation)
        return {'uid': uid}

    @api.get('/status/{uid}', response_model=StatusResponse, response_model_exclude_none=True, tags=['status'],
             responses={404: {'model': APIError, 'description': 'Unknown or inaccessible task'}})
    def status(request: Request, uid: UUID):
        """Return the caller's task status and, once complete, its model."""
        return app.state.jobs.status(uid, request.state.owner)

    @app.get('/health', response_model=HealthResponse, tags=['status'])
    async def health_check():
        return {'status': 'healthy'}

    app.include_router(api)
    return app


def __getattr__(name):
    # Keep `uvicorn api_server:app` compatible without configuring anything on import.
    if name == 'app':
        globals()['app'] = instance = create_app()
        return instance
    raise AttributeError(f'module {__name__!r} has no attribute {name!r}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--host', default='127.0.0.1')
    parser.add_argument('--port', type=int, default=8081)
    parser.add_argument('--model_path', default='tencent/Hunyuan3D-2.1')
    parser.add_argument('--subfolder', default='hunyuan3d-dit-v2-1')
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--mc_algo', default='mc')
    parser.add_argument('--limit-model-concurrency', type=int, default=1)
    parser.add_argument('--queue-size', type=int, default=4)
    parser.add_argument('--rate-per-minute', type=int, default=30)
    parser.add_argument('--max-body-bytes', type=int, default=16 * 1024**2)
    parser.add_argument('--max-image-pixels', type=int, default=16 * 1024**2)
    parser.add_argument('--cors-origin', action='append', default=[])
    parser.add_argument('--enable-docs', action='store_true')
    parser.add_argument('--enable_flashvdm', action='store_true')
    parser.add_argument('--compile', action='store_true')
    parser.add_argument('--low_vram_mode', action='store_true')
    parser.add_argument('--cache-path', default=DEFAULT_SAVE_DIR)
    args = parser.parse_args()

    worker_options = {name: getattr(args, name) for name in
                      ('model_path', 'subfolder', 'device', 'low_vram_mode', 'mc_algo', 'enable_flashvdm', 'compile')}
    try:
        app = create_app(cache_path=args.cache_path, worker_options=worker_options,
                         concurrency=args.limit_model_concurrency, queue_size=args.queue_size,
                         rate_per_minute=args.rate_per_minute, max_body_bytes=args.max_body_bytes,
                         max_image_pixels=args.max_image_pixels, origins=args.cors_origin, enable_docs=args.enable_docs)
    except ValueError as exc:
        parser.error(str(exc))
    uvicorn.run(app, host=args.host, port=args.port, log_level='info')
