"""Bounded generation jobs and their private, persistent result registry."""
import base64
import hashlib
import logging
import os
import sqlite3
import stat
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path
from uuid import UUID, uuid4


class JobNotFound(Exception):
    """Unknown job or different owner (deliberately indistinguishable)."""


class JobBusy(Exception):
    """No admission slot or owner rate budget available."""


class JobFailed(Exception):
    """Generation failed or its recorded artifact is unavailable."""


_ERROR = 'Generated model unavailable'
_REGISTRY_ID = 0x48334431  # H3D1: do not adopt an unrelated SQLite database.
_SCHEMA_VERSION = 1  # Version 0 identified results by device and inode alone.
_CHUNK = 1024 * 1024
_LOG = logging.getLogger(__name__)


def _log_failure(uid, stage, exc):
    # Worker exceptions can contain prompts, images, credentials or filesystem paths.
    _LOG.warning('Generation job failed: uid=%s stage=%s exception=%s', uid, stage, type(exc).__name__)


def _digest(model):
    digest = hashlib.sha256()
    size = 0
    while chunk := model.read(_CHUNK):
        digest.update(chunk)
        size += len(chunk)
    return size, digest.digest()


def _is_link(info):
    return stat.S_ISLNK(info.st_mode) or bool(
        getattr(info, 'st_file_attributes', 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
    )


def _check_directory(path, *, private=False):
    info = path.lstat()
    if _is_link(info) or not stat.S_ISDIR(info.st_mode):
        raise ValueError(f'Expected a real directory: {path}')
    if os.name == 'posix':
        if private and (info.st_uid != os.geteuid() or info.st_mode & 0o077):
            raise ValueError(f'Expected a service-owned private directory: {path}')
        if info.st_mode & 0o022 and not info.st_mode & stat.S_ISVTX:
            raise ValueError(f'Unsafe writable cache ancestor: {path}')
    return info


def _check_regular(info):
    if _is_link(info) or not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
        raise ValueError('Expected a regular file with a single link')


def _file_id(info):
    return f'{info.st_dev}:{info.st_ino}'


def _names(uid):
    return f'{uid}_initial.glb', f'{uid}_textured.glb'


class JobService:
    """One service per cache. The cache and its ancestors must be trusted.

    The worker must write into output_dir. SQLite's exclusive lock lasts until
    close() or process exit, so recovery cannot invalidate another live worker.
    """

    def __init__(self, cache_path, concurrency=1, queue_size=4, rate_per_minute=30):
        if concurrency < 1 or queue_size < 0 or rate_per_minute < 1:
            raise ValueError('Invalid job limits')
        self._rate = rate_per_minute
        self._slots = threading.BoundedSemaphore(concurrency + queue_size)
        self._lock = threading.Condition()
        self._preparing = 0
        self._closed = False
        cache = Path(os.path.abspath(cache_path))
        for parent in (*reversed(cache.parents), cache):
            if not os.path.lexists(parent):
                parent.mkdir(mode=0o700, exist_ok=True)
            _check_directory(parent)
        self.output_dir = cache / 'api-jobs-v1'
        try:
            self.output_dir.mkdir(mode=0o700)
            new = True
        except FileExistsError:
            new = False
        self._directory = _check_directory(self.output_dir, private=True)
        registry = self.output_dir / 'jobs.sqlite3'
        if not new:
            # Fail closed on a leftover or unrelated directory, even an empty one.
            _check_regular(registry.lstat())
        for suffix in ('-journal', '-wal', '-shm'):
            sidecar = registry.with_name(registry.name + suffix)
            if os.path.lexists(sidecar):
                _check_regular(sidecar.lstat())

        self._db = sqlite3.connect(registry, timeout=0, isolation_level=None, check_same_thread=False)
        try:
            self._db.execute('PRAGMA locking_mode=EXCLUSIVE')
            self._db.execute('PRAGMA trusted_schema=OFF')
            self._db.execute('BEGIN EXCLUSIVE')
            if new:
                self._db.execute(f'PRAGMA application_id={_REGISTRY_ID}')
                self._db.execute('CREATE TABLE jobs (uid TEXT PRIMARY KEY, owner TEXT NOT NULL, '
                                 'submitted REAL NOT NULL, state TEXT NOT NULL, name TEXT, file_id TEXT, '
                                 'size INTEGER, sha256 BLOB)')
                self._db.execute('CREATE INDEX job_rate ON jobs(owner, submitted)')
                self._db.execute(f'PRAGMA user_version={_SCHEMA_VERSION}')
            elif self._db.execute('PRAGMA application_id').fetchone() != (_REGISTRY_ID,):
                raise ValueError('Unrecognized API job registry')
            else:
                version, = self._db.execute('PRAGMA user_version').fetchone()
                if version == 0:
                    self._upgrade_registry()
                elif version != _SCHEMA_VERSION:
                    raise ValueError('Unsupported API job registry version')
            self._db.execute("UPDATE jobs SET state='error' WHERE state='processing'")
            self._db.commit()
            self._pool = ThreadPoolExecutor(max_workers=concurrency, thread_name_prefix='generation')
        except BaseException:
            self._db.close()
            raise

    def _upgrade_registry(self):
        """Seal old registrations before they are copied; never adopt a displaced inode."""
        self._db.execute('ALTER TABLE jobs ADD COLUMN size INTEGER')
        self._db.execute('ALTER TABLE jobs ADD COLUMN sha256 BLOB')
        rows = self._db.execute("SELECT uid, name, file_id FROM jobs WHERE state='completed'")
        for raw_uid, name, file_id in rows:
            uid = UUID(raw_uid)
            try:
                with self._open_artifact(uid, name) as model:
                    if _file_id(os.fstat(model.fileno())) != file_id:
                        raise JobFailed(_ERROR)
                    self._register_result(uid, name, model)
            except (OSError, ValueError, JobFailed) as exc:
                # Do not retry later when an unrelated file could have reused this inode.
                self._mark_failed(uid, 'migration', exc)
        self._db.execute(f'PRAGMA user_version={_SCHEMA_VERSION}')

    def _check_output_dir(self):
        if not os.path.samestat(self._directory, _check_directory(self.output_dir, private=True)):
            raise ValueError('Job directory changed')

    def _open_artifact(self, uid, name):
        if name not in _names(uid):
            raise JobFailed(_ERROR)
        self._check_output_dir()
        path = self.output_dir / name
        before = path.lstat()
        _check_regular(before)
        flags = (os.O_RDONLY | getattr(os, 'O_BINARY', 0) | getattr(os, 'O_NOFOLLOW', 0)
                 | getattr(os, 'O_NONBLOCK', 0))
        fd = os.open(path, flags)
        try:
            info = os.fstat(fd)
            _check_regular(info)
            if not os.path.samestat(before, info):
                raise JobFailed(_ERROR)
            return os.fdopen(fd, 'rb')
        except BaseException:
            os.close(fd)
            raise

    def _check_artifact_path(self, name, model):
        self._check_output_dir()
        info = (self.output_dir / name).lstat()
        _check_regular(info)
        if not os.path.samestat(info, os.fstat(model.fileno())):
            raise JobFailed(_ERROR)
        return info

    def _register_result(self, uid, name, model):
        before = os.fstat(model.fileno())
        size, digest = _digest(model)
        after = self._check_artifact_path(name, model)
        if (size != before.st_size or size != after.st_size or before.st_mtime_ns != after.st_mtime_ns
                or before.st_ctime_ns != after.st_ctime_ns):
            raise JobFailed(_ERROR)
        with self._lock:
            self._db.execute("UPDATE jobs SET state='completed', name=?, file_id=?, size=?, sha256=? WHERE uid=?",
                             (name, _file_id(after), size, digest, str(uid)))

    def submit(self, worker, owner, params, prepare=None) -> tuple[str, Future]:
        """Reserve capacity and rate budget before calling the optional prepare(params).

        Preparation runs outside the registry lock. It can replace params, modify
        them in place (return None), or raise unchanged without starting a worker.
        A failed attempt still consumes rate budget. The future resolves to the
        validated Path; cancelling a waiter cannot cancel an accepted job.
        """
        if not self._slots.acquire(blocking=False):
            raise JobBusy('Generation queue full')
        try:
            with self._lock:
                if self._closed:
                    raise JobBusy('Service closing')
                now = time.time()
                limited = self._db.execute('SELECT 1 FROM jobs WHERE owner=? AND submitted>? '
                                           'LIMIT 1 OFFSET ?', (owner, now - 60, self._rate - 1)).fetchone()
                if limited:
                    raise JobBusy('Generation rate limit reached')
                uid = uuid4()
                self._db.execute("INSERT INTO jobs(uid, owner, submitted, state) VALUES(?,?,?,'processing')",
                                 (str(uid), owner, now))
                self._preparing += 1
            stage = 'validation'
            try:
                if prepare is not None:
                    prepared = prepare(params)
                    if prepared is not None:
                        params = prepared
                stage = 'dispatch'
                future = Future()
                future.set_running_or_notify_cancel()
                self._pool.submit(self._run, worker, uid, params, future)
                return str(uid), future
            except BaseException as exc:
                self._mark_failed(uid, stage, exc)
                if stage == 'dispatch' and isinstance(exc, Exception):
                    raise JobFailed(_ERROR) from None
                raise
            finally:
                with self._lock:
                    self._preparing -= 1
                    if self._preparing == 0:
                        self._lock.notify_all()
        except BaseException:
            self._slots.release()
            raise

    def _mark_failed(self, uid, stage, exc):
        _log_failure(uid, stage, exc)
        with self._lock:
            self._db.execute("UPDATE jobs SET state='error' WHERE uid=?", (str(uid),))

    def _run(self, worker, uid, params, future):
        stage = 'artifact'
        try:
            self._check_output_dir()
            if any(os.path.lexists(self.output_dir / n) for n in _names(uid)):
                raise JobFailed(_ERROR)
            stage = 'worker'
            result, result_uid = worker.generate(uid, params)
            stage = 'artifact'
            path = Path(result)
            if str(result_uid) != str(uid) or path != self.output_dir / path.name:
                raise JobFailed(_ERROR)
            with self._open_artifact(uid, path.name) as model:
                self._register_result(uid, path.name, model)
        except BaseException as exc:
            try:
                self._mark_failed(uid, stage, exc)
            finally:
                self._slots.release()
                future.set_exception(JobFailed(_ERROR))
        else:
            self._slots.release()
            future.set_result(path)

    def _lookup(self, uid, owner):
        with self._lock:
            row = self._db.execute('SELECT state, name, size, sha256 FROM jobs WHERE uid=? AND owner=?',
                                   (str(uid), owner)).fetchone()
        if row is None:
            raise JobNotFound('Job not found')
        return row

    def _verified_result(self, uid, row, *, as_bytes):
        state, name, size, digest = row
        if state != 'completed':
            raise JobFailed(_ERROR)
        try:
            with ExitStack() as stack:
                model = stack.enter_context(self._open_artifact(uid, name))
                if digest is None or os.fstat(model.fileno()).st_size != size:
                    raise JobFailed(_ERROR)
                if as_bytes:
                    # Verify exactly what status encodes, without a second file read.
                    data = model.read(size)
                    identity = (len(data), hashlib.sha256(data).digest())
                else:
                    # A same-size in-place edit preserves inode; always check the bytes.
                    identity = _digest(model)
                if identity != (size, digest) or self._check_artifact_path(name, model).st_size != size:
                    raise JobFailed(_ERROR)
                if as_bytes:
                    return data
                model.seek(0)
                stack.pop_all()  # Transfer the verified, still-open descriptor to the caller.
                return model
        except (OSError, ValueError, JobFailed) as exc:
            _log_failure(uid, 'read', exc)
            raise JobFailed(_ERROR) from None

    def status(self, uid: UUID, owner: str) -> dict:
        row = self._lookup(uid, owner)
        if row[0] == 'processing':
            try:
                with self._open_artifact(uid, _names(uid)[0]):
                    return {'status': 'texturing'}
            except (OSError, ValueError, JobFailed):
                return {'status': 'processing'}
        if row[0] == 'completed':
            try:
                data = self._verified_result(uid, row, as_bytes=True)
                return {'status': 'completed', 'model_base64': base64.b64encode(data).decode('ascii')}
            except JobFailed:
                pass
        return {'status': 'error', 'message': _ERROR}

    def open_result(self, uid: UUID, owner: str):
        """Return the verified GLB at offset zero. The caller must close this file.

        Stream this descriptor, not its path. Workers must not modify published
        files; like the ownership registry, the cache is private to the service.
        """
        return self._verified_result(uid, self._lookup(uid, owner), as_bytes=False)

    def close(self):
        """Stop admission, finish accepted jobs, then release the registry lock."""
        with self._lock:
            self._closed = True
            self._lock.wait_for(lambda: self._preparing == 0)
        self._pool.shutdown(wait=True)
        with self._lock:
            self._db.close()
