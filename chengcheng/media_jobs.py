"""Private, child-scoped background media jobs for ChengCheng."""

from __future__ import annotations

import json
import os
import re
import secrets
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

try:
    from .mmx_media import MmxError
except ImportError:
    from mmx_media import MmxError


_JOB_ID_RE = re.compile(r"^[A-Za-z0-9_-]{20,80}$")
_ACTIVE_STATUSES = frozenset({"queued", "running"})


class MediaJobError(RuntimeError):
    pass


class MediaJobNotFoundError(MediaJobError):
    pass


class MediaJobAuthorizationError(MediaJobError):
    pass


class MediaJobBusyError(MediaJobError):
    pass


def _now_iso():
    return datetime.now(timezone.utc).isoformat()


class MediaJobManager:
    """Run bounded image jobs and keep generated assets private by child."""

    def __init__(
        self,
        root,
        *,
        image_client,
        music_client=None,
        max_active_total=4,
        max_active_per_child=1,
        max_asset_bytes=12 * 1024 * 1024,
        max_audio_bytes=24 * 1024 * 1024,
        max_stored_images=100,
    ):
        self.root = Path(root).expanduser().resolve()
        self.jobs_dir = self.root / "jobs"
        self.assets_dir = self.root / "assets"
        self.image_client = image_client
        self.music_client = music_client
        self.max_active_total = max(1, int(max_active_total))
        self.max_active_per_child = max(1, int(max_active_per_child))
        self.max_asset_bytes = max(1024, int(max_asset_bytes))
        self.max_audio_bytes = max(1024, int(max_audio_bytes))
        self.max_stored_images = max(1, int(max_stored_images))
        self._lock = threading.RLock()
        self._worker_slots = threading.BoundedSemaphore(self.max_active_total)
        for directory in (self.root, self.jobs_dir, self.assets_dir):
            directory.mkdir(parents=True, exist_ok=True, mode=0o700)
            directory.chmod(0o700)
        self._mark_interrupted_jobs_failed()
        self._prune_terminal_jobs()

    def create_image_job(self, child_id, prompt, aspect_ratio="1:1"):
        child_id = str(child_id or "").strip()
        if not child_id:
            raise MediaJobAuthorizationError("child identity is required")
        prompt, aspect_ratio = self.image_client.validate_request(
            prompt, aspect_ratio
        )
        with self._lock:
            active_jobs = [
                job for job in self._all_jobs_unlocked()
                if job.get("status") in _ACTIVE_STATUSES
            ]
            if len(active_jobs) >= self.max_active_total:
                raise MediaJobBusyError("media queue is full")
            child_active = sum(
                1 for job in active_jobs if job.get("child_id") == child_id
            )
            if child_active >= self.max_active_per_child:
                raise MediaJobBusyError("child already has an active media job")
            job_id = secrets.token_urlsafe(24)
            now = _now_iso()
            job = {
                "job_id": job_id,
                "child_id": child_id,
                "kind": "image",
                "status": "queued",
                "created_at": now,
                "updated_at": now,
            }
            self._write_job_unlocked(job)
        thread = threading.Thread(
            target=self._run_image_job,
            args=(job_id, prompt, aspect_ratio),
            daemon=True,
            name=f"chengcheng-image-{job_id[:8]}",
        )
        thread.start()
        return self.public_job(job)

    def create_song_job(
        self, child_id, prompt, lyrics, title="橙橙唱的歌", vocals=""
    ):
        child_id = str(child_id or "").strip()
        if not child_id:
            raise MediaJobAuthorizationError("child identity is required")
        if self.music_client is None:
            raise MediaJobError("music generation is unavailable")
        prompt, lyrics, vocals = self.music_client.validate_request(
            prompt, lyrics, vocals
        )
        title = str(title or "橙橙唱的歌").strip()[:120] or "橙橙唱的歌"
        with self._lock:
            active_jobs = [
                job
                for job in self._all_jobs_unlocked()
                if job.get("status") in _ACTIVE_STATUSES
            ]
            if len(active_jobs) >= self.max_active_total:
                raise MediaJobBusyError("media queue is full")
            child_active = sum(
                1 for job in active_jobs if job.get("child_id") == child_id
            )
            if child_active >= self.max_active_per_child:
                raise MediaJobBusyError("child already has an active media job")
            job_id = secrets.token_urlsafe(24)
            now = _now_iso()
            job = {
                "job_id": job_id,
                "child_id": child_id,
                "kind": "song",
                "title": title,
                "status": "queued",
                "created_at": now,
                "updated_at": now,
            }
            self._write_job_unlocked(job)
        threading.Thread(
            target=self._run_song_job,
            args=(job_id, prompt, lyrics, vocals),
            daemon=True,
            name=f"chengcheng-song-{job_id[:8]}",
        ).start()
        return self.public_job(job)

    def get_job(self, child_id, job_id):
        job = self._load_job(job_id)
        self._authorize(job, child_id)
        return self.public_job(job)

    def get_asset(self, child_id, job_id):
        job = self._load_job(job_id)
        self._authorize(job, child_id)
        if job.get("status") != "ready":
            raise MediaJobNotFoundError("media asset is not ready")
        filename = job.get("asset_filename")
        expected = f"{job_id}.audio" if job.get("kind") == "song" else f"{job_id}.image"
        if not isinstance(filename, str) or filename != expected:
            raise MediaJobNotFoundError("media asset is unavailable")
        path = self.assets_dir / filename
        try:
            size = path.stat().st_size
            limit = self.max_audio_bytes if job.get("kind") == "song" else self.max_asset_bytes
            if size <= 0 or size > limit:
                raise MediaJobNotFoundError("media asset is unavailable")
            data = path.read_bytes()
        except OSError as error:
            raise MediaJobNotFoundError("media asset is unavailable") from error
        return data, str(job.get("mime_type") or "application/octet-stream")

    def open_song_stream(self, child_id, job_id):
        """Return a child-authorized iterator over a growing private MP3 file."""
        job = self._load_job(job_id)
        self._authorize(job, child_id)
        if job.get("kind") != "song":
            raise MediaJobNotFoundError("song stream is unavailable")
        if job.get("status") == "failed":
            raise MediaJobNotFoundError("song stream is unavailable")
        output_path = self.assets_dir / f"{job_id}.audio"

        def stream():
            offset = 0
            while True:
                try:
                    with output_path.open("rb") as handle:
                        handle.seek(offset)
                        while True:
                            chunk = handle.read(64 * 1024)
                            if not chunk:
                                break
                            offset += len(chunk)
                            yield chunk
                except FileNotFoundError:
                    pass
                except OSError:
                    return

                try:
                    current = self._load_job(job_id)
                except MediaJobNotFoundError:
                    return
                status = current.get("status")
                if status == "failed":
                    return
                if status == "ready":
                    try:
                        size = output_path.stat().st_size
                    except OSError:
                        return
                    if offset >= size:
                        return
                time.sleep(0.08)

        return stream()

    def public_job(self, job):
        result = {
            key: job[key]
            for key in ("job_id", "kind", "status", "created_at", "updated_at")
            if key in job
        }
        if job.get("title"):
            result["title"] = job["title"]
        if job.get("kind") == "song" and job.get("status") in _ACTIVE_STATUSES:
            result["stream_url"] = f"/api/media/streams/{job['job_id']}"
        if job.get("status") == "ready":
            result["asset_url"] = f"/api/media/assets/{job['job_id']}"
            result["mime_type"] = job.get("mime_type", "image/jpeg")
        elif job.get("status") == "failed":
            result["error"] = "generation_failed"
        return result

    def _run_image_job(self, job_id, prompt, aspect_ratio):
        with self._worker_slots:
            output_path = self.assets_dir / f"{job_id}.image"
            try:
                self._update_job(job_id, status="running")
                mime_type = self.image_client.generate_image(
                    prompt,
                    output_path,
                    aspect_ratio=aspect_ratio,
                    max_output_bytes=self.max_asset_bytes,
                )
                self._update_job(
                    job_id,
                    status="ready",
                    asset_filename=output_path.name,
                    mime_type=mime_type,
                )
            except Exception:
                try:
                    output_path.unlink(missing_ok=True)
                except OSError:
                    pass
                self._update_job(job_id, status="failed")
            finally:
                self._prune_terminal_jobs()

    def _run_song_job(self, job_id, prompt, lyrics, vocals):
        with self._worker_slots:
            output_path = self.assets_dir / f"{job_id}.audio"
            try:
                self._update_job(job_id, status="running")
                total = 0
                header = b""
                fd = os.open(
                    output_path,
                    os.O_WRONLY | os.O_CREAT | os.O_TRUNC,
                    0o600,
                )
                with os.fdopen(fd, "wb", buffering=0) as handle:
                    for chunk in self.music_client.stream_song(
                        prompt, lyrics, vocals=vocals
                    ):
                        if not isinstance(chunk, (bytes, bytearray)) or not chunk:
                            continue
                        chunk = bytes(chunk)
                        total += len(chunk)
                        if total > self.max_audio_bytes:
                            raise MediaJobError("generated song is too large")
                        if len(header) < 4:
                            header += chunk[: 4 - len(header)]
                        handle.write(chunk)
                if total <= 0 or not (
                    header.startswith(b"ID3")
                    or (
                        len(header) >= 2
                        and header[0] == 0xFF
                        and header[1] & 0xE0 == 0xE0
                    )
                ):
                    raise MediaJobError("generated song is invalid")
                output_path.chmod(0o600)
                self._update_job(
                    job_id,
                    status="ready",
                    asset_filename=output_path.name,
                    mime_type="audio/mpeg",
                )
            except Exception:
                try:
                    output_path.unlink(missing_ok=True)
                except OSError:
                    pass
                self._update_job(job_id, status="failed")
            finally:
                self._prune_terminal_jobs()

    def _authorize(self, job, child_id):
        if job.get("child_id") != str(child_id or ""):
            raise MediaJobAuthorizationError("media job belongs to another child")

    def _job_path(self, job_id):
        if not isinstance(job_id, str) or not _JOB_ID_RE.fullmatch(job_id):
            raise MediaJobNotFoundError("media job not found")
        return self.jobs_dir / f"{job_id}.json"

    def _load_job(self, job_id):
        path = self._job_path(job_id)
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            raise MediaJobNotFoundError("media job not found") from error
        if not isinstance(payload, dict) or payload.get("job_id") != job_id:
            raise MediaJobNotFoundError("media job not found")
        return payload

    def _all_jobs_unlocked(self):
        jobs = []
        for path in self.jobs_dir.glob("*.json"):
            try:
                job = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            if isinstance(job, dict):
                jobs.append(job)
        return jobs

    def _write_job_unlocked(self, job):
        path = self._job_path(job["job_id"])
        temp_path = path.with_suffix(f".{secrets.token_hex(6)}.tmp")
        data = json.dumps(job, ensure_ascii=False, separators=(",", ":"))
        fd = os.open(temp_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write(data)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temp_path, path)
            path.chmod(0o600)
        finally:
            try:
                temp_path.unlink(missing_ok=True)
            except OSError:
                pass

    def _update_job(self, job_id, **changes):
        with self._lock:
            job = self._load_job(job_id)
            job.update(changes)
            job["updated_at"] = _now_iso()
            self._write_job_unlocked(job)
            return job

    def _mark_interrupted_jobs_failed(self):
        with self._lock:
            for job in self._all_jobs_unlocked():
                if job.get("status") not in _ACTIVE_STATUSES:
                    continue
                job["status"] = "queued"
                job["updated_at"] = _now_iso()
                self._write_job_unlocked(job)

    def _prune_terminal_jobs(self):
        with self._lock:
            terminal = [
                job for job in self._all_jobs_unlocked()
                if job.get("status") not in _ACTIVE_STATUSES
            ]
            terminal.sort(
                key=lambda job: str(job.get("updated_at") or ""), reverse=True
            )
            for job in terminal[self.max_stored_images:]:
                job_id = job.get("job_id")
                if not isinstance(job_id, str):
                    continue
                try:
                    (self.assets_dir / f"{job_id}.image").unlink(missing_ok=True)
                    (self.assets_dir / f"{job_id}.audio").unlink(missing_ok=True)
                    self._job_path(job_id).unlink(missing_ok=True)
                except OSError:
                    continue
