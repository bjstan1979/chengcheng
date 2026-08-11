"""Allowlisted MiniMax CLI adapters for ChengCheng."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
import threading
from datetime import datetime, timedelta, timezone
from pathlib import Path


MAX_SEARCH_QUERY_CHARACTERS = 1_000
MAX_SEARCH_OUTPUT_BYTES = 2 * 1024 * 1024
MAX_SEARCH_RESULTS = 10
MAX_IMAGE_PROMPT_CHARACTERS = 4_000
DEFAULT_MAX_IMAGE_BYTES = 12 * 1024 * 1024
IMAGE_ASPECT_RATIOS = frozenset({"1:1", "16:9", "9:16", "4:3", "3:4"})
VISION_MIME_SUFFIXES = {
    "image/jpeg": ".jpg",
    "image/png": ".png",
    "image/webp": ".webp",
}
MAX_VISION_IMAGE_BYTES = 8 * 1024 * 1024
MAX_VISION_OUTPUT_BYTES = 2 * 1024 * 1024
_SHANGHAI_TIMEZONE = timezone(timedelta(hours=8), name="Asia/Shanghai")


class MmxError(RuntimeError):
    """Base error safe to normalize at ChengCheng's tool boundary."""


class MmxNotConfiguredError(MmxError):
    pass


class MmxValidationError(MmxError):
    pass


class MmxProviderError(MmxError):
    pass


class MmxSearchClient:
    """Run ``mmx search query`` without exposing a general shell interface."""

    def __init__(
        self,
        *,
        command: str = "mmx",
        timeout: float = 30,
        runner=subprocess.run,
        which=shutil.which,
        clock=None,
    ):
        self.command = str(command or "mmx").strip()
        try:
            self.timeout = float(timeout)
        except (TypeError, ValueError) as error:
            raise MmxNotConfiguredError(
                "mmx search configuration is incomplete"
            ) from error
        self._runner = runner
        self._which = which
        self._clock = clock or (lambda: datetime.now(_SHANGHAI_TIMEZONE))
        if not self.command or self.timeout <= 0:
            raise MmxNotConfiguredError("mmx search configuration is incomplete")

    def search(self, query: str) -> dict:
        if not isinstance(query, str) or not query.strip():
            raise MmxValidationError("search query is required")
        query = query.strip()
        if len(query) > MAX_SEARCH_QUERY_CHARACTERS:
            raise MmxValidationError("search query is too long")

        executable = self._which(self.command)
        if not executable:
            raise MmxNotConfiguredError("mmx command is not available")
        command = [
            executable,
            "search",
            "query",
            "--q",
            query,
            "--output",
            "json",
            "--quiet",
            "--non-interactive",
        ]
        try:
            result = self._runner(
                command,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                timeout=self.timeout,
                check=False,
            )
        except subprocess.TimeoutExpired as error:
            raise MmxProviderError("mmx search timed out") from error
        except OSError as error:
            raise MmxProviderError("mmx search failed to start") from error
        if result.returncode != 0:
            raise MmxProviderError("mmx search failed")

        raw = bytes(result.stdout or b"")
        if not raw or len(raw) > MAX_SEARCH_OUTPUT_BYTES:
            raise MmxProviderError("mmx search returned invalid output")
        try:
            payload = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as error:
            raise MmxProviderError("mmx search returned invalid JSON") from error
        organic = payload.get("organic") if isinstance(payload, dict) else None
        if not isinstance(organic, list):
            organic = []

        results = []
        for item in organic[:MAX_SEARCH_RESULTS]:
            if not isinstance(item, dict):
                continue
            normalized = {
                "title": str(item.get("title") or "").strip()[:500],
                "link": str(item.get("link") or "").strip()[:2_000],
                "snippet": str(item.get("snippet") or "").strip()[:4_000],
                "date": str(item.get("date") or "").strip()[:100],
            }
            if any(normalized.values()):
                results.append(normalized)
        searched_at = self._clock()
        if searched_at.tzinfo is None:
            searched_at = searched_at.replace(tzinfo=_SHANGHAI_TIMEZONE)
        else:
            searched_at = searched_at.astimezone(_SHANGHAI_TIMEZONE)
        return {
            "query": query,
            "current_date": searched_at.date().isoformat(),
            "searched_at": searched_at.isoformat(timespec="seconds"),
            "timezone": "Asia/Shanghai",
            "results": results,
        }


class MmxImageClient:
    """Generate one image into a caller-provided private local path."""

    def __init__(
        self,
        *,
        command: str = "mmx",
        model: str = "image-01",
        timeout: float = 180,
        runner=subprocess.run,
        which=shutil.which,
    ):
        self.command = str(command or "mmx").strip()
        self.model = str(model or "image-01").strip()
        try:
            self.timeout = float(timeout)
        except (TypeError, ValueError) as error:
            raise MmxNotConfiguredError(
                "mmx image configuration is incomplete"
            ) from error
        self._runner = runner
        self._which = which
        if not self.command or not self.model or self.timeout <= 0:
            raise MmxNotConfiguredError("mmx image configuration is incomplete")

    def validate_request(self, prompt, aspect_ratio="1:1"):
        if not isinstance(prompt, str) or not prompt.strip():
            raise MmxValidationError("image prompt is required")
        prompt = prompt.strip()
        if len(prompt) > MAX_IMAGE_PROMPT_CHARACTERS:
            raise MmxValidationError("image prompt is too long")
        aspect_ratio = str(aspect_ratio or "1:1").strip()
        if aspect_ratio not in IMAGE_ASPECT_RATIOS:
            raise MmxValidationError("unsupported image aspect ratio")
        return prompt, aspect_ratio

    def generate_image(
        self,
        prompt,
        output_path,
        *,
        aspect_ratio="1:1",
        max_output_bytes=DEFAULT_MAX_IMAGE_BYTES,
    ):
        prompt, aspect_ratio = self.validate_request(prompt, aspect_ratio)
        executable = self._which(self.command)
        if not executable:
            raise MmxNotConfiguredError("mmx command is not available")
        output_path = Path(output_path).expanduser().resolve()
        output_path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        command = [
            executable,
            "image",
            "generate",
            "--prompt",
            prompt,
            "--model",
            self.model,
            "--aspect-ratio",
            aspect_ratio,
            "--n",
            "1",
            "--out",
            str(output_path),
            "--quiet",
            "--non-interactive",
        ]
        try:
            result = self._runner(
                command,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                timeout=self.timeout,
                check=False,
            )
        except subprocess.TimeoutExpired as error:
            raise MmxProviderError("mmx image generation timed out") from error
        except OSError as error:
            raise MmxProviderError("mmx image generation failed to start") from error
        if result.returncode != 0:
            raise MmxProviderError("mmx image generation failed")
        try:
            size = output_path.stat().st_size
            if size <= 0 or size > int(max_output_bytes):
                raise MmxProviderError("mmx image generation returned invalid output")
            with output_path.open("rb") as handle:
                header = handle.read(16)
            mime_type = _detect_image_mime(header)
            if not mime_type:
                raise MmxProviderError("mmx image generation returned invalid image")
            os.chmod(output_path, 0o600)
            return mime_type
        except OSError as error:
            raise MmxProviderError("mmx image generation did not create an image") from error


def _detect_image_mime(header):
    if header.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if header.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if header.startswith((b"GIF87a", b"GIF89a")):
        return "image/gif"
    if header.startswith(b"RIFF") and header[8:12] == b"WEBP":
        return "image/webp"
    return None


class MmxVisionClient:
    """Describe an in-memory child image through a short-lived private file."""

    def __init__(self, *, command="mmx", timeout=90, runner=subprocess.run, which=shutil.which):
        self.command = str(command or "mmx").strip()
        try:
            self.timeout = float(timeout)
        except (TypeError, ValueError) as error:
            raise MmxNotConfiguredError("mmx vision configuration is incomplete") from error
        self._runner = runner
        self._which = which
        if not self.command or self.timeout <= 0:
            raise MmxNotConfiguredError("mmx vision configuration is incomplete")

    def describe(self, image, mime_type):
        if not isinstance(image, (bytes, bytearray)) or not image:
            raise MmxValidationError("image is required")
        image = bytes(image)
        if len(image) > MAX_VISION_IMAGE_BYTES:
            raise MmxValidationError("image is too large")
        suffix = VISION_MIME_SUFFIXES.get(str(mime_type or "").split(";", 1)[0].lower())
        if not suffix:
            raise MmxValidationError("unsupported image type")
        if _detect_image_mime(image[:16]) != str(mime_type).split(";", 1)[0].lower():
            raise MmxValidationError("image content does not match its type")
        executable = self._which(self.command)
        if not executable:
            raise MmxNotConfiguredError("mmx command is not available")
        temp_root = Path(tempfile.gettempdir()) / "chengcheng-vision"
        temp_root.mkdir(parents=True, exist_ok=True, mode=0o700)
        temp_root.chmod(0o700)
        fd, temp_name = tempfile.mkstemp(prefix="vision-", suffix=suffix, dir=temp_root)
        temp_path = Path(temp_name)
        try:
            os.fchmod(fd, 0o600)
            with os.fdopen(fd, "wb") as handle:
                handle.write(image)
                handle.flush()
                os.fsync(handle.fileno())
            try:
                result = self._runner([
                    executable, "vision", "describe", "--image", str(temp_path),
                    "--output", "json", "--quiet", "--non-interactive",
                ], stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=self.timeout, check=False)
            except subprocess.TimeoutExpired as error:
                raise MmxProviderError("mmx vision timed out") from error
            except OSError as error:
                raise MmxProviderError("mmx vision failed to start") from error
            if result.returncode != 0:
                raise MmxProviderError("mmx vision failed")
            raw = bytes(result.stdout or b"")
            if not raw or len(raw) > MAX_VISION_OUTPUT_BYTES:
                raise MmxProviderError("mmx vision returned invalid output")
            try:
                payload = json.loads(raw.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as error:
                raise MmxProviderError("mmx vision returned invalid JSON") from error
            content = str(payload.get("content") or "").strip() if isinstance(payload, dict) else ""
            if not content:
                raise MmxProviderError("mmx vision returned no description")
            return content[:12_000]
        finally:
            try:
                temp_path.unlink(missing_ok=True)
            except OSError:
                pass


MAX_MUSIC_PROMPT_CHARACTERS = 2_000
MAX_MUSIC_LYRICS_CHARACTERS = 3_500
MAX_MUSIC_VOCALS_CHARACTERS = 500
DEFAULT_MAX_MUSIC_BYTES = 24 * 1024 * 1024


def _is_mpeg_audio_header(header):
    return header.startswith(b"ID3") or (
        len(header) >= 2 and header[0] == 0xFF and header[1] & 0xE0 == 0xE0
    )


class MmxMusicClient:
    """Generate complete or progressively streamed MP3 songs with mmx."""

    def __init__(
        self,
        *,
        command="mmx",
        model="music-3.0",
        timeout=240,
        runner=subprocess.run,
        popen=subprocess.Popen,
        which=shutil.which,
    ):
        self.command = str(command or "mmx").strip()
        self.model = str(model or "music-3.0").strip()
        try:
            self.timeout = float(timeout)
        except (TypeError, ValueError) as error:
            raise MmxNotConfiguredError("mmx music configuration is incomplete") from error
        self._runner = runner
        self._popen = popen
        self._which = which
        if not self.command or not self.model or self.timeout <= 0:
            raise MmxNotConfiguredError("mmx music configuration is incomplete")

    def validate_request(self, prompt, lyrics, vocals=""):
        if not isinstance(prompt, str) or not prompt.strip():
            raise MmxValidationError("music prompt is required")
        if not isinstance(lyrics, str) or not lyrics.strip():
            raise MmxValidationError("song lyrics are required")
        if vocals is None:
            vocals = ""
        if not isinstance(vocals, str):
            raise MmxValidationError("song vocals must be text")
        prompt, lyrics, vocals = prompt.strip(), lyrics.strip(), vocals.strip()
        if len(prompt) > MAX_MUSIC_PROMPT_CHARACTERS:
            raise MmxValidationError("music prompt is too long")
        if len(lyrics) > MAX_MUSIC_LYRICS_CHARACTERS:
            raise MmxValidationError("song lyrics are too long")
        if len(vocals) > MAX_MUSIC_VOCALS_CHARACTERS:
            raise MmxValidationError("song vocals are too long")
        return prompt, lyrics, vocals

    def _command(self, executable, prompt, vocals, *, stream, output_path=None):
        command = [
            executable,
            "music",
            "generate",
            "--prompt",
            prompt,
            "--lyrics-file",
            "-",
            "--model",
            self.model,
        ]
        if vocals:
            command.extend(["--vocals", vocals])
        command.extend(["--format", "mp3"])
        if stream:
            command.append("--stream")
        elif output_path is not None:
            command.extend(["--out", str(output_path)])
        command.extend(["--quiet", "--non-interactive"])
        return command

    def _executable(self):
        executable = self._which(self.command)
        if not executable:
            raise MmxNotConfiguredError("mmx command is not available")
        return executable

    def generate_song(
        self,
        prompt,
        lyrics,
        output_path,
        *,
        vocals="",
        max_output_bytes=DEFAULT_MAX_MUSIC_BYTES,
    ):
        prompt, lyrics, vocals = self.validate_request(prompt, lyrics, vocals)
        executable = self._executable()
        output_path = Path(output_path).expanduser().resolve()
        output_path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        command = self._command(
            executable, prompt, vocals, stream=False, output_path=output_path
        )
        try:
            result = self._runner(
                command,
                input=lyrics.encode("utf-8"),
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                timeout=self.timeout,
                check=False,
            )
        except subprocess.TimeoutExpired as error:
            raise MmxProviderError("mmx music generation timed out") from error
        except OSError as error:
            raise MmxProviderError("mmx music generation failed to start") from error
        if result.returncode != 0:
            raise MmxProviderError("mmx music generation failed")
        try:
            size = output_path.stat().st_size
            if size <= 0 or size > int(max_output_bytes):
                raise MmxProviderError("mmx music generation returned invalid output")
            with output_path.open("rb") as handle:
                header = handle.read(4)
            if not _is_mpeg_audio_header(header):
                raise MmxProviderError("mmx music generation returned invalid audio")
            os.chmod(output_path, 0o600)
            return "audio/mpeg"
        except OSError as error:
            raise MmxProviderError("mmx music generation did not create audio") from error

    def stream_song(self, prompt, lyrics, *, vocals=""):
        """Yield raw MP3 chunks from ``mmx music generate --stream``."""
        prompt, lyrics, vocals = self.validate_request(prompt, lyrics, vocals)
        executable = self._executable()
        command = self._command(executable, prompt, vocals, stream=True)
        try:
            process = self._popen(
                command,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                bufsize=0,
            )
        except OSError as error:
            raise MmxProviderError("mmx music generation failed to start") from error

        timed_out = threading.Event()

        def stop_for_timeout():
            timed_out.set()
            try:
                process.kill()
            except OSError:
                pass

        timer = threading.Timer(self.timeout, stop_for_timeout)
        timer.daemon = True
        timer.start()
        try:
            if process.stdin is None or process.stdout is None:
                raise MmxProviderError("mmx music streaming pipes are unavailable")
            process.stdin.write(lyrics.encode("utf-8"))
            process.stdin.close()
            while True:
                chunk = process.stdout.read(64 * 1024)
                if not chunk:
                    break
                yield bytes(chunk)
            return_code = process.wait()
            if timed_out.is_set():
                raise MmxProviderError("mmx music generation timed out")
            if return_code != 0:
                raise MmxProviderError("mmx music generation failed")
        finally:
            timer.cancel()
            try:
                if process.poll() is None:
                    process.kill()
            except OSError:
                pass
            for pipe in (getattr(process, "stdin", None), getattr(process, "stdout", None)):
                try:
                    if pipe is not None and not pipe.closed:
                        pipe.close()
                except OSError:
                    pass
