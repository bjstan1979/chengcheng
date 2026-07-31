"""Backend-only MiniMax speech adapter for ChengCheng."""

from __future__ import annotations

import shutil
import subprocess


MAX_TTS_CHARACTERS = 10_000
MAX_TTS_AUDIO_BYTES = 10 * 1024 * 1024


class SpeechError(RuntimeError):
    """Base class for speech failures safe to map at the HTTP boundary."""


class SpeechNotConfiguredError(SpeechError):
    pass


class SpeechValidationError(SpeechError):
    pass


class SpeechProviderError(SpeechError):
    pass


def _looks_like_mp3(audio: bytes) -> bool:
    if audio.startswith(b"ID3"):
        return True
    if len(audio) >= 2 and audio[0] == 0xFF and audio[1] & 0xE0 == 0xE0:
        return True
    # `mmx --out /dev/stdout` prepends a small MiniMax metadata block before
    # the first MPEG frame. Accept it while still requiring a real frame.
    return any(
        audio[offset] == 0xFF and audio[offset + 1] & 0xE0 == 0xE0
        for offset in range(min(4095, len(audio) - 1))
    )


class MmxSpeechClient:
    def __init__(
        self,
        *,
        command: str = "mmx",
        voice: str = "Chinese (Mandarin)_Cute_Spirit",
        model: str = "speech-2.8-hd",
        timeout: float = 45,
        runner=subprocess.run,
        which=shutil.which,
    ):
        self.command = str(command or "mmx").strip()
        self.voice = str(voice or "Chinese (Mandarin)_Cute_Spirit").strip()
        self.model = str(model or "speech-2.8-hd").strip()
        self.timeout = float(timeout)
        self._runner = runner
        self._which = which
        if not self.command or not self.voice or not self.model:
            raise SpeechNotConfiguredError("speech configuration is incomplete")

    def synthesize_mp3(self, text: str) -> bytes:
        if not isinstance(text, str) or not text.strip():
            raise SpeechValidationError("text is required")
        text = text.strip()
        if len(text) > MAX_TTS_CHARACTERS:
            raise SpeechValidationError("text is too long for speech synthesis")

        executable = self._which(self.command)
        if not executable:
            raise SpeechNotConfiguredError("mmx command is not available")
        command = [
            executable,
            "speech",
            "generate",
            "--text-file",
            "-",
            "--voice",
            self.voice,
            "--model",
            self.model,
            "--format",
            "mp3",
            "--out",
            "/dev/stdout",
            "--quiet",
            "--non-interactive",
        ]
        try:
            result = self._runner(
                command,
                input=text.encode("utf-8"),
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                timeout=self.timeout,
                check=False,
            )
        except subprocess.TimeoutExpired as error:
            raise SpeechProviderError("speech generation timed out") from error
        except OSError as error:
            raise SpeechProviderError("speech command failed to start") from error

        if result.returncode != 0:
            raise SpeechProviderError("speech generation failed")
        audio = bytes(result.stdout or b"")
        if audio.startswith(b"/dev/stdout\n"):
            audio = audio[len(b"/dev/stdout\n"):]
        if not audio or len(audio) > MAX_TTS_AUDIO_BYTES or not _looks_like_mp3(audio):
            raise SpeechProviderError("speech command returned invalid audio")
        return audio
