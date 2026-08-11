"""Backend-only speech adapters for ChengCheng."""

from __future__ import annotations

import io
import shutil
import subprocess


MAX_TTS_CHARACTERS = 10_000
MAX_TTS_AUDIO_BYTES = 10 * 1024 * 1024
MAX_STT_AUDIO_BYTES = 4 * 1024 * 1024
MIN_STT_AUDIO_BYTES = 256


class SpeechError(RuntimeError):
    """Base class for speech failures safe to map at the HTTP boundary."""


class SpeechNotConfiguredError(SpeechError):
    pass


class SpeechValidationError(SpeechError):
    pass


class SpeechProviderError(SpeechError):
    pass


class SpeechNoMatchError(SpeechError):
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
            audio = audio[len(b"/dev/stdout\n") :]
        if not audio or len(audio) > MAX_TTS_AUDIO_BYTES or not _looks_like_mp3(audio):
            raise SpeechProviderError("speech command returned invalid audio")
        return audio


class GoogleSpeechTranscriber:
    """Convert browser audio in memory and transcribe it without persisting files."""

    def __init__(
        self,
        *,
        command: str = "ffmpeg",
        language: str = "zh-CN",
        timeout: float = 30,
        runner=subprocess.run,
        which=shutil.which,
        recognizer_factory=None,
        audio_file_factory=None,
        unknown_value_error=None,
        request_error=None,
    ):
        self.command = str(command or "ffmpeg").strip()
        self.language = str(language or "zh-CN").strip()
        self.timeout = float(timeout)
        self._runner = runner
        self._which = which
        if recognizer_factory is None or audio_file_factory is None:
            try:
                import speech_recognition as sr
            except ImportError as error:
                raise SpeechNotConfiguredError(
                    "SpeechRecognition package is not available"
                ) from error
            recognizer_factory = recognizer_factory or sr.Recognizer
            audio_file_factory = audio_file_factory or sr.AudioFile
            unknown_value_error = unknown_value_error or sr.UnknownValueError
            request_error = request_error or sr.RequestError
        self._recognizer_factory = recognizer_factory
        self._audio_file_factory = audio_file_factory
        self._unknown_value_error = unknown_value_error or ()
        self._request_error = request_error or ()
        if not self.command or not self.language:
            raise SpeechNotConfiguredError("transcription configuration is incomplete")

    def transcribe(self, audio: bytes) -> str:
        if not isinstance(audio, (bytes, bytearray)):
            raise SpeechValidationError("audio bytes are required")
        audio = bytes(audio)
        if len(audio) < MIN_STT_AUDIO_BYTES:
            raise SpeechNoMatchError("audio is too short")
        if len(audio) > MAX_STT_AUDIO_BYTES:
            raise SpeechValidationError("audio is too large")

        executable = self._which(self.command)
        if not executable:
            raise SpeechNotConfiguredError("ffmpeg command is not available")
        command = [
            executable,
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            "pipe:0",
            "-vn",
            "-ac",
            "1",
            "-ar",
            "16000",
            "-f",
            "wav",
            "pipe:1",
        ]
        try:
            result = self._runner(
                command,
                input=audio,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                timeout=self.timeout,
                check=False,
            )
        except subprocess.TimeoutExpired as error:
            raise SpeechProviderError("audio conversion timed out") from error
        except OSError as error:
            raise SpeechProviderError("audio conversion failed to start") from error
        wav = bytes(result.stdout or b"")
        if result.returncode != 0 or not wav.startswith(b"RIFF"):
            raise SpeechValidationError("browser audio could not be decoded")

        recognizer = self._recognizer_factory()
        try:
            with self._audio_file_factory(io.BytesIO(wav)) as source:
                audio_data = recognizer.record(source)
            text = recognizer.recognize_google(audio_data, language=self.language)
        except self._unknown_value_error as error:
            raise SpeechNoMatchError("speech was not recognized") from error
        except self._request_error as error:
            raise SpeechProviderError("transcription provider unavailable") from error
        except SpeechError:
            raise
        except Exception as error:
            raise SpeechProviderError("transcription failed") from error
        text = str(text or "").strip()
        if not text:
            raise SpeechNoMatchError("speech was not recognized")
        return text
