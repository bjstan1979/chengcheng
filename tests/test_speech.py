import subprocess
import unittest

from chengcheng.speech import (
    GoogleSpeechTranscriber,
    MmxSpeechClient,
    SpeechNoMatchError,
    SpeechNotConfiguredError,
    SpeechProviderError,
    SpeechValidationError,
)


class FakeRunner:
    def __init__(self, stdout=b"ID3fake-mp3", returncode=0):
        self.stdout = stdout
        self.returncode = returncode
        self.calls = []

    def __call__(self, command, **kwargs):
        self.calls.append((command, kwargs))
        return subprocess.CompletedProcess(
            command, self.returncode, stdout=self.stdout, stderr=b""
        )




class FakeAudioFile:
    def __init__(self, stream):
        self.stream = stream

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False


class FakeUnknownValueError(Exception):
    pass


class FakeRequestError(Exception):
    pass


class FakeRecognizer:
    def __init__(self, text="橙橙你好", error=None):
        self.text = text
        self.error = error
        self.recorded = None

    def record(self, source):
        self.recorded = source
        return b"normalized-audio"

    def recognize_google(self, audio, language):
        if self.error:
            raise self.error
        assert audio == b"normalized-audio"
        assert language == "zh-CN"
        return self.text


class SpeechAdapterTests(unittest.TestCase):
    def client(self, runner, which=lambda _command: "/usr/bin/mmx"):
        return MmxSpeechClient(
            command="mmx",
            voice="Chinese (Mandarin)_Cute_Spirit",
            model="speech-2.8-hd",
            runner=runner,
            which=which,
        )


    def transcriber(self, runner, recognizer):
        return GoogleSpeechTranscriber(
            runner=runner,
            which=lambda _command: "/usr/bin/ffmpeg",
            recognizer_factory=lambda: recognizer,
            audio_file_factory=FakeAudioFile,
            unknown_value_error=FakeUnknownValueError,
            request_error=FakeRequestError,
        )

    def test_transcribes_browser_audio_entirely_in_memory(self):
        runner = FakeRunner(stdout=b"RIFFfake-wav")
        recognizer = FakeRecognizer(text="今天想画画")
        text = self.transcriber(runner, recognizer).transcribe(b"webm" * 100)

        self.assertEqual("今天想画画", text)
        command, kwargs = runner.calls[0]
        self.assertEqual("/usr/bin/ffmpeg", command[0])
        self.assertIn("pipe:0", command)
        self.assertIn("pipe:1", command)
        self.assertEqual(b"webm" * 100, kwargs["input"])
        self.assertEqual(30, kwargs["timeout"])

    def test_transcription_maps_no_match_provider_and_bad_audio(self):
        runner = FakeRunner(stdout=b"RIFFfake-wav")
        with self.assertRaises(SpeechNoMatchError):
            self.transcriber(
                runner, FakeRecognizer(error=FakeUnknownValueError())
            ).transcribe(b"webm" * 100)
        with self.assertRaises(SpeechProviderError):
            self.transcriber(
                runner, FakeRecognizer(error=FakeRequestError())
            ).transcribe(b"webm" * 100)
        with self.assertRaises(SpeechValidationError):
            self.transcriber(
                FakeRunner(stdout=b"not-wav"), FakeRecognizer()
            ).transcribe(b"webm" * 100)
        with self.assertRaises(SpeechNoMatchError):
            self.transcriber(runner, FakeRecognizer()).transcribe(b"tiny")

    def test_streams_text_to_mmx_without_putting_text_in_argv(self):
        runner = FakeRunner()
        audio = self.client(runner).synthesize_mp3("你好，橙橙！")

        self.assertEqual(b"ID3fake-mp3", audio)
        command, kwargs = runner.calls[0]
        self.assertEqual(
            [
                "/usr/bin/mmx", "speech", "generate", "--text-file", "-",
                "--voice", "Chinese (Mandarin)_Cute_Spirit", "--model", "speech-2.8-hd",
                "--format", "mp3", "--out", "/dev/stdout", "--quiet", "--non-interactive",
            ],
            command,
        )
        self.assertNotIn("你好", " ".join(command))
        self.assertEqual("你好，橙橙！".encode(), kwargs["input"])
        self.assertEqual(45, kwargs["timeout"])

    def test_accepts_mpeg_frame_without_id3_tag(self):
        audio = self.client(FakeRunner(stdout=b"\xff\xfb\x90\x64" + b"x")).synthesize_mp3("好")
        self.assertTrue(audio.startswith(b"\xff\xfb"))

    def test_rejects_missing_mmx_and_invalid_audio(self):
        with self.assertRaises(SpeechNotConfiguredError):
            self.client(FakeRunner(), which=lambda _command: None).synthesize_mp3("好")
        with self.assertRaises(SpeechProviderError):
            self.client(FakeRunner(stdout=b"not-audio")).synthesize_mp3("好")

    def test_normalizes_command_failures_and_timeouts(self):
        with self.assertRaises(SpeechProviderError):
            self.client(FakeRunner(returncode=1)).synthesize_mp3("好")

        def timeout_runner(*_args, **_kwargs):
            raise subprocess.TimeoutExpired("mmx", 45)

        with self.assertRaises(SpeechProviderError):
            self.client(timeout_runner).synthesize_mp3("好")

    def test_validates_text_before_starting_process(self):
        runner = FakeRunner()
        with self.assertRaises(SpeechValidationError):
            self.client(runner).synthesize_mp3(" ")
        with self.assertRaises(SpeechValidationError):
            self.client(runner).synthesize_mp3("好" * 10_001)
        self.assertEqual([], runner.calls)


if __name__ == "__main__":
    unittest.main()
