import subprocess
import unittest

from chengcheng.speech import (
    MmxSpeechClient,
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


class SpeechAdapterTests(unittest.TestCase):
    def client(self, runner, which=lambda _command: "/usr/bin/mmx"):
        return MmxSpeechClient(
            command="mmx",
            voice="Chinese (Mandarin)_Cute_Spirit",
            model="speech-2.8-hd",
            runner=runner,
            which=which,
        )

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
