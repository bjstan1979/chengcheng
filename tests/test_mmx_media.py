import json
import subprocess
from datetime import datetime
import unittest
from types import SimpleNamespace

from chengcheng.mmx_media import (
    MAX_SEARCH_QUERY_CHARACTERS,
    MAX_SEARCH_OUTPUT_BYTES,
    MmxNotConfiguredError,
    MmxProviderError,
    MmxSearchClient,
    MmxValidationError,
)


class FakeRunner:
    def __init__(self, *, stdout=b'{"organic": []}', stderr=b'', returncode=0):
        self.stdout = stdout
        self.stderr = stderr
        self.returncode = returncode
        self.calls = []

    def __call__(self, command, **kwargs):
        self.calls.append((list(command), dict(kwargs)))
        return SimpleNamespace(
            stdout=self.stdout,
            stderr=self.stderr,
            returncode=self.returncode,
        )


class MmxSearchClientTests(unittest.TestCase):
    def client(
        self, runner, *, which=lambda _command: "/usr/bin/mmx", timeout=30,
        clock=lambda: datetime.fromisoformat("2026-08-11T23:30:00+08:00"),
    ):
        return MmxSearchClient(
            command="mmx",
            timeout=timeout,
            runner=runner,
            which=which,
            clock=clock,
        )

    def test_runs_exact_search_argv_and_normalizes_organic_results(self):
        query = "今天有什么新的太空新闻"
        runner = FakeRunner(stdout=json.dumps({
            "organic": [
                {
                    "title": " 新发现 ",
                    "link": "https://example.com/news",
                    "snippet": " 一段摘要 ",
                    "date": "2026-08-11 07:25:30",
                },
                "not-an-object",
            ]
        }, ensure_ascii=False).encode())

        payload = self.client(runner).search(query)

        command, kwargs = runner.calls[0]
        self.assertEqual(
            [
                "/usr/bin/mmx", "search", "query", "--q", query,
                "--output", "json", "--quiet", "--non-interactive",
            ],
            command,
        )
        self.assertIs(query, command[4])
        self.assertEqual(subprocess.PIPE, kwargs["stdout"])
        self.assertEqual(subprocess.PIPE, kwargs["stderr"])
        self.assertEqual(30, kwargs["timeout"])
        self.assertFalse(kwargs["check"])
        self.assertEqual(query, payload["query"])
        self.assertEqual("2026-08-11", payload["current_date"])
        self.assertEqual("2026-08-11T23:30:00+08:00", payload["searched_at"])
        self.assertEqual("Asia/Shanghai", payload["timezone"])
        self.assertEqual(
            [{
                "title": "新发现",
                "link": "https://example.com/news",
                "snippet": "一段摘要",
                "date": "2026-08-11 07:25:30",
            }],
            payload["results"],
        )

    def test_validates_query_before_starting_process(self):
        runner = FakeRunner()
        for query in (None, "", "   ", "好" * (MAX_SEARCH_QUERY_CHARACTERS + 1)):
            with self.subTest(query_type=type(query).__name__, length=len(query or "")):
                with self.assertRaises(MmxValidationError):
                    self.client(runner).search(query)
        self.assertEqual([], runner.calls)

    def test_rejects_missing_command(self):
        runner = FakeRunner()
        with self.assertRaises(MmxNotConfiguredError):
            self.client(runner, which=lambda _command: None).search("天气")
        self.assertEqual([], runner.calls)

        with self.assertRaises(MmxNotConfiguredError):
            self.client(runner, timeout="not-a-number")

    def test_normalizes_timeout_without_exposing_query(self):
        query = "private-child-query-8472"

        def timeout_runner(*_args, **_kwargs):
            raise subprocess.TimeoutExpired("mmx", 30)

        with self.assertRaises(MmxProviderError) as caught:
            self.client(timeout_runner).search(query)
        self.assertNotIn(query, str(caught.exception))

    def test_normalizes_nonzero_and_invalid_json_without_exposing_query(self):
        query = "private-child-query-9173"
        cases = (
            FakeRunner(returncode=1, stderr=query.encode()),
            FakeRunner(stdout=b"not-json"),
            FakeRunner(stdout=b""),
            FakeRunner(stdout=b"x" * (MAX_SEARCH_OUTPUT_BYTES + 1)),
        )
        for runner in cases:
            with self.subTest(returncode=runner.returncode, stdout=runner.stdout):
                with self.assertRaises(MmxProviderError) as caught:
                    self.client(runner).search(query)
                self.assertNotIn(query, str(caught.exception))


if __name__ == "__main__":
    unittest.main()


class ImageRunner:
    def __init__(self, *, image=b"\x89PNG\r\n\x1a\nimage", returncode=0):
        self.image = image
        self.returncode = returncode
        self.calls = []

    def __call__(self, command, **kwargs):
        self.calls.append((list(command), dict(kwargs)))
        if self.returncode == 0:
            output_path = command[command.index("--out") + 1]
            with open(output_path, "wb") as handle:
                handle.write(self.image)
        return SimpleNamespace(stdout=b"", stderr=b"", returncode=self.returncode)


class MmxImageClientTests(unittest.TestCase):
    def client(self, runner, *, which=lambda _command: "/usr/bin/mmx"):
        from chengcheng.mmx_media import MmxImageClient
        return MmxImageClient(
            command="mmx",
            model="image-01",
            timeout=180,
            runner=runner,
            which=which,
        )

    def test_generates_private_image_with_exact_argv(self):
        import stat
        import tempfile
        from pathlib import Path

        runner = ImageRunner()
        with tempfile.TemporaryDirectory() as td:
            output = Path(td) / "generated.image"
            mime = self.client(runner).generate_image(
                "一只橙色机器人画星星", output, aspect_ratio="16:9"
            )
            self.assertEqual("image/png", mime)
            self.assertEqual(0o600, stat.S_IMODE(output.stat().st_mode))
        command, kwargs = runner.calls[0]
        self.assertEqual(
            [
                "/usr/bin/mmx", "image", "generate", "--prompt",
                "一只橙色机器人画星星", "--model", "image-01",
                "--aspect-ratio", "16:9", "--n", "1", "--out",
                str(output.resolve()), "--quiet", "--non-interactive",
            ],
            command,
        )
        self.assertEqual(180, kwargs["timeout"])
        self.assertFalse(kwargs["check"])

    def test_validates_image_request_before_process_start(self):
        from chengcheng.mmx_media import MAX_IMAGE_PROMPT_CHARACTERS
        import tempfile
        from pathlib import Path

        runner = ImageRunner()
        with tempfile.TemporaryDirectory() as td:
            output = Path(td) / "image"
            for prompt, ratio in (
                ("", "1:1"),
                ("图" * (MAX_IMAGE_PROMPT_CHARACTERS + 1), "1:1"),
                ("画一只猫", "2:1"),
            ):
                with self.subTest(ratio=ratio, length=len(prompt)):
                    with self.assertRaises(MmxValidationError):
                        self.client(runner).generate_image(
                            prompt, output, aspect_ratio=ratio
                        )
        self.assertEqual([], runner.calls)

    def test_normalizes_image_failures_without_exposing_prompt(self):
        import tempfile
        from pathlib import Path

        prompt = "private-image-prompt-5831"
        with tempfile.TemporaryDirectory() as td:
            output = Path(td) / "image"
            cases = (
                self.client(ImageRunner(returncode=1)),
                self.client(ImageRunner(image=b"not-an-image")),
                self.client(ImageRunner(), which=lambda _command: None),
            )
            for client in cases:
                with self.subTest(client=type(client).__name__):
                    with self.assertRaises((MmxProviderError, MmxNotConfiguredError)) as caught:
                        client.generate_image(prompt, output)
                    self.assertNotIn(prompt, str(caught.exception))


class MmxVisionClientTests(unittest.TestCase):
    def test_uses_private_temporary_image_and_deletes_it(self):
        import json
        import os
        from chengcheng.mmx_media import MmxVisionClient

        calls = []
        temp_paths = []
        def runner(command, **kwargs):
            calls.append((list(command), dict(kwargs)))
            path = command[command.index("--image") + 1]
            temp_paths.append(path)
            self.assertTrue(os.path.exists(path))
            self.assertEqual(0o600, os.stat(path).st_mode & 0o777)
            return SimpleNamespace(
                returncode=0,
                stdout=json.dumps({"content": "图里有一个橙色机器人"}, ensure_ascii=False).encode(),
                stderr=b"",
            )

        client = MmxVisionClient(runner=runner, which=lambda _command: "/usr/bin/mmx")
        result = client.describe(b"\x89PNG\r\n\x1a\nimage", "image/png")
        self.assertEqual("图里有一个橙色机器人", result)
        self.assertFalse(os.path.exists(temp_paths[0]))
        command, kwargs = calls[0]
        self.assertEqual(["/usr/bin/mmx", "vision", "describe"], command[:3])
        self.assertTrue(command[command.index("--image") + 1].endswith(".png"))
        self.assertEqual(90, kwargs["timeout"])

    def test_rejects_invalid_vision_images_before_process_start(self):
        from chengcheng.mmx_media import MmxVisionClient, MAX_VISION_IMAGE_BYTES
        runner = FakeRunner()
        client = MmxVisionClient(runner=runner, which=lambda _command: "/usr/bin/mmx")
        for image, mime in (
            (b"", "image/png"),
            (b"not-image", "image/png"),
            (b"\x89PNG\r\n\x1a\nimage", "image/gif"),
            (b"x" * (MAX_VISION_IMAGE_BYTES + 1), "image/jpeg"),
        ):
            with self.assertRaises(MmxValidationError):
                client.describe(image, mime)
        self.assertEqual([], runner.calls)


class MmxMusicClientTests(unittest.TestCase):
    def test_streams_lyrics_over_stdin_and_writes_private_mp3(self):
        import stat,tempfile
        from pathlib import Path
        from chengcheng.mmx_media import MmxMusicClient
        calls=[]
        def runner(command,**kwargs):
            calls.append((list(command),dict(kwargs)))
            Path(command[command.index('--out')+1]).write_bytes(b'ID3song')
            return SimpleNamespace(returncode=0,stdout=b'',stderr=b'')
        with tempfile.TemporaryDirectory() as td:
            out=Path(td)/'song.audio'
            mime=MmxMusicClient(runner=runner,which=lambda _:'/usr/bin/mmx').generate_song(
                '温暖儿童民谣','[Verse]\n一起看星星',out,vocals='柔和女声')
            self.assertEqual('audio/mpeg',mime)
            self.assertEqual(0o600,stat.S_IMODE(out.stat().st_mode))
        command,kwargs=calls[0]
        self.assertIn('--lyrics-file',command);self.assertIn('--vocals',command);self.assertNotIn('一起看星星',' '.join(command))
        self.assertEqual('[Verse]\n一起看星星'.encode(),kwargs['input'])

    def test_stream_song_uses_raw_stdout_and_allows_vocal_choice(self):
        from chengcheng.mmx_media import MmxMusicClient

        calls = []

        class FakeInput:
            def __init__(self):
                self.data = bytearray()
                self.closed = False

            def write(self, data):
                self.data.extend(data)
                return len(data)

            def close(self):
                self.closed = True

        class FakeOutput:
            def __init__(self):
                self.chunks = [b"ID3first-", b"second", b""]
                self.closed = False

            def read(self, _size):
                return self.chunks.pop(0)

            def close(self):
                self.closed = True

        class FakeProcess:
            def __init__(self):
                self.stdin = FakeInput()
                self.stdout = FakeOutput()
                self.return_code = None

            def wait(self):
                self.return_code = 0
                return 0

            def poll(self):
                return self.return_code

            def kill(self):
                self.return_code = -9

        process = FakeProcess()

        def popen(command, **kwargs):
            calls.append((list(command), dict(kwargs)))
            return process

        client = MmxMusicClient(
            popen=popen, which=lambda _command: "/usr/bin/mmx", timeout=5
        )
        chunks = list(client.stream_song(
            "欢快儿童流行乐",
            "[Verse]\n小恐龙去上学",
            vocals="清澈活泼的年轻女声，中文吐字清楚",
        ))

        self.assertEqual(b"ID3first-second", b"".join(chunks))
        command, kwargs = calls[0]
        self.assertIn("--stream", command)
        self.assertNotIn("--out", command)
        self.assertEqual(
            "清澈活泼的年轻女声，中文吐字清楚",
            command[command.index("--vocals") + 1],
        )
        self.assertNotIn("小恐龙去上学", " ".join(command))
        self.assertEqual(
            "[Verse]\n小恐龙去上学".encode(), bytes(process.stdin.data)
        )
        self.assertEqual(subprocess.PIPE, kwargs["stdin"])
        self.assertEqual(subprocess.PIPE, kwargs["stdout"])
        self.assertEqual(subprocess.DEVNULL, kwargs["stderr"])
