import json
import stat
import tempfile
import threading
import time
import unittest
from pathlib import Path

from chengcheng.media_jobs import (
    MediaJobAuthorizationError,
    MediaJobBusyError,
    MediaJobManager,
)
from chengcheng.mmx_media import MmxValidationError


class FakeImageClient:
    def __init__(self, gate=None):
        self.calls = []
        self.gate = gate

    def validate_request(self, prompt, aspect_ratio="1:1"):
        if not isinstance(prompt, str) or not prompt.strip():
            raise MmxValidationError("image prompt is required")
        return prompt.strip(), aspect_ratio

    def generate_image(self, prompt, output_path, *, aspect_ratio, max_output_bytes):
        self.calls.append((prompt, Path(output_path), aspect_ratio, max_output_bytes))
        if self.gate is not None:
            self.gate.wait(timeout=5)
        Path(output_path).write_bytes(b"\x89PNG\r\n\x1a\nprivate-image")
        Path(output_path).chmod(0o600)
        return "image/png"


class FakeMusicClient:
    def __init__(self):
        self.calls = []

    def validate_request(self, prompt, lyrics, vocals=""):
        return prompt.strip(), lyrics.strip(), vocals.strip()

    def stream_song(self, prompt, lyrics, *, vocals=""):
        self.calls.append((prompt, lyrics, vocals))
        yield b"ID3private-"
        yield b"song"


class MediaJobManagerTests(unittest.TestCase):
    def wait_for_terminal(self, manager, child_id, job_id):
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            job = manager.get_job(child_id, job_id)
            if job["status"] in ("ready", "failed"):
                return job
            time.sleep(0.02)
        self.fail("media job did not finish")

    def test_image_job_is_private_child_scoped_and_prompt_free_at_rest(self):
        with tempfile.TemporaryDirectory() as td:
            client = FakeImageClient()
            manager = MediaJobManager(Path(td) / "media", image_client=client)
            job = manager.create_image_job("child-a", "画一艘飞船", "16:9")
            self.assertNotIn("child_id", job)
            self.assertNotIn("prompt", job)
            ready = self.wait_for_terminal(manager, "child-a", job["job_id"])
            self.assertEqual("ready", ready["status"])
            self.assertEqual("image/png", ready["mime_type"])
            self.assertEqual(
                f"/api/media/assets/{job['job_id']}", ready["asset_url"]
            )
            data, mime = manager.get_asset("child-a", job["job_id"])
            self.assertTrue(data.startswith(b"\x89PNG"))
            self.assertEqual("image/png", mime)
            with self.assertRaises(MediaJobAuthorizationError):
                manager.get_job("child-b", job["job_id"])
            with self.assertRaises(MediaJobAuthorizationError):
                manager.get_asset("child-b", job["job_id"])

            metadata_path = manager.jobs_dir / f"{job['job_id']}.json"
            metadata_text = metadata_path.read_text(encoding="utf-8")
            self.assertNotIn("画一艘飞船", metadata_text)
            self.assertEqual(0o600, stat.S_IMODE(metadata_path.stat().st_mode))
            self.assertEqual(0o700, stat.S_IMODE(manager.root.stat().st_mode))
            asset_path = manager.assets_dir / f"{job['job_id']}.image"
            self.assertEqual(0o600, stat.S_IMODE(asset_path.stat().st_mode))

    def test_limits_active_jobs_per_child(self):
        gate = threading.Event()
        with tempfile.TemporaryDirectory() as td:
            manager = MediaJobManager(
                Path(td) / "media",
                image_client=FakeImageClient(gate),
                max_active_total=2,
                max_active_per_child=1,
            )
            first = manager.create_image_job("child-a", "第一张图")
            try:
                with self.assertRaises(MediaJobBusyError):
                    manager.create_image_job("child-a", "第二张图")
                second = manager.create_image_job("child-b", "另一个孩子的图")
                self.assertEqual("queued", second["status"])
            finally:
                gate.set()
            self.wait_for_terminal(manager, "child-a", first["job_id"])
            self.wait_for_terminal(manager, "child-b", second["job_id"])

    def test_marks_interrupted_jobs_failed_on_restart(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "media"
            jobs = root / "jobs"
            assets = root / "assets"
            jobs.mkdir(parents=True, mode=0o700)
            assets.mkdir(mode=0o700)
            job_id = "A" * 24
            (jobs / f"{job_id}.json").write_text(json.dumps({
                "job_id": job_id,
                "child_id": "child-a",
                "kind": "image",
                "status": "running",
                "created_at": "2026-08-11T00:00:00+00:00",
                "updated_at": "2026-08-11T00:00:00+00:00",
            }), encoding="utf-8")
            manager = MediaJobManager(root, image_client=FakeImageClient())
            job = manager.get_job("child-a", job_id)
            self.assertEqual("failed", job["status"])
            self.assertEqual("generation_failed", job["error"])

    def test_prunes_old_terminal_images(self):
        with tempfile.TemporaryDirectory() as td:
            manager = MediaJobManager(
                Path(td) / "media",
                image_client=FakeImageClient(),
                max_stored_images=1,
            )
            first = manager.create_image_job("child-a", "第一张图")
            self.wait_for_terminal(manager, "child-a", first["job_id"])
            second = manager.create_image_job("child-a", "第二张图")
            self.wait_for_terminal(manager, "child-a", second["job_id"])
            deadline = time.monotonic() + 2
            first_metadata = manager.jobs_dir / f"{first['job_id']}.json"
            while first_metadata.exists() and time.monotonic() < deadline:
                time.sleep(0.02)
            self.assertFalse(first_metadata.exists())
            self.assertFalse(
                (manager.assets_dir / f"{first['job_id']}.image").exists()
            )

    def test_song_job_returns_private_audio_asset(self):
        with tempfile.TemporaryDirectory() as td:
            music = FakeMusicClient()
            manager = MediaJobManager(
                Path(td) / "media",
                image_client=FakeImageClient(),
                music_client=music,
            )
            job = manager.create_song_job(
                "child-a",
                "温暖儿童歌曲",
                "[Verse]\n一起去旅行",
                "星星旅行歌",
                "清澈活泼的女声",
            )
            self.assertEqual(
                f"/api/media/streams/{job['job_id']}", job["stream_url"]
            )
            ready = self.wait_for_terminal(manager, "child-a", job["job_id"])
            self.assertEqual("song", ready["kind"])
            self.assertEqual("星星旅行歌", ready["title"])
            self.assertEqual(
                [(
                    "温暖儿童歌曲",
                    "[Verse]\n一起去旅行",
                    "清澈活泼的女声",
                )],
                music.calls,
            )
            streamed = b"".join(
                manager.open_song_stream("child-a", job["job_id"])
            )
            self.assertEqual(b"ID3private-song", streamed)
            data, mime = manager.get_asset("child-a", job["job_id"])
            self.assertEqual(b"ID3private-song", data)
            self.assertEqual("audio/mpeg", mime)
            with self.assertRaises(MediaJobAuthorizationError):
                manager.open_song_stream("child-b", job["job_id"])


if __name__ == "__main__":
    unittest.main()
