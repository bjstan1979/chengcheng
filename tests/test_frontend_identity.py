import unittest
from pathlib import Path


HTML_PATH = Path(__file__).parent.parent / "chengcheng" / "index.html"


class FrontendIdentityContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.html = HTML_PATH.read_text(encoding="utf-8")

    def test_identity_bootstrap_gates_the_companion_app(self):
        self.assertIn("body:not(.app-ready) .stage", self.html)
        self.assertIn("window.addEventListener('load',bootstrapIdentity)", self.html)
        self.assertIn("requestJson('/api/identity/status')", self.html)
        self.assertNotIn("localStorage.getItem('cc_met')", self.html)

    def test_all_required_identity_flows_are_present(self):
        for function_name in (
            "showHouseholdSetup",
            "showChildPicker",
            "openChildLogin",
            "showParentLogin",
            "showParentDashboard",
            "saveChildProfile",
            "switchProfile",
        ):
            self.assertIn(f"function {function_name}", self.html)
        for endpoint in (
            "/api/identity/setup",
            "/api/identity/profiles",
            "/api/identity/parent/login",
            "/api/identity/children",
            "/api/identity/child/login",
            "/api/identity/logout",
        ):
            self.assertIn(endpoint, self.html)

    def test_child_disclosure_is_server_acknowledged_and_explicit(self):
        self.assertIn("onboarding_acknowledged", self.html)
        self.assertIn("/api/identity/child/onboarding", self.html)
        self.assertIn("重要的事情可能会被长期记住", self.html)
        self.assertIn("家长可以看到这些长期重要记忆", self.html)
        self.assertIn("最近聊天内容不会出现在家长的长期记忆清单里", self.html)

    def test_parent_panel_reads_only_layer_three_endpoint(self):
        dashboard = self.html.split("async function showParentDashboard", 1)[1].split(
            "async function imageFilePayload", 1
        )[0]
        memories = self.html.split("async function loadParentMemories", 1)[1].split(
            "function showMemoryDisclosure", 1
        )[0]
        self.assertIn("长期重要记忆", dashboard)
        self.assertIn("/api/identity/memories?child_id=", memories)
        self.assertNotIn("hot_context", dashboard + memories)
        self.assertNotIn("/chat", dashboard + memories)

    def test_parent_memory_codes_have_human_readable_labels(self):
        for label in (
            "喜欢和偏好",
            "同伴欺负或排挤",
            "先共情，再鼓励告诉可信任的大人",
            "已归档",
            "正在使用",
        ):
            self.assertIn(label, self.html)

    def test_identity_ui_has_mobile_reflow_and_reduced_motion(self):
        self.assertIn(".dashboard-grid { display:grid", self.html)
        self.assertIn(".form-row, .dashboard-grid { grid-template-columns:1fr; }", self.html)
        self.assertIn(".stage { justify-content:flex-start; padding:72px 12px 18px; }", self.html)
        self.assertIn("@media (prefers-reduced-motion:reduce)", self.html)
        self.assertIn("button:focus-visible,input:focus-visible", self.html)

    def test_avatar_upload_supports_editing_limits_and_emoji_fallback(self):
        for contract in (
            'type="file"',
            'accept="image/jpeg,image/png,image/webp,image/gif"',
            "MAX_AVATAR_IMAGE_BYTES = 500 * 1024",
            "file.size>MAX_AVATAR_IMAGE_BYTES",
            "avatar_image_base64",
            "/api/identity/children/update",
            "function beginEditChild",
            "remove_avatar_image",
            "不上传时使用备用表情",
        ):
            self.assertIn(contract, self.html)

    def test_all_profile_surfaces_share_the_image_avatar_renderer(self):
        self.assertIn("function avatarMarkup", self.html)
        self.assertGreaterEqual(self.html.count("avatarMarkup("), 5)
        self.assertIn("profileAvatar.innerHTML=profile&&profile.has_avatar_image", self.html)
        self.assertIn("object-fit:cover", self.html)
        self.assertIn("[hidden] { display:none !important; }", self.html)

    def test_voice_is_hold_to_talk_with_text_fallback_and_auto_playback(self):
        for contract in (
            'id="micButton"',
            "按住话筒说话，松开就发送",
            "window.SpeechRecognition||window.webkitSpeechRecognition",
            "recognition.lang='zh-CN'",
            "recognition.interimResults=true",
            "/api/speech/synthesize",
            "await replyAudio.play()",
            "replyAudio.addEventListener('play'",
            "buddy.classList.add('talking')",
            "也可以打字告诉橙橙",
        ):
            self.assertIn(contract, self.html)

    def test_voice_recording_is_memory_only_and_handles_permission_and_silence(self):
        self.assertNotIn("getUserMedia", self.html)
        self.assertNotIn("audio_base64", self.html)
        self.assertIn("no-speech", self.html)
        self.assertIn("需要家长在浏览器里允许麦克风", self.html)
        self.assertNotIn("localStorage.setItem('audio", self.html)

    def test_voice_backend_uses_mmx_streaming_tts_only(self):
        self.assertNotIn("/api/speech/transcribe", self.html)
        self.assertIn("mmx", (HTML_PATH.parent.parent / "chengcheng" / "speech.py").read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
