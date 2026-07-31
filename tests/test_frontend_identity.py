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
            "createChildProfile",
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
            "async function createChildProfile", 1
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


if __name__ == "__main__":
    unittest.main()
