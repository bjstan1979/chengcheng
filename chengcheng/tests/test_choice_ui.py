#!/usr/bin/env python3
"""Deterministic browser regression test for adventure choice cards."""
import json
import os
from pathlib import Path

from playwright.sync_api import sync_playwright

BASE_URL = os.environ.get("CHENGCHENG_BASE_URL", "http://127.0.0.1:8899")
CHILD_NAME = os.environ.get("CHENGCHENG_TEST_CHILD", "Jin")
ACCESS_CODE = os.environ.get("CHENGCHENG_TEST_ACCESS_CODE", "")
ARTIFACT_DIR = Path(os.environ.get("CHENGCHENG_ARTIFACT_DIR", ".dev/artifacts"))
DESIGN_RESPONSE = {
    "quest": "neliao",
    "theme": "积水侦探",
    "opening": "开始",
    "outcome_ui": {},
    "step": {
        "type": "choice",
        "step_id": "choice-1",
        "scenario": "你觉得这次问题可能出在哪？",
        "options": [
            {"option_id": "o1", "text": "线索不够/不全"},
            {"option_id": "o2", "text": "混进了没用的线索"},
            {"option_id": "o3", "text": "我不该直接相信它的结果"},
            {"option_id": "o4", "text": "我还不确定"},
        ],
    },
    "step_index": 0,
    "total_steps": 1,
}


def main():
    if not ACCESS_CODE:
        raise SystemExit("请设置 CHENGCHENG_TEST_ACCESS_CODE")
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(
            headless=True,
            executable_path=os.environ.get("CHENGCHENG_CHROME", "/usr/bin/google-chrome"),
            args=["--no-sandbox"],
        )
        page = browser.new_page(viewport={"width": 1600, "height": 1000}, locale="zh-CN")
        page.goto(BASE_URL, wait_until="networkidle")
        page.get_by_role("button", name=CHILD_NAME).click()
        page.locator("#childAccessCode").fill(ACCESS_CODE)
        page.locator("button").filter(has_text="进入").first.click()
        page.wait_for_timeout(500)
        overlay_close = page.locator("#parkOverlay button:has-text('关闭')")
        if overlay_close.count():
            overlay_close.first.click()
        page.route(
            "**/quest/design",
            lambda route: route.fulfill(
                status=200,
                content_type="application/json",
                body=json.dumps(DESIGN_RESPONSE, ensure_ascii=False),
            ),
        )
        page.evaluate("designQuest({id:'neliao',name:'积水侦探'})")
        choices = page.locator("#choices > button.choice")
        choices.nth(0).wait_for()
        assert choices.count() == 4, choices.count()
        rows = choices.evaluate_all(
            """els => els.map(el => {
                const card = el.getBoundingClientRect();
                const title = el.querySelector('.choice-title').getBoundingClientRect();
                return {text: el.innerText, cardWidth: card.width, titleWidth: title.width, className: el.className};
            })"""
        )
        assert all(row["titleWidth"] > 150 for row in rows), rows
        page.locator("#choices").screenshot(path=str(ARTIFACT_DIR / "choice-cards.png"))
        print(json.dumps(rows, ensure_ascii=False, indent=2))
        print(f"截图: {ARTIFACT_DIR / 'choice-cards.png'}")
        browser.close()


if __name__ == "__main__":
    main()
