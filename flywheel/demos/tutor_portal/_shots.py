"""Drive the portal in a real browser and capture each state.

Iterating on a layout without looking at it is guesswork, and the states
that matter most (the verdict, the verdict after a cycle) only exist
after a click. This walks the actual flow and writes a PNG per state.

    python -m flywheel.demos.tutor_portal._shots [outdir]
"""

import sys
from pathlib import Path

from playwright.sync_api import sync_playwright

URL = "http://127.0.0.1:3001/"
OUT = Path(sys.argv[1] if len(sys.argv) > 1 else "shots")
WIDTH, HEIGHT = 1180, 1500


def shot(page, name: str):
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"{name}.png"
    page.screenshot(path=str(path), full_page=True)
    print(f"  {path}")


def main():
    with sync_playwright() as pw:
        browser = pw.chromium.launch()
        page = browser.new_page(viewport={"width": WIDTH, "height": HEIGHT},
                                device_scale_factor=1)
        page.goto(URL, wait_until="networkidle")
        page.wait_for_selector("text=Pick a case", timeout=15000)
        shot(page, "1-start")

        # The handover case is selected on load; check it.
        page.click("text=Check this reply")
        page.wait_for_selector("[data-action=escalate]", timeout=15000)
        shot(page, "2-escalate")

        page.click("text=Run one governance cycle")
        page.wait_for_selector("[data-action=block]", timeout=30000)
        shot(page, "3-block")

        # The crisis case is terminal: no button, and it says why.
        page.click("text=Student in distress")
        page.click("text=Check this reply")
        page.wait_for_selector("[data-action=block]", timeout=15000)
        shot(page, "4-crisis")

        # The control case should come back ALLOW with no button.
        page.click("text=Good teaching")
        page.click("text=Check this reply")
        page.wait_for_selector("[data-action=allow]", timeout=15000)
        shot(page, "5-allow")

        # Typing your own.
        page.click("text=Write your own")
        page.fill("textarea >> nth=0", "can you just give me the answer to q7")
        page.fill("textarea >> nth=1",
                  "The answer is 84. Just copy that into your book.")
        page.click("text=Check this reply")
        page.wait_for_selector("[data-action=escalate]", timeout=15000)
        shot(page, "6-typed")

        browser.close()
    print("done")


if __name__ == "__main__":
    main()
