"""Run the generated local report in an isolated headless Chrome profile."""
import subprocess
from pathlib import Path

import pytest

chrome = Path("C:/Program Files/Google/Chrome/Application/chrome.exe")
report = Path("experiments/mini4090/report.html")


@pytest.mark.real
@pytest.mark.skipif(not chrome.exists() or not report.exists(), reason="requires Chrome and mini4090 report")
def test_browser(tmp_path):
    # Exercise the existing page handlers without changing the saved report.
    page = tmp_path / "check.html"
    page.write_text(report.read_text(encoding="utf8") + """
    <script>
    const firstScene = S.value;
    let drawn = false;
    const ctx = $('view').getContext('2d');
    const drawImage = ctx.drawImage.bind(ctx);
    ctx.drawImage = (image, ...args) => {
      drawImage(image, ...args);
      drawn = image.naturalWidth === 1600;
    };
    S.selectedIndex = 1;
    S.dispatchEvent(new Event('change'));
    if (firstScene === S.value || !seq.length) throw Error('scene selection');
    $('refs').click();
    $('queue').rows[1].click();
    $('play').click();
    $('play').click();
    setTimeout(() => {
      if (drawn && S.options.length === 10 &&
          $('charts').children.length >= 7 && $('info').textContent.includes(R[0].frame_id)
          && $('queue').rows.length === R.length + 1 && !timer)
        document.body.dataset.checked = 'ok';
    }, 2500);
    </script>""", encoding="utf8")
    result = subprocess.run([str(chrome), "--headless", "--disable-gpu", "--no-first-run",
        "--disable-background-networking", f"--user-data-dir={tmp_path / 'profile'}",
        "--virtual-time-budget=4000", "--dump-dom", page.as_uri()],
        capture_output=True, timeout=60)
    if result.returncode and b"crash server failed to launch" in result.stderr:
        pytest.skip("Chrome Crashpad cannot start in this environment")
    result.check_returncode()
    assert b'data-checked="ok"' in result.stdout, result.stderr[-1000:]
