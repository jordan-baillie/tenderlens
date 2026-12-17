from pathlib import Path

import pytest

from tenderlens.ingest.cli import main, sanitise_html


def test_download_refuses_without_written_approval(fx: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("AUSTENDER_APPROVAL_REF", raising=False)
    with pytest.raises(SystemExit) as e:
        main(["download", "--shortlist", str(fx / "shortlist.csv")])
    assert "approval" in str(e.value).lower()


def test_interval_floor() -> None:
    with pytest.raises(SystemExit):
        main(["--interval", "0.5", "discover"])


def test_sanitise_html_strips_values_scripts_and_emails() -> None:
    html = '<script>var x=1</script><input name="t" value="secret-token"><p>Hi jordan@example.com</p>'
    out = sanitise_html(html)
    assert "secret-token" not in out and "var x" not in out and "jordan@example.com" not in out
