from pathlib import Path

import pytest

from tenderlens.ingest.shortlist import guid_from_url, parse_rss, read_shortlist


def test_read_shortlist_keeps_austender_notice_urls_only(fx: Path) -> None:
    atms = read_shortlist(fx / "shortlist.csv")
    assert [a.tender_id for a in atms] == ["CSIRORFT2026028", "Health/PH26/18502_P"]
    assert atms[0].guid == "004cf386-aa9f-435e-9dd4-410b00439d19"


def test_read_shortlist_only_filter(fx: Path) -> None:
    atms = read_shortlist(fx / "shortlist.csv", only={"CSIRORFT2026028"})
    assert [a.tender_id for a in atms] == ["CSIRORFT2026028"]


def test_guid_from_url_rejects_other_urls() -> None:
    with pytest.raises(ValueError):
        guid_from_url("https://www.tenders.gov.au/Cn/Show/abc")
    assert guid_from_url("https://www.tenders.gov.au/Atm/ShowClosed/AAAAAAAA-BBBB-CCCC-DDDD-EEEEEEEEEEEE") == (
        "aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee"
    )


def test_parse_rss(fx: Path) -> None:
    atms = parse_rss((fx / "rss.xml").read_text())
    assert [(a.tender_id, a.title) for a in atms] == [
        ("EXAMPLE-001", "Example cleaning services"),
        ("EXAMPLE-002", "Title: with a colon"),
    ]
