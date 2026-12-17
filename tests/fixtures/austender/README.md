# AusTender fixtures

**Synthetic.** Claude could not load tenders.gov.au when these were written, so the HTML is a
hand-written stand-in for the structure the downloader assumes (log-in link, login form with an
anti-forgery token, log-out link, document links). Replace them with sanitised pages from
`tenderlens-austender probe` (see README) and fix any test that breaks: that is the point.

`rss.xml` follows the feed's documented shape (title "ATM-ID: title", link/guid = notice URL,
date-only pubDate) with made-up items. No ATM material is stored here.
