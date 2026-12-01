#!/usr/bin/env python3
"""Resolve a fixed list of DOIs through Crossref with retry and pacing."""

from __future__ import annotations

import json
import sys
import time
import urllib.error
import urllib.request


if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")


DOIS = [
    "10.1016/j.ymssp.2010.07.017",
    "10.1016/j.ymssp.2019.106587",
    "10.1016/j.jmsy.2020.07.003",
    "10.1016/j.ress.2022.108561",
    "10.1145/3711896.3737160",
    "10.1109/MSP.2019.2931595",
    "10.1109/CVPR42600.2020.01155",
    "10.1007/978-3-030-01234-2_1",
    "10.1109/CVPR.2016.90",
    "10.1016/j.ymssp.2015.04.021",
    "10.1016/j.ymssp.2005.12.002",
    "10.1016/j.ymssp.2005.09.012",
    "10.1016/j.ymssp.2010.07.018",
    "10.1016/j.ymssp.2015.10.025",
    "10.3390/s17020425",
    "10.1016/j.isatra.2020.08.010",
    "10.1109/TIE.2017.2774777",
    "10.1016/j.jsv.2016.05.027",
    "10.36001/phme.2016.v3i1.1577",
    "10.1016/S0893-6080(97)00011-7",
    "10.1038/s41586-019-1677-2",
    "10.1109/MM.2018.112130359",
    "10.1126/science.1254642",
    "10.1162/neco_a_01086",
    "10.1109/ICCV48922.2021.00266",
    "10.3389/fnins.2017.00682",
    "10.1109/IJCNN.2015.7280696",
    "10.1109/CVPR.2018.00745",
    "10.1109/CVPR46437.2021.01350",
    "10.1007/978-3-030-01261-8_1",
    "10.1609/aaai.v32i1.11694",
    "10.18653/v1/D17-1035",
]


def fetch(doi: str) -> dict:
    url = "https://api.crossref.org/works/" + urllib.parse.quote(doi)
    request = urllib.request.Request(
        url,
        headers={
            "User-Agent": "paper-audit/1.0 (mailto:research@example.org)",
            "Accept": "application/json",
        },
    )
    with urllib.request.urlopen(request, timeout=30) as response:
        return json.load(response)["message"]


def compact(item: dict) -> dict:
    authors = []
    for author in item.get("author", [])[:8]:
        given = author.get("given", "")
        family = author.get("family", "")
        authors.append(f"{given} {family}".strip())
    issued = item.get("issued", {}).get("date-parts", [[None]])
    return {
        "doi": item.get("DOI"),
        "title": (item.get("title") or [""])[0],
        "authors": authors,
        "container": (item.get("container-title") or [""])[0],
        "volume": item.get("volume"),
        "issue": item.get("issue"),
        "page": item.get("page"),
        "year": issued[0][0] if issued and issued[0] else None,
        "type": item.get("type"),
        "publisher": item.get("publisher"),
    }


def main() -> None:
    records = []
    for doi in DOIS:
        for attempt in range(4):
            try:
                item = fetch(doi)
                record = compact(item)
                records.append(record)
                print(
                    f"OK   {doi} | {record['year']} | {record['title']}\n"
                    f"     {record['container']} {record['volume']}"
                    f"({record['issue']}) {record['page']}\n"
                    f"     {'; '.join(record['authors'])}"
                )
                break
            except urllib.error.HTTPError as exc:
                if exc.code == 429 and attempt < 3:
                    time.sleep(3 * (attempt + 1))
                    continue
                print(f"FAIL {doi} | HTTP {exc.code}")
                break
            except Exception as exc:  # noqa: BLE001 - diagnostic script
                if attempt < 3:
                    time.sleep(2)
                    continue
                print(f"FAIL {doi} | {exc}")
                break
        time.sleep(1.1)
    with open("v2/results/_crossref_refs.json", "w", encoding="utf-8") as handle:
        json.dump(records, handle, ensure_ascii=False, indent=2)
    print(f"\nverified {len(records)}/{len(DOIS)}")


if __name__ == "__main__":
    main()
