#!/usr/bin/env python3
"""Query Crossref for candidate references and print compact metadata.

The script is a verification aid, not an automatic BibTeX generator: the
top hit still has to be checked against the intended work before it is used.
"""

from __future__ import annotations

import json
import sys
import time
import urllib.parse
import urllib.request


if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")


QUERIES = [
    "Rolling element bearing diagnostics a tutorial Randall Antoni 2011",
    "Applications of machine learning to machine fault diagnosis review roadmap Lei 2020",
    "A spiking neural network-based approach to bearing fault diagnosis Zuo 2021",
    "A multi-layer spiking neural network-based approach to bearing fault diagnosis Zuo 2022",
    "Toward End-to-End Bearing Fault Diagnosis for Industrial Scenarios with Spiking Neural Networks",
    "Surrogate Gradient Learning in Spiking Neural Networks Neftci Mostafa Zenke",
    "ECA-Net Efficient Channel Attention for Deep Convolutional Neural Networks",
    "CBAM Convolutional Block Attention Module Woo Park Lee Kweon",
    "Batch Normalization Accelerating Deep Network Training by Reducing Internal Covariate Shift",
    "Instance Normalization The Missing Ingredient for Fast Stylization Ulyanov",
    "Deep Residual Learning for Image Recognition He Zhang Ren Sun",
    "Reversible Instance Normalization for Accurate Time-Series Forecasting against Distribution Shift",
    "Fast computation of the kurtogram for the detection of transient faults Antoni 2007",
    "A review on machinery diagnostics and prognostics implementing condition-based maintenance Jardine",
    "Hilbert transform in vibration analysis Feldman 2011",
    "Deep neural networks a promising tool for fault characteristic mining and intelligent diagnosis Jia 2016",
    "A new deep learning model for fault diagnosis with good anti-noise and domain adaptation ability on raw vibration signals",
    "Deep learning algorithms for rotating machinery intelligent diagnosis an open source benchmark study",
    "A new convolutional neural network-based data-driven fault diagnosis method Wen 2018",
    "Convolutional neural network based fault detection for rotating machinery Janssens 2016",
    "Condition monitoring of bearing damage in electromechanical drive systems motor current signals benchmark Lessmeier",
    "Networks of spiking neurons the third generation of neural network models Maass 1997",
    "Towards spike-based machine intelligence with neuromorphic computing Roy 2019",
    "Loihi A neuromorphic manycore processor with on-chip learning Davies 2018",
    "A million spiking-neuron integrated circuit with a scalable communication network and interface Merolla 2014",
    "SuperSpike Supervised learning in multilayer spiking neural networks Zenke Ganguli",
    "SLAYER Spike layer error reassignment in time Shrestha Orchard",
    "Incorporating learnable membrane time constant to enhance learning of spiking neural networks Fang 2021",
    "Conversion of continuous-valued deep networks to efficient event-driven networks for image classification Rueckauer",
    "Fast-classifying high-accuracy spiking deep networks through weight and threshold balancing Diehl 2015",
    "Attention is all you need Vaswani 2017",
    "Squeeze-and-Excitation Networks Hu Shen Sun 2018",
    "Coordinate Attention for Efficient Mobile Network Design Hou 2021",
    "Layer Normalization Ba Kiros Hinton 2016",
    "Group Normalization Wu He 2018",
    "How does batch normalization help optimization Santurkar 2018",
    "Ablation studies in artificial neural networks Meyes 2019",
    "On the importance of single directions for generalization Morcos 2018",
    "Accounting for variance in machine learning benchmarks Bouthillier 2021",
    "Deep reinforcement learning that matters Henderson 2018",
    "Reporting score distributions makes a difference performance study of LSTM networks for sequence tagging",
    "Fine-tuning pretrained language models weight initializations data orders and early stopping Dodge",
]


def lookup(query: str, rows: int = 3) -> list[dict]:
    params = urllib.parse.urlencode(
        {
            "query.bibliographic": query,
            "rows": rows,
            "select": "DOI,title,author,container-title,volume,issue,page,issued,type,publisher",
            "mailto": "research@example.org",
        }
    )
    url = "https://api.crossref.org/works?" + params
    request = urllib.request.Request(url, headers={"User-Agent": "paper-audit/1.0"})
    with urllib.request.urlopen(request, timeout=30) as response:
        payload = json.load(response)
    return payload["message"]["items"]


def compact(item: dict) -> dict:
    authors = []
    for author in item.get("author", [])[:6]:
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
    }


def main() -> None:
    start = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    stop = int(sys.argv[2]) if len(sys.argv) > 2 else len(QUERIES)
    for index, query in enumerate(QUERIES[start:stop], start=start):
        print(f"\n### {index}: {query}")
        try:
            items = lookup(query)
        except Exception as exc:  # noqa: BLE001 - diagnostic script
            print(f"  ERROR: {exc}")
            continue
        for rank, item in enumerate(items, start=1):
            record = compact(item)
            print(
                f"  [{rank}] {record['doi']} | {record['year']} | "
                f"{record['title']}"
            )
            print(
                f"      {record['container']} {record['volume']}"
                f"({record['issue']}) {record['page']} | "
                f"{'; '.join(record['authors'])}"
            )
        time.sleep(0.4)


if __name__ == "__main__":
    main()
