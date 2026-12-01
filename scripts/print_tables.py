import json
from pathlib import Path


TABLES = Path("v2/results/paper_tables.json")


def _pct(value):
    if isinstance(value, (int, float)):
        return f"{100.0 * value:.2f}"
    return "-"


def _ci(record):
    return f"[{_pct(record.get('ci_low'))}, {_pct(record.get('ci_high'))}]"


def _print_attention(block):
    for condition in ("clean", "snr30", "snr25", "snr20"):
        print(f"\n-- attention / {condition} --")
        for row in block[condition]:
            print(
                f"{row['tag']:18s} n={row['n']} "
                f"A={_pct(row['mean_a'])} B={_pct(row['mean_b'])} "
                f"d={_pct(row['mean_delta'])} sd={_pct(row['sd_delta'])} "
                f"CI={_ci(row)} p={row['p_raw']:.6g} "
                f"p_Holm={row['p_holm']:.6g} MDE80={_pct(row['mde80'])}"
            )

    print("\n-- attention / base --")
    for condition, stats in block["base"].items():
        print(
            f"{condition:7s} n={stats['n']} "
            f"mean={_pct(stats['mean'])} sd={_pct(stats['sd'])} "
            f"CI=[{_pct(stats['ci95'][0])}, {_pct(stats['ci95'][1])}]"
        )


def _print_absolute(block):
    for group, conditions in block.items():
        print(f"\n-- normalization / absolute / {group} --")
        for condition, models in conditions.items():
            for tag, stats in models.items():
                print(
                    f"{condition:7s} {tag:14s} n={stats['n']} "
                    f"mean={_pct(stats['mean'])} sd={_pct(stats['sd'])} "
                    f"CI=[{_pct(stats['ci95'][0])}, {_pct(stats['ci95'][1])}]"
                )


def _print_contrasts(block):
    for group, conditions in block.items():
        print(f"\n-- normalization / contrasts / {group} --")
        for condition, rows in conditions.items():
            for row in rows:
                print(
                    f"{condition:7s} {row['contrast']:18s} n={row['n']} "
                    f"d={_pct(row['mean_delta'])} CI={_ci(row)} "
                    f"p={row['p_raw']:.6g} p_Holm={row['p_holm']:.6g} "
                    f"MDE80={_pct(row['mde80'])}"
                )


def main():
    data = json.loads(TABLES.read_text(encoding="utf-8"))
    print("TOP KEYS", list(data))
    print("COVERAGE", data.get("coverage"))
    print("\n== ATTENTION ==")
    _print_attention(data["attention"])
    print("\n== NORMALIZATION ==")
    _print_absolute(data["normalization"]["absolute"])
    _print_contrasts(data["normalization"]["contrasts"])
    print("\n== CONFUSION ==")
    for condition, stats in data["confusion"].items():
        print(condition, stats)


if __name__ == "__main__":
    main()
