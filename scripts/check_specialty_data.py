import argparse
import collections
import json
from pathlib import Path


DEFAULT_DATA_FILES = [
    "data/train.jsonl",
    "data/dev.jsonl",
    "data/test.jsonl",
]


def load_specialty_labels(labels_path):
    with open(labels_path, "r", encoding="utf-8") as f:
        labels = json.load(f)

    return labels["specialty_labels"]


def analyze_file(data_path, specialty_labels):
    label_set = set(specialty_labels)
    counts = collections.Counter()
    intent_counts = collections.Counter()
    empty_or_missing_by_intent = collections.Counter()
    unknown = collections.Counter()
    missing = 0
    empty = 0
    total = 0

    with open(data_path, "r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            if not line.strip():
                continue

            total += 1
            row = json.loads(line)
            intent = row.get("intent", "<missing>")
            intent_counts[intent] += 1

            specialties = row.get("specialties")
            if specialties is None:
                missing += 1
                empty_or_missing_by_intent[intent] += 1
                continue

            if not specialties:
                empty += 1
                empty_or_missing_by_intent[intent] += 1

            for specialty in specialties:
                counts[specialty] += 1
                if specialty not in label_set:
                    unknown[specialty] += 1

    return {
        "path": data_path,
        "total": total,
        "missing": missing,
        "empty": empty,
        "intent_counts": intent_counts,
        "empty_or_missing_by_intent": empty_or_missing_by_intent,
        "unknown": unknown,
        "counts": counts,
    }


def print_report(report, specialty_labels, min_count):
    print(f"\nFILE {report['path']}")
    print(f"total={report['total']}")
    print(f"missing_specialties={report['missing']}")
    print(f"empty_specialties={report['empty']}")
    print(f"intent_counts={dict(report['intent_counts'])}")

    if report["empty_or_missing_by_intent"]:
        print(
            "empty_or_missing_by_intent="
            f"{dict(report['empty_or_missing_by_intent'])}"
        )

    if report["unknown"]:
        print(f"unknown_specialties={dict(report['unknown'])}")

    print("specialty_counts:")
    for label in specialty_labels:
        count = report["counts"][label]
        marker = "  <-- low data" if count < min_count else ""
        print(f"  {label}: {count}{marker}")


def main():
    parser = argparse.ArgumentParser(
        description="Thống kê specialty trong các file JSONL train/dev/test."
    )
    parser.add_argument(
        "--labels",
        default="data/labels.json",
        help="Đường dẫn labels.json."
    )
    parser.add_argument(
        "--files",
        nargs="*",
        default=DEFAULT_DATA_FILES,
        help="Danh sách file JSONL cần kiểm tra."
    )
    parser.add_argument(
        "--min-count",
        type=int,
        default=5,
        help="Ngưỡng cảnh báo specialty có ít dữ liệu."
    )
    args = parser.parse_args()

    specialty_labels = load_specialty_labels(args.labels)

    print("SPECIALTY_LABELS:")
    print(json.dumps(specialty_labels, ensure_ascii=False, indent=2))

    for data_file in args.files:
        data_path = Path(data_file)
        if not data_path.exists():
            print(f"\nFILE {data_file}")
            print("missing_file=True")
            continue

        report = analyze_file(data_path, specialty_labels)
        print_report(report, specialty_labels, args.min_count)


if __name__ == "__main__":
    main()
