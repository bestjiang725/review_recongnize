"""Build the confirmed-negative list from the entire current batch."""

import csv
import io

EXPORT_FIELDS = ("row_number", "text", "model_status", "negative_score", "human_label", "model_version")


def spreadsheet_text(value: str) -> str:
    if value.startswith(("\t", "\r", "\n")) or value.lstrip().startswith(
        ("=", "+", "-", "@", "＝", "＋", "－", "＠")
    ):
        return "'" + value
    return value


def export_confirmed(batch: dict, labels: dict[int, str]) -> tuple[int, bytes]:
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=EXPORT_FIELDS)
    writer.writeheader()
    confirmed = 0
    for item in batch["items"]:
        number = item["row_number"]
        if item["model_status"] == "invalid" or labels.get(number) != "negative":
            continue
        writer.writerow({
            "row_number": number,
            "text": spreadsheet_text(item["text"]),
            "model_status": item["model_status"],
            "negative_score": item["negative_score"],
            "human_label": "negative",
            "model_version": batch["model_version"],
        })
        confirmed += 1
    return confirmed, buffer.getvalue().encode("utf-8-sig")
