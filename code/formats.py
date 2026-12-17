"""Check competition inputs and format only the numeric characters of model outputs."""
import csv
import os
import re
import unicodedata
from pathlib import Path

WESTERN = "0123456789"
INDIC = "٠١٢٣٤٥٦٧٨٩"
CONVERSIONS = {"indic": str.maketrans(WESTERN, INDIC), "as_decoded": {},
               "western": str.maketrans(INDIC, WESTERN)}


def read_csv(path, field, template=False):
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != ["ID", field]:
            raise ValueError(f"Unexpected header in {path}: {reader.fieldnames}")
        data = {}
        for row in reader:
            k, value = row["ID"], row[field]
            if not k or k in data or None in row or (not template and not (value or "").strip()):
                raise ValueError(f"Invalid or duplicate row {k} in {path}")
            data[k] = value
        if not data:
            raise ValueError(f"Empty file {path}")
        return data


def valid(text):
    return (bool(text.strip()) and '\n' not in text and '\r' not in text
            and all(not c.isalpha() or unicodedata.name(c, "").startswith("ARABIC") for c in set(text)))


def save(path, ids, predictions, digits="as_decoded"):
    path = Path(path)
    ids = list(ids)
    if len(ids) != len(set(ids)) or set(predictions) != set(ids):
        raise ValueError("IDs differ from sample submission")
    temp = path.with_suffix(".csv.part")
    table = CONVERSIONS[digits]
    with temp.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["ID", "Egyptian"])
        for k in ids:
            value = predictions[k]
            if not valid(value):
                raise ValueError(f"Empty, multiline or non-Arabic prediction for ID {k}")
            writer.writerow([k, value.translate(table) if table else value])
    os.replace(temp, path)
