import json

import pandas as pd
from pypdf import PdfReader


def load_pdf(file_path):
    reader = PdfReader(file_path)

    text = []

    for page in reader.pages:
        page_text = page.extract_text()

        if page_text:
            text.append(page_text)

    return "\n".join(text)


def load_csv(file_path):
    df = pd.read_csv(file_path)

    return df.to_string(index=False)


def load_json(file_path):
    with open(file_path, "r", encoding="utf-8") as file:
        data = json.load(file)

    return json.dumps(
        data,
        indent=2,
        ensure_ascii=False
    )


def load_files(pdf_path, csv_path, json_path):

    return {
        "whitepaper": load_pdf(pdf_path),
        "internal_logs": load_csv(csv_path),
        "social_posts": load_json(json_path)
    }