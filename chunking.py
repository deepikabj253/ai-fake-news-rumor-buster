import json
import pandas as pd

from langchain_core.documents import Document
from pypdf import PdfReader


def create_pdf_chunks(file_path):
    """Create logical paragraph chunks from the PDF."""

    reader = PdfReader(file_path)

    chunks = []

    for page_number, page in enumerate(reader.pages, start=1):

        text = page.extract_text() or ""

        # Normalize line breaks that occur inside sentences.
        lines = [
            line.strip()
            for line in text.splitlines()
            if line.strip()
        ]

        paragraphs = []
        current_paragraph = ""

        for line in lines:

            # Combine lines into one logical paragraph.
            if current_paragraph:
                current_paragraph += " " + line
            else:
                current_paragraph = line

        if current_paragraph:
            paragraphs.append(current_paragraph)

        for paragraph in paragraphs:

            chunks.append(
                Document(
                    page_content=paragraph,
                    metadata={
                        "source_type": "Official",
                        "date": "2026-08-01",
                        "source": "whitepaper",
                        "page": page_number
                    }
                )
            )

    return chunks


def create_csv_chunks(file_path):
    """Create one chunk per CSV record."""

    df = pd.read_csv(file_path)

    chunks = []

    for index, row in df.iterrows():

        content = " | ".join(
            f"{column}: {row[column]}"
            for column in df.columns
        )

        chunks.append(
            Document(
                page_content=content,
                metadata={
                    "source_type": "Official",
                    "date": str(row["date"]),
                    "source": "internal_logs",
                    "record_id": int(index) + 1
                }
            )
        )

    return chunks


def create_json_chunks(file_path):
    """Create one chunk per social media post."""

    with open(file_path, "r", encoding="utf-8") as file:
        posts = json.load(file)

    chunks = []

    for index, post in enumerate(posts):

        content = (
            f"User: {post['user']} | "
            f"Post: {post['post']}"
        )

        chunks.append(
            Document(
                page_content=content,
                metadata={
                    "source_type": "Rumor",
                    "date": str(post["date"]),
                    "source": "social_posts",
                    "record_id": index + 1
                }
            )
        )

    return chunks


def create_all_chunks(pdf_path, csv_path, json_path):

    chunks = []

    chunks.extend(create_pdf_chunks(pdf_path))
    chunks.extend(create_csv_chunks(csv_path))
    chunks.extend(create_json_chunks(json_path))

    return chunks