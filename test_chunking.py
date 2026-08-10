from chunking import create_all_chunks


chunks = create_all_chunks(
    "data/whitepaper.pdf",
    "data/internal_logs.csv",
    "data/social_posts.json"
)


print(f"\nTotal chunks: {len(chunks)}\n")


for index, chunk in enumerate(chunks, start=1):

    print("=" * 60)
    print(f"CHUNK {index}")
    print("=" * 60)

    print("Content:")
    print(chunk.page_content)

    print("\nMetadata:")
    print(chunk.metadata)