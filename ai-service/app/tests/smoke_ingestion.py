from app.ingestion.pipeline import IngestionPipeline
from app.ingestion.chunking.markdown_chunk import MarkdownRecursiveChunker


def main():
    pipeline = IngestionPipeline(MarkdownRecursiveChunker())

    pipeline.ingest(
        file_path="app/data/mvtec_ad.pdf",
        document_id=1001,
        user_id=1,
    )

    print("Document ingested successfully!")


if __name__ == "__main__":
    main()