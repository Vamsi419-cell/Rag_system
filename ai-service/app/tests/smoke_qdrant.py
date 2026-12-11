"""Connectivity smoke check for the configured Qdrant Cloud collection."""

from app.vectordb.qdrant import QdrantVectorDB


def main():
    vector_db = QdrantVectorDB()
    info = vector_db.client.get_collection(vector_db.collection_name)
    count = vector_db.client.count(
        collection_name=vector_db.collection_name,
        exact=True,
    )
    print("Qdrant Cloud connection: OK")
    print("Collection:", vector_db.collection_name)
    print("Stored points:", count.count)
    print("Collection status:", info.status)


if __name__ == "__main__":
    main()
