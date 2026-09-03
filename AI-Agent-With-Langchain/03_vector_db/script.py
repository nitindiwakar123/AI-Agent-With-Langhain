import chromadb

client = chromadb.Client()

collection = client.create_collection("new_articles")

collection.add(
    ids=["id1", "id2", "id3", "id4"],
    documents=[
        "My fruit is very happy and yours",
        "Spider man brand new days has major connection with avengers doomsday",
        "Doomsday will be one of the highest budget movie of marvel and hollywood",
        "Kratos is an greek god and a spartan and a fearless warrier and god of war"
    ]
)

result = collection.get(include=["documents", "embeddings", "metadatas"])

print(result)