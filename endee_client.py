from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct
from sentence_transformers import SentenceTransformer
from PIL import Image
import uuid
import os

model = SentenceTransformer('clip-ViT-B-32')
client = QdrantClient(":memory:")  

def create_index():
    client.recreate_collection(
        collection_name="multimodal",
        vectors_config=VectorParams(size=512, distance=Distance.COSINE)
    )

def load_data():
    # REAL IMAGES in data/ folder
    image_data = [
        ("cat1.jpg", "fluffy white cat sitting on chair"),
        ("dog1.jpg", "golden retriever dog playing fetch"),
        ("car1.jpg", "red sports car speeding on racetrack"),
        ("mountain1.jpg", "snowy mountain peak landscape"),
        ("beach1.jpg", "sunset beach with ocean waves")
    ]
    
    points = []
    for img_filename, description in image_data:
        img_path = os.path.join("data", img_filename)
        if os.path.exists(img_path):
            # LOAD REAL IMAGE + CREATE EMBEDDING
            img = Image.open(img_path).convert('RGB')
            embedding = model.encode(img)
            
            point = PointStruct(
                id=str(uuid.uuid4()),
                vector=embedding.tolist(),
                payload={
                    "description": description,
                    "image_filename": img_filename
                }
            )
            points.append(point)
    
    client.upsert("multimodal", points)
    print(f"✅ Loaded {len(points)} IMAGES from data/ folder!")

def search(query_input, k=5):
    create_index()
    load_data()
    
    # Encode query (text OR image)
    if isinstance(query_input, str):
        query_embedding = model.encode(query_input)
    else:  # PIL Image
        query_embedding = model.encode(query_input)
    
    # Search vector database
    results = client.query_points(
        collection_name="multimodal",
        query=query_embedding.tolist(),
        limit=k
    )
    
    return [{"id": str(r.id), "score": r.score, "metadata": r.payload} for r in results.points]
