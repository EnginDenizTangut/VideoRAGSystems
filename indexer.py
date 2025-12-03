import os
import json
from llama_index.core import SimpleDirectoryReader, Document, StorageContext
from llama_index.core.indices import MultiModalVectorStoreIndex
from llama_index.vector_stores.lancedb import LanceDBVectorStore
from llama_index.core.schema import TextNode

def create_index(input_folder="processed_data", db_path="lancedb_data"):
    print("🚀 Starting indexing process...")

    # 1. Load Image Documents
    frames_path = os.path.join(input_folder, "frames")
    print(f"📸 Reading images: {frames_path}")
    
    # SimpleDirectoryReader automatically recognizes image formats (jpg, png)
    image_reader = SimpleDirectoryReader(input_dir=frames_path)
    image_documents = image_reader.load_data()
    print(f"✅ Total {len(image_documents)} frames found.")

    # 2. Prepare Text (Transcript) Documents
    transcript_path = os.path.join(input_folder, "transcript.json")
    text_nodes = []
    
    if os.path.exists(transcript_path):
        print("🎤 Processing transcript...")
        with open(transcript_path, "r", encoding="utf-8") as f:
            data = json.load(f)
            
        # We split the transcript into segments (chunks)
        # This way, when answering, we'll know exactly which second of the video it is.
        for segment in data.get("segments", []):
            text = segment["text"]
            start_time = segment["start"]
            end_time = segment["end"]
            
            # We create a 'Node' for each sentence and add metadata
            node = TextNode(
                text=text,
                metadata={
                    "start_time": start_time,
                    "end_time": end_time,
                    "type": "audio_transcript"
                }
            )
            text_nodes.append(node)
        print(f"✅ Transcript split into {len(text_nodes)} segments.")
    else:
        print("⚠️ Transcript file not found, only images will be indexed.")

    # 3. Set Up Vector Database (LanceDB)
    # LanceDB works with local files, no need to set up a server.
    vector_store = LanceDBVectorStore(uri=db_path)
    storage_context = StorageContext.from_defaults(vector_store=vector_store)

    # 4. Create Multi-Modal Index
    # At this stage, CLIP model is downloaded (on first run) and embeddings are calculated.
    print("🧠 Starting embedding process (This may take a while)...")
    
    # We add Images and Texts to the same index
    index = MultiModalVectorStoreIndex(
        nodes=text_nodes + image_documents, # We combine both text and image nodes
        storage_context=storage_context
    )

    print("🎉 Indexing completed! Data saved to 'lancedb_data' folder.")
    return index

if __name__ == "__main__":
    create_index()