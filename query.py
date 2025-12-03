import os
from llama_index.core import StorageContext, load_index_from_storage
from llama_index.vector_stores.lancedb import LanceDBVectorStore
from llama_index.multi_modal_llms.openai import OpenAIMultiModal
from llama_index.core.schema import ImageNode

DB_PATH = "lancedb_data"
OPENAI_API_KEY = "your_open_ai_key"

os.environ["OPENAI_API_KEY"] = OPENAI_API_KEY

def chat_loop():
    print("🚀 Loading database...")
    
    vector_store = LanceDBVectorStore(uri=DB_PATH)
    
    from llama_index.core.indices import MultiModalVectorStoreIndex
    index = MultiModalVectorStoreIndex.from_vector_store(vector_store=vector_store)

    from llama_index.core import Settings
    from llama_index.llms.openai import OpenAI
    
    Settings.llm = OpenAI(model="gpt-4o", api_key=OPENAI_API_KEY, max_tokens=300)

    query_engine = index.as_query_engine(
        similarity_top_k=3,
        image_similarity_top_k=2
    )
    
    print("\n✅ System Ready! (Type 'q' to exit)")
    print("-" * 50)

    while True:
        query = input("\nYou: ")
        if query.lower() in ['q', 'exit']:
            break
        
        print("🤖 Thinking (Scanning images and audio transcripts)...")
        
        response = query_engine.query(query)
        
        print(f"\nAI: {response}\n")
        
        print("[Sources Used]")
        for node in response.source_nodes:
            if isinstance(node.node, ImageNode):
                file_path = node.node.metadata.get("file_path", "Unknown Image")
                print(f"🖼️  Image: {file_path} (Score: {node.score:.4f})")
            else:
                # If source is text (Transcript)
                start = node.node.metadata.get('start_time', 0)
                print(f"🎤 Audio Text ({start:.1f}s): \"{node.node.get_content()[:50]}...\"")

        print("-" * 50)

if __name__ == "__main__":
    if OPENAI_API_KEY == "sk-...":
        OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
        
    if not OPENAI_API_KEY:
        print("❌ Error: OpenAI API Key not found!")
    else:
        chat_loop()