# ==============================================================================
# 1. Import Necessary Libraries & Load Environment Variables
# ==============================================================================
import os
import gradio as gr
from dotenv import load_dotenv

from langchain_community.document_loaders import DirectoryLoader, PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.chains import RetrievalQA

# --- MODIFICATION: Replaced OpenAI with Google Generative AI ---
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings

# --- Pinecone Imports ---
from pinecone import Pinecone as PineconeClient
from pinecone import ServerlessSpec
from langchain_pinecone import PineconeVectorStore

# Load environment variables from .env file
load_dotenv()

# Check for API keys
if "GOOGLE_API_KEY" not in os.environ:
    raise ValueError("GOOGLE_API_KEY not found in environment variables.")
if "PINECONE_API_KEY" not in os.environ:
    raise ValueError("PINECONE_API_KEY not found in environment variables.")

# ==============================================================================
# 2. Define Constants and Initialize Models
# ==============================================================================
PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")
DATA_DIR = "./data" # Make sure you have a 'data' folder with your PDF files
PINECONE_INDEX_NAME = "rag-google-demo"

# --- MODIFICATION: Initialize Google's free models ---
# Initialize the embeddings model
embeddings = GoogleGenerativeAIEmbeddings(model="models/embedding-001")

# --- FIX: Updated model name and removed deprecated argument ---
# Initialize the chat model (LLM)
llm = ChatGoogleGenerativeAI(model="gemini-1.5-flash-latest", temperature=0.3)

# ==============================================================================
# 3. Load and Process Documents
# ==============================================================================
print("Loading documents from PDF files...")
# Create the data directory if it doesn't exist
os.makedirs(DATA_DIR, exist_ok=True) 

# Note: Make sure to place your PDF files inside the './data' directory
loader = DirectoryLoader(DATA_DIR, glob="*.pdf", loader_cls=PyPDFLoader, show_progress=True)
documents = loader.load()

if not documents:
    print("\nNo PDF documents found in the 'data' directory.")
    print("Please add your PDF files to the './data' folder and run the script again.")
    exit()

print(f"Loaded {len(documents)} document(s).")

print("Splitting documents into chunks...")
text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
texts = text_splitter.split_documents(documents)
print(f"Split documents into {len(texts)} chunks.")

# ==============================================================================
# 4. Setup Pinecone Vector Store
# ==============================================================================
print("Initializing Pinecone...")
pc = PineconeClient(api_key=PINECONE_API_KEY)

# Check if the Pinecone index exists. If not, create it.
if PINECONE_INDEX_NAME not in pc.list_indexes().names():
    print(f"Pinecone index '{PINECONE_INDEX_NAME}' not found. Creating a new one...")
    pc.create_index(
        name=PINECONE_INDEX_NAME,
        # The dimension for Google's 'embedding-001' model is 768
        dimension=768,
        metric="cosine",
        spec=ServerlessSpec(
            cloud='aws',
            region='us-east-1'
        )
    )
    print("Creating embeddings and upserting to Pinecone. This may take a moment...")
    # Use from_documents to create embeddings and upsert in one step
    vectorstore = PineconeVectorStore.from_documents(texts, embeddings, index_name=PINECONE_INDEX_NAME)
    print("Index created and documents uploaded successfully.")
else:
    print(f"Connecting to existing Pinecone index: '{PINECONE_INDEX_NAME}'...")
    # If index already exists, just connect to it
    vectorstore = PineconeVectorStore.from_existing_index(PINECONE_INDEX_NAME, embeddings)
    print("Successfully connected to the index.")


# ==============================================================================
# 5. Initialize Retrieval QA Chain
# ==============================================================================
print("Initializing Retrieval QA Chain...")
# This chain will retrieve relevant document chunks from the vector store and
# use the LLM to answer the question based on the retrieved context.
qa = RetrievalQA.from_chain_type(
    llm=llm,
    chain_type="stuff",
    retriever=vectorstore.as_retriever(search_kwargs={"k": 3}), # Retrieve top 3 results
    return_source_documents=True
)
print("Initialization complete. Launching application.")

# ==============================================================================
# 6. Create Gradio Web Interface
# ==============================================================================
def chatbot_response(query):
    """
    Function to get the response from the RetrievalQA chain.
    """
    if not query:
        return "Please enter a valid question."

    # Invoke the chain to get the answer and source documents
    result = qa.invoke(query)
    answer = result.get("result", "No answer found.")
    
    # Include source documents for reference
    sources = result.get("source_documents", [])
    if sources:
        source_info = "\n\n--- Sources ---\n"
        for i, doc in enumerate(sources):
            # Extracting page number if available in metadata
            page_num = doc.metadata.get('page', 'N/A')
            source_info += f"Source {i+1} (Page {page_num}):\n{doc.page_content[:250]}...\n\n"
        return answer + source_info
        
    return answer

# --- FIX: Updated deprecated allow_flagging argument ---
# Setup the Gradio interface
iface = gr.Interface(
    fn=chatbot_response,
    inputs=gr.Textbox(lines=3, label="Your Question", placeholder="Ask a question based on your documents..."),
    outputs=gr.Textbox(lines=10, label="Answer"),
    title="Document Q&A Chatbot with Google Gemini & Pinecone",
    description="This chatbot uses a Retrieval-Augmented Generation (RAG) architecture to answer questions from your PDF documents. The underlying models are Google's Gemini and embedding models.",
    flagging_callback=None,
    examples=[
        ["What is the main subject of the document?"],
        ["Summarize the key findings."],
    ]
)

if __name__ == "__main__":
    iface.launch()