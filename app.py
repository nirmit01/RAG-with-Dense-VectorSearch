import streamlit as st
import os
import faiss
from youtube_transcript_api import YouTubeTranscriptApi
from langchain_experimental.text_splitter import SemanticChunker
from langchain_huggingface import HuggingFaceEmbeddings, HuggingFaceEndpoint, ChatHuggingFace
from langchain_community.vectorstores import FAISS
from langchain_community.docstore.in_memory import InMemoryDocstore
from langchain_core.prompts import PromptTemplate
from urllib.parse import urlparse, parse_qs
import logging
logging.getLogger("transformers").setLevel(logging.ERROR)

# --- UI Setup ---
st.set_page_config(page_title="RAG Video Summarizer", layout="centered")
st.title("📺 YouTube Video RAG Summarizer")
st.markdown("**Pipeline:** Semantic Chunking → Batched Embeddings → FAISS HNSW → LLM Generation")

# --- Sidebar Inputs ---
with st.sidebar:
    st.header("🔑 Credentials")
    hf_token = st.text_input("HuggingFace API Token", type="password")
    st.markdown("Get your free token from [HuggingFace Settings](https://huggingface.co/settings/tokens)")

# --- Main Inputs ---
youtube_url = st.text_input("🔗 Enter YouTube Video URL")
user_query = st.text_input("❓ Ask a question about the video")

def get_youtube_id(url):
    parsed = urlparse(url)
    if parsed.hostname in ("youtu.be", "www.youtu.be"):
        return parsed.path.lstrip("/")
    if parsed.hostname in ("youtube.com", "www.youtube.com", "m.youtube.com"):
        qs = parse_qs(parsed.query)
        return qs.get("v", [None])[0]
    return None

if st.button("🚀 Process & Answer"):
    if not hf_token or not youtube_url or not user_query:
        st.warning("⚠️ Please provide your HuggingFace Token, a YouTube URL, and a question.")
    else:
        os.environ["HUGGINGFACEHUB_API_TOKEN"] = hf_token
        
        try:
            with st.status("Running Advanced RAG Pipeline...", expanded=True) as status:
                
                st.write("📥 Fetching video transcript...")
                video_id = get_youtube_id(youtube_url)
                
                # Updated syntax for the newest library version
                ytt_api = YouTubeTranscriptApi()
                fetched_transcript = ytt_api.fetch(video_id)
                raw_transcript = fetched_transcript.to_raw_data()
                transcript = " ".join(item["text"] for item in raw_transcript)
                
                st.write("🧠 Semantic chunking & batched inference...")
                embeddings = HuggingFaceEmbeddings(
                    model_name="sentence-transformers/all-MiniLM-L6-v2",
                    encode_kwargs={'batch_size': 32}
                )
                semantic_splitter = SemanticChunker(embeddings)
                chunks = semantic_splitter.create_documents([transcript])
                
                st.write("⚡ Building FAISS HNSW graph index...")
                hnsw_index = faiss.IndexHNSWFlat(384, 32)
                vector_store = FAISS(
                    embedding_function=embeddings,
                    index=hnsw_index,
                    docstore=InMemoryDocstore(),
                    index_to_docstore_id={}
                )
                vector_store.add_documents(chunks)
                
                st.write("🤖 Generating final answer...")
                retriever = vector_store.as_retriever(search_kwargs={"k": 4})
                retrieved_docs = retriever.invoke(user_query)
                context_text = "\n\n".join(doc.page_content for doc in retrieved_docs)
                
                # Using your original working model
                llm = HuggingFaceEndpoint(
                    repo_id="openai/gpt-oss-120b", 
                    task="text-generation"
                )
                model = ChatHuggingFace(llm=llm)
                
                # Using your exact original prompt format
                prompt = PromptTemplate(
                    template="""
                    You are a helpful assistant.
                    Answer only from the provided transcript context.
                    If the context is insufficient, just say you don't know.

                    {context}
                    Question : {question}
                    """,
                    input_variables=['context','question']
                )
                
                final_prompt = prompt.invoke({"context": context_text, "question": user_query})
                answer = model.invoke(final_prompt)
                
                status.update(label="Pipeline Complete!", state="complete", expanded=False)
            
            st.success("Analysis Complete!")
            st.subheader("Answer")
            st.write(answer.content)
            
            with st.expander("🔍 View Retrieved Context Chunks"):
                for i, doc in enumerate(retrieved_docs):
                    st.markdown(f"**Chunk {i+1}:**\n{doc.page_content}\n---")
                    
        except Exception as e:
            st.error(f"An error occurred: {str(e)}")