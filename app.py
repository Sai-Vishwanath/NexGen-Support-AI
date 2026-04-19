import streamlit as st
import pandas as pd
import joblib
from sentence_transformers import SentenceTransformer, util
from groq import Groq

# --- 1. Page Setup & Premium CSS ---
st.set_page_config(page_title="NexGen Support AI", page_icon="⚡", layout="wide")

# Injecting Advanced CSS for a sleek, modern SaaS look
st.markdown("""
    <style>
    /* Gradient text for the main header */
    .main-header {
        font-size: 48px !important;
        font-weight: 800;
        background: -webkit-linear-gradient(45deg, #8A2BE2, #FF007F);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: -15px;
        padding-top: 10px;
    }
    .sub-header { 
        font-size: 18px !important; 
        color: #A0AEC0; 
        margin-bottom: 25px; 
        font-weight: 400;
    }
    
    /* Styling the text area to look modern */
    .stTextArea textarea {
        background-color: #151521 !important;
        color: #E2E8F0 !important;
        border-radius: 10px;
        border: 1px solid #2D3748 !important;
        padding: 15px;
    }
    .stTextArea textarea:focus {
        border: 1px solid #8A2BE2 !important;
        box-shadow: 0 0 15px rgba(138, 43, 226, 0.3) !important;
    }
    
    /* Modern Button styling with hover effect */
    .stButton>button {
        border-radius: 8px;
        background: linear-gradient(90deg, #8A2BE2 0%, #FF007F 100%);
        color: white;
        border: none;
        padding: 10px 20px;
        transition: all 0.3s ease;
        font-weight: 600;
    }
    .stButton>button:hover {
        transform: translateY(-2px);
        box-shadow: 0 8px 20px rgba(255, 0, 127, 0.4);
        color: white;
    }
    
    /* Metric Cards styling */
    div[data-testid="stMetricValue"] {
        font-size: 32px !important;
        background: -webkit-linear-gradient(45deg, #00E5FF, #8A2BE2);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-weight: 800;
    }
    
    /* Subtle borders for expanders */
    .streamlit-expanderHeader {
        background-color: #1E1E2E;
        border-radius: 8px;
    }
    </style>
""", unsafe_allow_html=True)

# --- 2. Sidebar Configuration ---
with st.sidebar:
    st.markdown("### ⚡ **NexGen AI**")
    st.markdown("---")
    st.markdown("### ⚙️ Engine Config")
    api_key = st.text_input("Groq API Key:", type="password", help="Authenticate with Groq Cloud")
    st.markdown("---")
    st.markdown("### 🟢 System Status")
    st.markdown("✅ **Vector DB:** 2,000 Records")
    st.markdown("✅ **LLM:** Meta Llama-3.1")
    st.markdown("✅ **Latency:** < 1.5s")

# --- 3. Main Header ---
st.markdown('<p class="main-header">⚡ NexGen Support Engine</p>', unsafe_allow_html=True)
st.markdown('<p class="sub-header">Autonomous Ticket Routing & RAG Resolution Dashboard</p>', unsafe_allow_html=True)
st.markdown("---")

# --- 4. Load Models (Cached) ---
@st.cache_resource
def load_assets():
    classifier = joblib.load('ticket_routing_model_optimized.pkl')
    vectorizer = joblib.load('tfidf_vectorizer.pkl')
    retriever = SentenceTransformer('all-MiniLM-L6-v2')
    
    df = pd.read_csv('aa_dataset-tickets-multi-lang-5-2-50-version.csv')
    df_en = df[(df['language'] == 'en') & (df['answer'].notnull())].copy()
    knowledge_base = df_en.sample(2000, random_state=42).reset_index(drop=True)
    corpus_embeddings = retriever.encode(knowledge_base['body'].astype(str).tolist(), convert_to_tensor=True)
    
    return classifier, vectorizer, retriever, knowledge_base, corpus_embeddings

with st.spinner("Initializing Vector Engine..."):
    classifier, vectorizer, retriever, knowledge_base, corpus_embeddings = load_assets()

# --- 5. Dashboard Layout ---
col1, col2 = st.columns([1, 1.2], gap="large")

with col1:
    st.subheader("📥 Incoming Ticket")
    user_query = st.text_area("Customer Message:", placeholder="Paste the customer's email or complaint here...", height=250)
    submit_btn = st.button("🚀 Execute AI Pipeline", use_container_width=True)

# --- 6. The AI Logic & Output Display ---
if submit_btn:
    if not api_key:
        st.error("⚠️ Access Denied: Please authenticate with your Groq API Key in the sidebar.")
    elif user_query.strip():
        
        with col2:
            st.subheader("📊 Execution Telemetry")
            
            with st.status("🧠 Engaging Neural Pipeline...", expanded=True) as status:
                
                st.write("🔍 **Phase 1:** TF-IDF Vectorization & Routing...")
                clean_query = user_query.lower()
                query_vec = vectorizer.transform([clean_query])
                predicted_queue = classifier.predict(query_vec)[0]
                
                st.write("📚 **Phase 2:** Semantic Search via all-MiniLM-L6-v2...")
                query_embedding = retriever.encode(user_query, convert_to_tensor=True)
                hits = util.semantic_search(query_embedding, corpus_embeddings, top_k=1)[0]
                best_match_idx = hits[0]['corpus_id']
                similarity_score = hits[0]['score']
                past_ticket_issue = knowledge_base.iloc[best_match_idx]['body']
                past_ticket_answer = knowledge_base.iloc[best_match_idx]['answer']
                
                st.write("✍️ **Phase 3:** LLM Generation via Llama-3.1-8B...")
                client = Groq(api_key=api_key)
                prompt = f"""
                You are a professional customer support agent. 
                New ticket: "{user_query}"
                Past human resolution policy: "{past_ticket_answer}"
                
                Task: Write a polite, empathetic email to the new customer addressing their issue. 
                Strictly use the past agent's answer as your factual guideline. Keep it concise.
                """
                chat_completion = client.chat.completions.create(
                    messages=[{"role": "user", "content": prompt}],
                    model="llama-3.1-8b-instant", 
                    temperature=0.3 
                )
                generated_email = chat_completion.choices[0].message.content
                
                status.update(label="✅ Pipeline Executed Successfully", state="complete", expanded=False)

            st.markdown("### 🎯 Telemetry")
            metric_col1, metric_col2 = st.columns(2)
            metric_col1.metric(label="Assigned Queue", value=predicted_queue, delta="Logistic Regression")
            metric_col2.metric(label="RAG Match Score", value=f"{similarity_score:.2f} / 1.0", delta="Cosine Similarity")
            
            st.markdown("### 🤖 Synthesized Response")
            with st.chat_message("assistant", avatar="⚡"):
                st.write(generated_email)
                
            with st.expander("👁️ System Logs: Context Retrieved"):
                st.write("**Matched Query:**", past_ticket_issue)
                st.write("**Grounded Policy:**", past_ticket_answer)