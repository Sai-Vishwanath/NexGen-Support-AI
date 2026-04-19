# ⚡ NexGen AI Support Agent: Autonomous Ticket Routing & RAG Resolution

## 📌 Project Overview
This project is an end-to-end Machine Learning and Generative AI pipeline designed to automate customer support. It replaces traditional, manual ticket routing with a highly accurate NLP classifier and uses a Retrieval-Augmented Generation (RAG) architecture to auto-draft factually grounded email responses based on historical company data.

## 🚀 Key Features
* **Phase 1: Intelligent Routing (Traditional ML)** * Utilizes TF-IDF vectorization and an Optimized Logistic Regression model to classify incoming tickets into 10 distinct corporate departments.
  * Handles class imbalance using weighted penalization, ensuring high recall even on minority classes like 'General Inquiry'.
* **Phase 2: Semantic Retrieval (RAG)**
  * Embeds a historical database of 2,000+ verified support tickets using the `all-MiniLM-L6-v2` neural network.
  * Maps incoming user queries to a multi-dimensional vector space to retrieve the highest Cosine Similarity match instantly.
* **Phase 3: Safe LLM Generation (GenAI)**
  * Integrates the Meta Llama-3.1-8B model via the Groq Cloud API.
  * Uses strict prompt engineering to synthesize the retrieved context into a polite, professional email without hallucinating fake policies or promises.
* **Modern UI/UX:** Built on Streamlit with a custom dark-mode CSS theme, providing an enterprise-grade command center dashboard.

## 🛠️ Tech Stack
* **Language:** Python
* **Machine Learning:** Scikit-Learn, NLTK, Pandas, NumPy
* **Deep Learning / NLP:** Sentence-Transformers (HuggingFace)
* **Generative AI:** Groq API (Llama-3.1)
* **Frontend:** Streamlit

## 💻 How to Run Locally

1. **Clone the repository:**
   ```bash
   git clone [https://github.com/YOUR-USERNAME/NexGen-Support-AI.git](https://github.com/YOUR-USERNAME/NexGen-Support-AI.git)
   cd NexGen-Support-AI
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Run the Application:**
   ```bash
   python -m streamlit run app.py
   ```

4. **Authenticate:** Paste your free Groq API Key into the app's sidebar to unlock the Generation engine.

## 📄 Academic Validation
This system architecture aligns with recent 2025/2026 industry standards for enterprise AI, specifically modeling frameworks outlined in papers such as *RAG4Tickets: AI-Powered Ticket Resolution via Retrieval-Augmented Generation*.