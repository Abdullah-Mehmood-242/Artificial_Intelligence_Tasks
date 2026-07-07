import pandas as pd
import nltk
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer
from nltk.corpus import stopwords
import string
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import gradio as gr
import os

print("--- Initializing Enterprise NLP Pipeline ---")

# 1. Download required NLTK corpuses
nltk.download('punkt_tab', quiet=True)
nltk.download('wordnet', quiet=True)
nltk.download('stopwords', quiet=True)

lemmatizer = WordNetLemmatizer()
stop_words = set(stopwords.words('english'))

# 2. Advanced Text Normalization Function
def clean_text(text):
    """Strips punctuation, removes stopwords, and lemmatizes the text."""
    # Lowercase
    text = text.lower()
    # Strip punctuation
    text = text.translate(str.maketrans('', '', string.punctuation))
    # Tokenize
    tokens = word_tokenize(text)
    # Remove stopwords and lemmatize
    cleaned_tokens = [lemmatizer.lemmatize(w) for w in tokens if w not in stop_words]
    return " ".join(cleaned_tokens)

# 3. Data Ingestion Pipeline
# Dynamically get the directory where THIS script is actually located
script_dir = os.path.dirname(os.path.abspath(__file__))

# Build the absolute path to the CSV file alongside it
csv_path = os.path.join(script_dir, 'faq_dataset.csv')

if not os.path.exists(csv_path):
    raise FileNotFoundError(f"[!] FATAL: Dataset missing. Searched absolute path: {csv_path}")

try:
    df = pd.read_csv(csv_path)
    if 'Question' not in df.columns or 'Answer' not in df.columns:
        raise ValueError("CSV must contain exactly 'Question' and 'Answer' headers.")
except Exception as e:
    print(f"Data ingestion failed: {e}")
    exit()

# Extract the columns into lists (This is what was missing)
questions = df['Question'].tolist()
answers = df['Answer'].tolist()

print(f"Ingested {len(questions)} FAQs. Processing vectors...")

# 4. Vector Space Generation
processed_questions = [clean_text(q) for q in questions]
vectorizer = TfidfVectorizer()
tfidf_matrix = vectorizer.fit_transform(processed_questions)

# 5. Core Retrieval Logic
def chatbot_response(user_message, history):
    # Normalize user input using the exact same pipeline
    processed_msg = clean_text(user_message)
    
    # Handle edge case where input is entirely stopwords/punctuation (e.g., "what is the?")
    if not processed_msg:
        return "Your query lacks actionable keywords. Please provide more detail."
        
    # Project user query into the TF-IDF vector space
    msg_vector = vectorizer.transform([processed_msg])
    
    # Execute Cosine Similarity dot product
    similarities = cosine_similarity(msg_vector, tfidf_matrix)
    
    # Extract the highest scoring vector index
    best_match_idx = np.argmax(similarities)
    best_score = similarities[0, best_match_idx]
    
    # Strict Confidence Threshold (0.3)
    if best_score < 0.30:
        return f"[Confidence Score: {best_score:.2f}] I do not have a reliable answer for that in my dataset. Please rephrase."
    else:
        return f"[Confidence Score: {best_score:.2f}]\n\n{answers[best_match_idx]}"

# 6. Gradio UI Deployment
print("--- Launching Chat Interface ---")
app = gr.ChatInterface(
    fn=chatbot_response,
    title="⚙️ Enterprise FAQ Assistant",
    description="NLP Retrieval-Based Chatbot utilizing TF-IDF and Cosine Similarity."
)

if __name__ == "__main__":
    app.launch()