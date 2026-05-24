import streamlit as st
import torch
from pathlib import Path
from sentence_transformers import SentenceTransformer, util
import pickle

BASE_DIR = Path(__file__).resolve().parent
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


@st.cache_data(show_spinner=False)
def load_pickle(file_name):
    with open(BASE_DIR / "models" / file_name, "rb") as file:
        return pickle.load(file)


@st.cache_resource(show_spinner=False)
def load_recommendation_model():
    return SentenceTransformer(MODEL_NAME)


embeddings = load_pickle("embeddings.pkl")
sentences = load_pickle("sentences.pkl")
rec_model = load_recommendation_model()


def recommendation(input_paper):
    # Calculate cosine similarity scores between the embeddings of input_paper and all papers in the dataset.
    query_embedding = rec_model.encode(input_paper, convert_to_tensor=True)
    cosine_scores = util.cos_sim(embeddings, query_embedding)

    # Get the indices of the top-k most similar papers based on cosine similarity.
    top_similar_papers = torch.topk(cosine_scores, dim=0, k=5, sorted=True)

    # Retrieve the titles of the top similar papers.
    papers_list = []
    for i in top_similar_papers.indices:
        papers_list.append(sentences[i.item()])

    return papers_list




st.title("Research Paper Recommendation System")
input_paper = st.text_input("Enter paper title...")

if st.button("Recommend"):
    if not input_paper.strip():
        st.warning("Please enter a paper title.")
        st.stop()

    recommend_papers = recommendation(input_paper)
    st.subheader("Recommended Papers")
    st.write(recommend_papers)
