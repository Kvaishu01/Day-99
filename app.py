# app.py
import streamlit as st
import numpy as np
import os
import re
from pathlib import Path
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(page_title="GloVe — Sentence Similarity", layout="wide")
st.title("🧠 GloVe — Sentence Similarity ")
st.write("Load GloVe vectors, enter sentences, and compute semantic similarity using averaged word embeddings.")

# ---------------------------
# Helper functions
# ---------------------------
def clean_text(s):
    s = s.lower()
    s = re.sub(r"[^a-z0-9\s']", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s

def load_glove(glove_path, dims=50, limit=None):
    """
    Load GloVe vectors from a local file (e.g. glove.6B.50d.txt).
    Params:
      glove_path: path to glove txt file
      dims: dimension (50,100,200,300)
      limit: optionally load only first N lines (for faster testing)
    Returns: dict(word -> vector), and an embedding matrix not returned here.
    """
    emb = {}
    with open(glove_path, 'r', encoding='utf8') as f:
        for i, line in enumerate(f):
            if limit and i >= limit: break
            parts = line.rstrip().split(" ")
            word = parts[0]
            vec = np.array(parts[1:], dtype=np.float32)
            if vec.size != dims:
                continue
            emb[word] = vec
    return emb

def sentence_vector(sentence, emb_index, dims=50):
    words = [w for w in clean_text(sentence).split() if w]
    if not words:
        return np.zeros(dims, dtype=np.float32)
    vecs = [emb_index[w] for w in words if w in emb_index]
    if len(vecs) == 0:
        # fallback: return zeros if no words found
        return np.zeros(dims, dtype=np.float32)
    return np.mean(vecs, axis=0)

def compute_similarity(s1, s2, emb_index, dims=50):
    v1 = sentence_vector(s1, emb_index, dims).reshape(1, -1)
    v2 = sentence_vector(s2, emb_index, dims).reshape(1, -1)
    # handle zero vectors
    if np.linalg.norm(v1) == 0 or np.linalg.norm(v2) == 0:
        return 0.0
    return float(cosine_similarity(v1, v2)[0,0])

# ---------------------------
# Instructions & GloVe loading
# ---------------------------
st.sidebar.header("GloVe Setup")
st.sidebar.write("""
1. Download a GloVe file (example: glove.6B.50d.txt) from:
   https://nlp.stanford.edu/projects/glove/  
2. Place the `.txt` file in the same folder as this app, or provide the path below.
3. For quick demo use `glove.6B.50d.txt` (50-dim) or `glove.6B.100d.txt` etc.
""")

glove_path = st.sidebar.text_input("GloVe file path", value="glove.6B.50d.txt")
dims_options = [50, 100, 200, 300]
dims = st.sidebar.selectbox("GloVe dimension", dims_options, index=0)
load_limit = st.sidebar.number_input("Debug: load only N lines (0=no limit)", min_value=0, value=0, step=1000)

if st.sidebar.button("Load GloVe"):
    if not os.path.exists(glove_path):
        st.sidebar.error(f"File not found: {glove_path}")
    else:
        with st.spinner("Loading GloVe vectors (this may take a while)..."):
            lim = None if load_limit == 0 else int(load_limit)
            emb_index = load_glove(glove_path, dims=dims, limit=lim)
            st.session_state['glove_index'] = emb_index
            st.sidebar.success(f"Loaded {len(emb_index)} embeddings (dim={dims})")

# If already loaded in session, use it
emb_index = st.session_state.get('glove_index', None)

# ---------------------------
# Inputs: sentences & corpus
# ---------------------------
st.subheader("Compare Two Sentences")
s1 = st.text_area("Sentence 1", value="A man is playing a guitar.")
s2 = st.text_area("Sentence 2", value="Someone is playing an instrument.")
if emb_index is None:
    st.info("Load GloVe vectors from the sidebar to compute semantic similarity.")
else:
    sim = compute_similarity(s1, s2, emb_index, dims=dims)
    st.metric("Cosine similarity", f"{sim:.4f}")

st.markdown("---")

st.subheader("Find Most Similar Sentence in a Small Corpus")
st.write("You can enter multiple sentences (one per line) to act as a corpus. The app will return the most similar sentence to your query.")
query = st.text_input("Query sentence", value="A woman is reading a book.")
corpus_text = st.text_area("Corpus (one sentence per line)", value="A man is playing a guitar.\nSomeone is playing an instrument.\nA woman is reading.\nA dog is barking.")
if emb_index is not None:
    corpus = [line.strip() for line in corpus_text.splitlines() if line.strip()]
    qv = sentence_vector(query, emb_index, dims=dims).reshape(1, -1)
    cvs = np.array([sentence_vector(s, emb_index, dims) for s in corpus])
    # handle zeros
    if np.linalg.norm(qv) == 0 or np.all(np.linalg.norm(cvs, axis=1) == 0):
        st.warning("Query or corpus sentences contain words not in the GloVe vocab.")
    else:
        sims = cosine_similarity(qv, cvs)[0]
        best_idx = int(np.argmax(sims))
        st.write("**Most similar sentence:**")
        st.write(f"> {corpus[best_idx]}")
        st.write(f"Similarity: {sims[best_idx]:.4f}")
        st.write("All similarities:")
        for s, sc in zip(corpus, sims):
            st.write(f"- {sc:.4f} — {s}")

st.markdown("---")
st.subheader("Examples & Tips")
st.write("""
- GloVe is a static embedding: words have a single vector regardless of context.  
- For sentence-level tasks it's a simple baseline (fast & interpretable).  
- Consider SBERT or Sentence Transformers for better sentence embeddings (contextual).  
- If many words are out-of-vocabulary, consider lowercasing / basic token normalization or use a larger GloVe file.
""")
