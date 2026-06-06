import os
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

print("Loading vector model...")
# Optimized for standard CPUs
model = SentenceTransformer('all-MiniLM-L6-v2')

def get_batch_semantic_scores(jd_text, candidate_texts):
    jd_vector = model.encode([jd_text])
    
    # THE HACKATHON CACHE TRICK
    cache_file = "data/candidate_embeddings.npy"
    
    if os.path.exists(cache_file):
        print("🚀 CACHE FOUND! Loading vectors instantly...")
        candidate_vectors = np.load(cache_file)
    else:
        print("Vectorizing candidates (This will take a few minutes, but happens ONLY ONCE)...")
        # Max CPU utilization with batch_size=256
        candidate_vectors = model.encode(candidate_texts, batch_size=256, show_progress_bar=True)
        
        print("Saving vectors to cache...")
        np.save(cache_file, candidate_vectors)
    
    # Calculate all scores instantly using C-backend matrix math
    scores = cosine_similarity(jd_vector, candidate_vectors)[0]
    
    return scores