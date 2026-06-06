# Redrob Hackathon v4 - Team Snehith

## Architecture Overview
This pipeline uses a highly efficient Two-Stage Hybrid Re-ranker optimized for CPU execution. 
1. **Semantic Search:** Fast dense vector embedding to retrieve the top 200 conceptually aligned candidates.
2. **Sparse Keyword Matrix:** Localized intersection scoring against exact JD requirements to enforce strict technical alignment.
3. **Honeypot Shield:** Programmatic heuristics to filter impossible experience/timeline anomalies.

## Pre-requisites & Data Setup
To comply with the 5-minute CPU constraint, this architecture uses pre-computed dense embeddings. 

1. Ensure the released `candidates.jsonl` and `job_description.docx` are placed inside the `data/` folder.
2. **Download the pre-computed embeddings:**
   Download `candidate_embeddings.npy` from this link and place it inside the `data/` folder:
   [https://drive.google.com/file/d/1tpGAoWF09b_i1_TjjGy9uioY0HIb2TMq/view?usp=sharing]

## Setup & Execution
This pipeline is designed to run completely offline without external API calls.

1. Install dependencies:
`pip install -r requirements.txt`

2. Run the pipeline:
`python main.py`