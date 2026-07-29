"""
train_and_save.py
==================
Run this ONCE, locally or on Colab (GPU makes it faster), to fine-tune the
embedding model and build the FAISS index. It saves everything to disk so
the Streamlit app never has to re-train — it just loads these files.

Usage:
    python train_and_save.py

After it finishes, you'll have a new folder: artifacts/
    artifacts/
        finetuned_interview_embedder/   <- the fine-tuned SentenceTransformer
        questions_df.pkl                <- the preprocessed dataframe
        question_embeddings.npy         <- embeddings for every question
        faiss_index.index               <- the FAISS index

Commit the whole artifacts/ folder to your GitHub repo (use Git LFS for the
model files — see the note at the bottom of this file) so app.py can load
it directly without retraining.
"""

import os
import re
import warnings

import faiss
import nltk
import numpy as np
import pandas as pd
from sentence_transformers import InputExample, SentenceTransformer, losses
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader

warnings.filterwarnings("ignore")

CSV_PATH = "ai_interviewer_questions_dataset_500_balanced (1).csv"
ARTIFACTS_DIR = "artifacts"

for pkg in ["punkt", "punkt_tab", "stopwords", "wordnet", "omw-1.4"]:
    try:
        nltk.data.find(f"tokenizers/{pkg}" if "punkt" in pkg else f"corpora/{pkg}")
    except LookupError:
        nltk.download(pkg, quiet=True)

from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize

lemmatizer = WordNetLemmatizer()
stop_words = set(stopwords.words("english"))


def preprocess_text(text):
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r"[^a-z\s]", " ", text)
    tokens = word_tokenize(text)
    return " ".join(
        lemmatizer.lemmatize(tok) for tok in tokens if tok not in stop_words and len(tok) > 1
    )


def main():
    os.makedirs(ARTIFACTS_DIR, exist_ok=True)

    print("Loading dataset...")
    df = pd.read_csv(CSV_PATH)

    df["question_clean"] = df["question"].apply(preprocess_text)
    df["ideal_answer_clean"] = df["ideal_answer"].apply(preprocess_text)
    df["keywords_clean"] = df["keywords"].apply(preprocess_text)
    df["retrieval_text"] = df["question_clean"] + " " + df["keywords_clean"]

    train_df, _ = train_test_split(df, test_size=0.2, random_state=42, stratify=df["job_role"])

    print("Fine-tuning the embedding model...")
    model = SentenceTransformer("all-MiniLM-L6-v2")

    train_examples = []
    for _, row in train_df.iterrows():
        question = row["question"]
        ideal_answer = row["ideal_answer"]
        keywords_text = row["keywords"].replace("|", " ")

        train_examples.append(InputExample(texts=[question, ideal_answer]))
        train_examples.append(InputExample(texts=[question, keywords_text]))

        fu_raw = row.get("follow_up_questions", "")
        if isinstance(fu_raw, str) and fu_raw.strip():
            for fu in fu_raw.split("|"):
                fu = fu.strip()
                if fu:
                    train_examples.append(InputExample(texts=[question, fu]))

    train_dataloader = DataLoader(train_examples, shuffle=True, batch_size=32)
    train_loss = losses.MultipleNegativesRankingLoss(model)

    model.fit(
        train_objectives=[(train_dataloader, train_loss)],
        epochs=2,
        warmup_steps=int(len(train_dataloader) * 0.1),
        optimizer_params={"lr": 2e-5},
        show_progress_bar=True,
    )

    model_dir = os.path.join(ARTIFACTS_DIR, "finetuned_interview_embedder")
    model.save(model_dir)
    print(f"Saved fine-tuned model to {model_dir}")

    print("Building FAISS index...")
    question_embeddings = model.encode(df["retrieval_text"].tolist(), convert_to_numpy=True, show_progress_bar=True)
    faiss.normalize_L2(question_embeddings)

    index = faiss.IndexFlatIP(question_embeddings.shape[1])
    index.add(question_embeddings)

    df.to_pickle(os.path.join(ARTIFACTS_DIR, "questions_df.pkl"))
    np.save(os.path.join(ARTIFACTS_DIR, "question_embeddings.npy"), question_embeddings)
    faiss.write_index(index, os.path.join(ARTIFACTS_DIR, "faiss_index.index"))

    print(f"\n✅ Done. Everything saved under: {os.path.abspath(ARTIFACTS_DIR)}")
    print("Commit this whole 'artifacts/' folder to GitHub, then app.py will load it directly.")


if __name__ == "__main__":
    main()

# ------------------------------------------------------------------
# Git LFS note: the fine-tuned model folder can be 80-100MB+, which
# GitHub doesn't handle well as a normal commit. Before committing:
#
#   git lfs install
#   git lfs track "artifacts/finetuned_interview_embedder/**"
#   git lfs track "artifacts/*.npy"
#   git lfs track "artifacts/*.index"
#   git add .gitattributes artifacts/
#   git commit -m "Add trained model artifacts"
#   git push
# ------------------------------------------------------------------
