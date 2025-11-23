# nlp_project_ui.py
# Fake News Detection — DistilBERT + LIME with GPU-safe explainers (run on CPU)
import os
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "max_split_size_mb:128")

import streamlit as st
import pandas as pd
import numpy as np
import torch
from torch.utils.data import DataLoader
from torch.optim import AdamW
from transformers import DistilBertTokenizer, DistilBertForSequenceClassification, get_linear_schedule_with_warmup
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, roc_curve, auc
import matplotlib.pyplot as plt
from lime.lime_text import LimeTextExplainer
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
import re
import sqlite3
from wordcloud import WordCloud
import seaborn as sns
from sklearn.feature_extraction.text import TfidfVectorizer

# ------------------------------
# Setup & page config
# ------------------------------
nltk.download('stopwords', quiet=True)
st.set_page_config(page_title="Fake News Detection", layout="wide", page_icon="📰")
st.title("📰 Fake News / Misinformation Detection (DistilBERT + LIME)")

# ------------------------------
# Simple CSS (kept light)
# ------------------------------
st.markdown("""
<style>
.card {
    background-color: #ffffff;
    border-radius: 8px;
    padding: 10px;
    margin-bottom: 8px;
    box-shadow: 0 2px 6px rgba(0,0,0,0.06);
}
</style>
""", unsafe_allow_html=True)

# ------------------------------
# Sidebar Configuration (shared)
# ------------------------------
st.sidebar.header("⚙️ Configuration")
true_path = st.sidebar.text_input("Path to True.csv", value=r"C:\SEM 5 OLD\True.csv\True.csv")
fake_path = st.sidebar.text_input("Path to Fake.csv", value=r"C:\SEM 5 OLD\Fake.csv\Fake.csv")
use_small_sample = st.sidebar.checkbox("Use small sample (fast demo)", value=True)
train_now = st.sidebar.checkbox("Train model now", value=False)
load_saved = st.sidebar.checkbox("Load saved model (if available)", value=True)
num_epochs = st.sidebar.number_input("Epochs", min_value=1, max_value=5, value=1, step=1)
batch_size = st.sidebar.selectbox("Batch size", [4, 8, 16], index=1)
max_length = st.sidebar.selectbox("Max token length", [64, 128, 256], index=1)
learning_rate = st.sidebar.number_input("Learning rate", value=2e-5, format="%.6f")

st.sidebar.header("🧹 Preprocessing")
lowercase = st.sidebar.checkbox("Lowercase text", value=True)
remove_punct = st.sidebar.checkbox("Remove punctuation", value=True)
remove_stop = st.sidebar.checkbox("Remove stopwords", value=False)
apply_stem = st.sidebar.checkbox("Apply stemming (Porter)", value=False)

stop_words = set(stopwords.words("english"))
stemmer = PorterStemmer()

def preprocess(text: str) -> str:
    x = str(text)
    if lowercase:
        x = x.lower()
    if remove_punct:
        x = re.sub(r"[^a-zA-Z0-9\s]", " ", x)
    toks = x.split()
    if remove_stop:
        toks = [t for t in toks if t not in stop_words]
    if apply_stem:
        toks = [stemmer.stem(t) for t in toks]
    return " ".join(toks)

# ------------------------------
# DB (logging predictions)
# ------------------------------
DB_PATH = "predictions_log.db"

def init_db(db_path=DB_PATH):
    conn = sqlite3.connect(db_path)
    cur = conn.cursor()
    cur.execute('''
        CREATE TABLE IF NOT EXISTS predictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            title TEXT,
            text TEXT,
            pred_label INTEGER,
            pred_conf REAL,
            timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
        )
    ''')
    conn.commit()
    conn.close()

def log_prediction(title, text, pred_label, pred_conf, db_path=DB_PATH):
    conn = sqlite3.connect(db_path)
    cur = conn.cursor()
    cur.execute('INSERT INTO predictions (title, text, pred_label, pred_conf) VALUES (?,?,?,?)',
                (title, text, int(pred_label), float(pred_conf)))
    conn.commit()
    conn.close()

def fetch_predictions(db_path=DB_PATH, limit=5000):
    conn = sqlite3.connect(db_path)
    df = pd.read_sql_query('SELECT * FROM predictions ORDER BY timestamp DESC LIMIT ?', conn, params=(limit,))
    conn.close()
    return df

init_db()

# ------------------------------
# Load Data (safe)
# ------------------------------
@st.cache_data(show_spinner=False)
def load_data(true_p, fake_p, sample=True):
    t = pd.read_csv(true_p)
    f = pd.read_csv(fake_p)
    t['label'] = 1
    f['label'] = 0
    t['title'] = t.get('title', '').astype(str)
    t['text'] = t.get('text', '').astype(str)
    f['title'] = f.get('title', '').astype(str)
    f['text'] = f.get('text', '').astype(str)
    t['content'] = t['title'] + " " + t['text']
    f['content'] = f['title'] + " " + f['text']
    full = pd.concat([t, f], ignore_index=True)
    if sample:
        return full, pd.concat([t.head(200), f.head(200)], ignore_index=True), t.head(5), f.head(5)
    return full, full, t.head(5), f.head(5)

try:
    full_df, df, true_sample, fake_sample = load_data(true_path, fake_path, use_small_sample)
    st.success(f"✅ Dataset loaded. Using {len(df)} samples for demo.")
except Exception as e:
    st.error(f"Failed to load dataset: {e}")
    st.stop()

# ------------------------------
# Preprocess Texts
# ------------------------------
df['clean'] = df['content'].apply(preprocess)

# ------------------------------
# App navigation
# ------------------------------
page = st.sidebar.selectbox("Application Page", ["Overview", "Explainability (LIME)", "Logs & Alerts", "Model Train / Eval"])

# ------------------------------
# Setup tokenizer & model loader (cached)
# ------------------------------
tokenizer = DistilBertTokenizer.from_pretrained('distilbert-base-uncased')

@st.cache_resource
def load_model_cached():
    m = DistilBertForSequenceClassification.from_pretrained('distilbert-base-uncased', num_labels=2)
    if os.path.exists("distilbert_fake_news.pt"):
        try:
            m.load_state_dict(torch.load("distilbert_fake_news.pt", map_location='cpu'))
        except Exception:
            pass
    return m

model = load_model_cached()
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model.to(device)
st.info(f"🖥️ Using device: **{device}**")

# ------------------------------
# Utility: safe predict_proba
# ------------------------------
def predict_proba(texts, explain_on_cpu=False, batch_size_predict=16):
    if isinstance(texts, str):
        texts = [texts]
    orig_device = next(model.parameters()).device
    try:
        if explain_on_cpu:
            if orig_device.type != 'cpu':
                model.to(torch.device('cpu'))
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            use_device = torch.device('cpu')
        else:
            if orig_device.type != device.type:
                model.to(device)
            use_device = device

        model.eval()
        all_probs = []
        for i in range(0, len(texts), batch_size_predict):
            batch = texts[i:i+batch_size_predict]
            enc = tokenizer(batch, return_tensors="pt", truncation=True, padding=True, max_length=max_length)
            enc = {k: v.to(use_device) for k, v in enc.items()}
            with torch.no_grad():
                outputs = model(**enc)
                probs = torch.nn.functional.softmax(outputs.logits, dim=-1).cpu().numpy()
            all_probs.append(probs)
        if all_probs:
            return np.vstack(all_probs)
        else:
            return np.zeros((0, 2))
    finally:
        current_device = next(model.parameters()).device
        if not explain_on_cpu and current_device.type != device.type:
            model.to(device)
        if explain_on_cpu and device.type == 'cuda' and next(model.parameters()).device.type != 'cuda':
            model.to(device)

# ------------------------------
# Overview page
# ------------------------------
if page == "Overview":
    st.header("📘 Sample News Records")
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("✅ Real News (sample)")
        for _, row in true_sample.iterrows():
            st.markdown(f"<div class='card'><div class='card-title'>{row.get('title','')}</div><div class='card-text'>{row.get('text','')}</div></div>", unsafe_allow_html=True)
    with c2:
        st.subheader("❌ Fake News (sample)")
        for _, row in fake_sample.iterrows():
            st.markdown(f"<div class='card'><div class='card-title'>{row.get('title','')}</div><div class='card-text'>{row.get('text','')}</div></div>", unsafe_allow_html=True)

    st.header("📊 Text Preprocessing Insights")
    df['orig_len'] = df['content'].apply(lambda x: len(str(x).split()))
    df['clean_len'] = df['clean'].apply(lambda x: len(str(x).split()))

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("📝 Word Count Distribution")
        fig, ax = plt.subplots(figsize=(5, 3))
        ax.hist(df['orig_len'], bins=30, alpha=0.6, label='Original')
        ax.hist(df['clean_len'], bins=30, alpha=0.6, label='Cleaned')
        ax.set_title("Before vs After Preprocessing")
        ax.set_xlabel("Word Count")
        ax.set_ylabel("Frequency")
        ax.legend()
        st.pyplot(fig)
    with col2:
        avg_orig = df['orig_len'].mean()
        avg_clean = df['clean_len'].mean()
        st.metric(label="Before Cleaning", value=f"{avg_orig:.1f}")
        st.metric(label="After Cleaning", value=f"{avg_clean:.1f}")

    st.subheader("☁️ Word Cloud of Cleaned Text")
    text_all = " ".join(df['clean'].tolist())
    if text_all.strip():
        wordcloud = WordCloud(width=800, height=400, background_color='white', max_words=150).generate(text_all)
        fig_wc, ax_wc = plt.subplots(figsize=(10, 5))
        ax_wc.imshow(wordcloud, interpolation='bilinear')
        ax_wc.axis("off")
        st.pyplot(fig_wc)
    else:
        st.info("Not enough text to generate word cloud.")

# ------------------------------
# Explainability (LIME)
# ------------------------------
elif page == "Explainability (LIME)":
    st.header("🔍 Explainability — LIME")
    st.markdown("Note: LIME runs on **CPU** to avoid GPU out-of-memory errors.")

    st.subheader("🟠 LIME (fast, runs on CPU)")
    lime_explainer = LimeTextExplainer(class_names=["Fake","Real"])
    title_l = st.text_input("Title (LIME)", key="lime_title")
    text_l = st.text_area("Article / text (LIME)", height=220, key="lime_text")
    lime_num_features = st.number_input("LIME num_features", min_value=3, max_value=20, value=6, step=1)
    
    if st.button("Predict & Explain (LIME)"):
        if not text_l.strip():
            st.warning("Please enter text for LIME.")
        else:
            probs = predict_proba([text_l], explain_on_cpu=False)
            if probs.size == 0:
                st.error("Prediction failed.")
            else:
                pred = int(np.argmax(probs[0]))
                conf = float(np.max(probs[0]))
                label = "Real" if pred==1 else "Fake"
                st.markdown(f"**Prediction:** {label}  \n**Confidence:** {conf*100:.2f}%")
                log_prediction(title_l or "-", text_l, pred, conf)

                st.info("Running LIME explanation on CPU...")
                def lime_classifier(texts):
                    return predict_proba(texts, explain_on_cpu=True, batch_size_predict=8)
                try:
                    exp = lime_explainer.explain_instance(text_l, lime_classifier, num_features=int(lime_num_features), labels=(pred,))
                    words, weights = zip(*exp.as_list(label=pred))
                    lime_df = pd.DataFrame({"Word": words, "Importance Score": weights})
                    st.dataframe(lime_df.style.background_gradient(cmap="RdYlGn", subset=["Importance Score"]))
                    
                    fig, ax = plt.subplots(figsize=(8,5))
                    y_pos = np.arange(len(words))
                    colors = ['#27ae60' if w > 0 else '#c0392b' for w in weights]
                    bars = ax.barh(y_pos, weights, color=colors, alpha=0.9)
                    ax.set_yticks(y_pos)
                    ax.set_yticklabels(words, fontsize=11)
                    ax.invert_yaxis()
                    ax.set_xlabel("Contribution to Prediction")
                    ax.set_title(f"LIME Word Importance ({label})")
                    ax.axvline(0, color='black', linewidth=0.8)
                    for bar, w in zip(bars, weights):
                        xpos = bar.get_width()
                        ax.text(xpos + (0.02 if xpos > 0 else -0.02),
                                bar.get_y() + bar.get_height()/2,
                                f"{w:.3f}",
                                ha='left' if xpos>0 else 'right',
                                va='center', fontsize=10)
                    plt.tight_layout()
                    st.pyplot(fig)
                except Exception as ex:
                    st.error(f"LIME explanation failed: {ex}")

# ------------------------------
# Logs & Alerts Tab
# ------------------------------
elif page == "Logs & Alerts":
    st.header("🔔 Logs & Trending Fake-News Alerts")
    df_logs = fetch_predictions(limit=5000)
    st.subheader("Recent Prediction Logs")
    if df_logs.empty:
        st.info("No logs found yet. Use Explainability or Model pages to make predictions (they get logged).")
    else:
        st.dataframe(df_logs[['timestamp','title','pred_label','pred_conf']].head(200))

    st.markdown("---")
    st.subheader("Trending Keywords in Fake News (TF-IDF)")
    fake_df = df_logs[df_logs['pred_label'] == 0]
    if fake_df.empty:
        st.info("No fake predictions logged yet.")
    else:
        n_top = st.slider("Top N keywords", 10, 100, 25)
        vectorizer = TfidfVectorizer(max_features=2000, stop_words='english', ngram_range=(1,2))
        texts = fake_df['text'].astype(str).tolist()
        tfidf = vectorizer.fit_transform(texts)
        scores = np.asarray(tfidf.sum(axis=0)).ravel()
        terms = vectorizer.get_feature_names_out()
        top_idx = scores.argsort()[::-1][:n_top]
        top_terms = [(terms[i], scores[i]) for i in top_idx]
        top_df = pd.DataFrame(top_terms, columns=['term','score'])
        st.table(top_df.head(40))

        st.subheader("Word Cloud of Fake News Logs")
        wc_text = " ".join(texts)
        if wc_text.strip():
            wc = WordCloud(width=800, height=400, background_color='white').generate(wc_text)
            fig_wc, ax_wc = plt.subplots(figsize=(10,4))
            ax_wc.imshow(wc, interpolation='bilinear')
            ax_wc.axis('off')
            st.pyplot(fig_wc)

    st.markdown("---")
    st.subheader("Export / Manage Logs")
    if not df_logs.empty:
        if st.button("Export logs to CSV"):
            out = "prediction_logs_export.csv"
            df_logs.to_csv(out, index=False)
            st.success(f"Exported {len(df_logs)} rows to {out}")
        if st.button("Clear all logs (DELETE)"):
            conn = sqlite3.connect(DB_PATH)
            cur = conn.cursor()
            cur.execute("DELETE FROM predictions")
            conn.commit()
            conn.close()
            st.success("All logs cleared. Rerun the app to refresh view.")
            init_db()

# ------------------------------
# Model Train / Eval Tab
# ------------------------------
elif page == "Model Train / Eval":
    st.header("⚙️ Model Training & Evaluation")
    st.write("This section controls training and evaluation. Use caution with GPU memory for large batches / long token lengths.")

    train_texts, val_texts, train_labels, val_labels = train_test_split(
        df['clean'].tolist(), df['label'].tolist(), test_size=0.2, random_state=42, stratify=df['label']
    )

    tokenizer = DistilBertTokenizer.from_pretrained('distilbert-base-uncased')
    train_enc = tokenizer(train_texts, truncation=True, padding=True, max_length=max_length)
    val_enc = tokenizer(val_texts, truncation=True, padding=True, max_length=max_length)

    class NewsDataset(torch.utils.data.Dataset):
        def __init__(self, enc, labels):
            self.enc, self.labels = enc, labels
        def __len__(self):
            return len(self.labels)
        def __getitem__(self, idx):
            item = {k: torch.tensor(v[idx]) for k, v in self.enc.items()}
            item['labels'] = torch.tensor(self.labels[idx], dtype=torch.long)
            return item

    train_ds = NewsDataset(train_enc, train_labels)
    val_ds = NewsDataset(val_enc, val_labels)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    st.info(f"🖥️ Using device: **{device}** (training/prediction)")

    training_model = DistilBertForSequenceClassification.from_pretrained('distilbert-base-uncased', num_labels=2).to(device)
    optimizer = AdamW(training_model.parameters(), lr=learning_rate)
    total_steps = len(train_loader) * num_epochs
    scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=0, num_training_steps=total_steps)
    loss_fn = torch.nn.CrossEntropyLoss()

    if train_now:
        st.info("Training started...")
        for epoch in range(num_epochs):
            training_model.train()
            losses = []
            for batch in train_loader:
                batch = {k:v.to(device) for k,v in batch.items()}
                optimizer.zero_grad()
                outputs = training_model(**batch)
                loss = outputs.loss
                loss.backward()
                optimizer.step()
                scheduler.step()
                losses.append(loss.item())
            st.write(f"Epoch {epoch+1}/{num_epochs}, Loss: {np.mean(losses):.4f}")

        torch.save(training_model.state_dict(), "distilbert_fake_news.pt")
        st.success("Training complete & model saved as distilbert_fake_news.pt")

        st.subheader("Evaluation on validation set")
        training_model.eval()
        all_preds, all_true = [], []
        for batch in val_loader:
            batch = {k:v.to(device) for k,v in batch.items()}
            with torch.no_grad():
                logits = training_model(**batch).logits
            all_preds.extend(torch.argmax(logits, dim=-1).cpu().numpy())
            all_true.extend(batch['labels'].cpu().numpy())

        st.write("Accuracy:", accuracy_score(all_true, all_preds))
        st.text(classification_report(all_true, all_preds, target_names=["Fake","Real"]))
        cm = confusion_matrix(all_true, all_preds)
        fig, ax = plt.subplots()
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=["Fake","Real"], yticklabels=["Fake","Real"], ax=ax)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        st.pyplot(fig)
