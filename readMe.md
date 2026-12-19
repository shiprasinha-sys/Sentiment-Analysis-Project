Product Review Sentiment Analysis Using Machine Learning

An end-to-end Natural Language Processing (NLP) and machine learning project that classifies customer product reviews into Positive or Negative sentiment while addressing severe class imbalance, deployed via an interactive Streamlit web application.

📌 Project Overview

E-commerce review datasets are heavily skewed toward positive ratings, causing standard classifiers to achieve deceptively high overall accuracy while failing to detect negative customer feedback. This project builds a reproducible sentiment classification pipeline using TF-IDF feature extraction (with unigrams and bigrams) and class-balanced Logistic Regression, deployed as a live web app for real-time inference.

📊 Dataset & Preprocessing

• Source: Amazon Product Reviews (reviews.csv, 1,597 initial rows across 27 columns)
• Cleaning & Filtering:
	• Removed 420 rows with missing rating values (reviews.rating)
	• Excluded 124 neutral 3-star reviews to establish clear binary polarity
	• Final Labeled Dataset: 1,053 reviews (977 Positive [4–5 stars] vs. 76 Negative [1–2 stars], ~92.8% / 7.2% class split)
• Train-Test Split: 80% Training / 20% Testing (211 test samples: 198 Positive, 13 Negative)

🧪 Methodology & Experimental Results


1. Model Comparison (Unigram TF-IDF)

Four classical machine learning algorithms were evaluated on the imbalanced test set to compare minority-class detection:

Model	Overall Accuracy	Negative Precision	Negative Recall	Negative F1-Score
Logistic Regression (Balanced)
	92.9%	0.44	0.615	0.516
Linear SVM (Balanced)
	94.3%	0.62	0.385	0.476
Random Forest (Balanced)
	91.0%	0.31	0.308	0.308
Multinomial Naive Bayes
	93.8%	0.00	0.000	0.000

1. Model Comparison (Unigram TF-IDF)Export to Sheets
Key Insight: Unweighted MultinomialNB achieved 93.8% accuracy solely by predicting every review as Positive (0.000 Negative recall), demonstrating why Recall and F1-Score on the minority class are essential metrics for imbalanced review data.

2. Feature Engineering: Unigrams vs. Bigrams

Upgrading TfidfVectorizer to capture both single words and two-word phrases (ngram_range=(1, 2), max_features=5000) preserved negation context (e.g., "doesn't work", "not good") and significantly improved precision and F1-score:

Configuration	Accuracy	Negative Precision	Negative Recall	Negative F1-Score	Macro F1
Logistic Regression (Unigrams)
	92.9%	0.44	0.62	0.52	0.74
Logistic Regression (Unigrams + Bigrams)
	95.0%	0.58	0.54	0.56	0.77

2. Feature Engineering: Unigrams vs. BigramsExport to Sheets

📁 Project Structure

Hide Code
ASCII
Sentiment_Analysis_Project/
├── 01_data_exploration.ipynb   # Data cleaning, EDA, model comparison, charts & tuning
├── app.py                      # Streamlit web application for live sentiment prediction
├── reviews.csv                 # Raw Amazon product reviews dataset
├── tfidf_bigram.pkl            # Saved TF-IDF vectorizer (unigrams + bigrams)
├── sentiment_model.pkl         # Saved Logistic Regression (balanced) model
└── README.md                   # Project documentation
Use code with caution.

🚀 How to Run Locally

1. Navigate to the project folder and activate your virtual environment:bash
cd Sentiment_Analysis_Project
.\venv\Scripts\activate
Use code with caution.
2. Install required dependencies:bash
pip install pandas numpy scikit-learn matplotlib seaborn joblib streamlit
Use code with caution.
3. Launch the Streamlit web app:bash
streamlit run app.py
Use code with caution.
4. Open http://localhost:8501 in your browser, enter any product review, and click Analyze Sentiment.

🔮 Future Scope

• Add batch CSV upload support in Streamlit to classify large review spreadsheets at once.
• Experiment with oversampling techniques (such as SMOTE) or transformer-based embeddings (e.g., DistilBERT) to further improve minority-class recall.