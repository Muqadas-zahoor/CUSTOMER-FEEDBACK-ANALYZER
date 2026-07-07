# Customer Feedback Analyzer

**Student ID:** Mtech-AI26055
**Task:** Categorize customer feedback automatically using NLP
**Algorithm:** Text Classification — TF-IDF + Multinomial Naive Bayes (Phase 1)
**GUI:** PyQt5
**Difficulty:** Intermediate

## What it does
Businesses receive large volumes of customer feedback and need a fast way to
sort it into categories instead of reading every comment manually. This app
takes a piece of feedback text and automatically predicts its category:
**Positive, Negative, Neutral, Delivery Issue, Product Quality, Pricing,**
or **Customer Service**.

## How it works
1. **Text cleaning** — lowercasing, punctuation/number removal, stopword removal.
2. **TF-IDF vectorization** — converts cleaned text into numeric features.
3. **Multinomial Naive Bayes** — classifies the vector into a category.
4. The app ships with a built-in, balanced 70-example training set, so it
   works immediately — no external files required.
5. You can also load your own labeled CSV (`sample_dataset.csv` included)
   to retrain the model on different data.

## Files
- `main.py` — the complete application (run this)
- `requirements.txt` — required Python packages
- `sample_dataset.csv` — example CSV to test the "Load Dataset" feature

## How to run

### 1. Install dependencies
```bash
pip install -r requirements.txt
```
(or individually: `pip install PyQt5 scikit-learn pandas`)

### 2. Run the app
```bash
python main.py
```

A window titled **"Customer Feedback Analyzer"** will open. It is already
trained and ready to use.

### 3. Try it out
- Type feedback into the text box, e.g.
  `The package arrived late and the box was damaged`
- Click **Classify Feedback**
- The predicted category and confidence score appear, and it's logged in
  the history table below.

### 4. Test with a custom dataset (optional)
- Click **Load Dataset (CSV) & Retrain**
- Select `sample_dataset.csv` (or your own file with `feedback` and
  `category` columns)
- The model retrains instantly and shows the new accuracy.
- Click **Reset to Sample Data** to go back to the built-in dataset anytime.

## Notes
- No internet connection or external downloads (like NLTK data) are
  needed — stopwords are built into the script.
- If two categories overlap in meaning (e.g. "poor quality" could be
  Negative or Product Quality), the model may occasionally pick either —
  this is normal behavior for text classification on ambiguous phrasing.
  ## repository link:
  https://codespaces.new/Muqadas-zahoor/CUSTOMER-FEEDBACK-ANALYZER
