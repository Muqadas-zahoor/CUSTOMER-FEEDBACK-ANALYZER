"""
==========================================================================
 Customer Feedback Analyzer
==========================================================================
 Student ID : Mtech-AI26055
 Project    : Customer Feedback Analyzer
 Problem    : Businesses receive large volumes of customer feedback and
              need an automated way to categorize it (e.g. Positive,
              Negative, Delivery Issue, Pricing, etc.) instead of manually
              reading every comment.
 Algorithm  : Text Classification -> TF-IDF vectorization + Multinomial
              Naive Bayes (Phase 1 algorithm - kept unchanged)
 GUI        : PyQt5

 How it works:
   1. Raw feedback text is cleaned (lowercased, punctuation removed,
      common stopwords removed).
   2. Cleaned text is converted into numeric features using TF-IDF.
   3. A Multinomial Naive Bayes classifier is trained on labeled examples.
   4. The trained model predicts a category for any new feedback typed
      into the GUI.

 The app works immediately out of the box using a built-in, balanced
 70-example dataset. Users can also load their own CSV
 (columns: "feedback", "category") to retrain the model on real data.
==========================================================================
"""

import sys
import re
import string

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import accuracy_score

from PyQt5.QtWidgets import (
    QApplication, QWidget, QLabel, QPushButton, QTextEdit, QVBoxLayout,
    QHBoxLayout, QTableWidget, QTableWidgetItem, QMessageBox, QFileDialog,
    QHeaderView, QFrame
)
from PyQt5.QtCore import Qt
from PyQt5.QtGui import QFont


# ==========================================================================
# 1. Built-in sample dataset (balanced: 10 examples x 7 categories = 70 rows)
# ==========================================================================
SAMPLE_FEEDBACK = [
    # ---- Positive ----
    ("The product exceeded my expectations, absolutely love it", "Positive"),
    ("Amazing quality and super fast delivery, highly recommend", "Positive"),
    ("I am really happy with this purchase, works perfectly", "Positive"),
    ("Great experience overall, will definitely buy again", "Positive"),
    ("Fantastic product, exactly what I was looking for", "Positive"),
    ("Very satisfied with the build quality and design", "Positive"),
    ("Excellent value, this is exactly as advertised", "Positive"),
    ("Loved everything about this purchase, five stars", "Positive"),
    ("This is the best purchase I have made this year", "Positive"),
    ("Superb product, works flawlessly right out of the box", "Positive"),
    ("Wonderful experience, everything worked exactly as promised", "Positive"),
    ("Impressed by how well made and reliable this is", "Positive"),
    ("Couldn't be happier, this made my day", "Positive"),
    ("Beautiful design and works great every single time", "Positive"),
    ("Highly satisfied, exceeded all my expectations easily", "Positive"),

    # ---- Negative ----
    ("Terrible experience, the product stopped working immediately", "Negative"),
    ("Very disappointed, this was a complete waste of money", "Negative"),
    ("Worst purchase ever, would not recommend to anyone", "Negative"),
    ("The product is defective and completely useless", "Negative"),
    ("I regret buying this, it was a total mistake", "Negative"),
    ("Absolutely awful, nothing about this worked as expected", "Negative"),
    ("Extremely unhappy with this purchase, total letdown", "Negative"),
    ("This product is a scam, does not work at all", "Negative"),
    ("Horrible experience, broke on the very first use", "Negative"),
    ("I want a refund immediately, this was a bad decision", "Negative"),
    ("Never buying from this brand again, huge disappointment", "Negative"),
    ("Completely let down, this was a frustrating waste of time", "Negative"),
    ("Total disaster, nothing worked the way it should", "Negative"),
    ("Disgusted with this purchase, feels like a rip off", "Negative"),
    ("Awful, regret every penny spent on this", "Negative"),

    # ---- Neutral ----
    ("The product is okay, nothing special but does the job", "Neutral"),
    ("Average experience, met my basic expectations", "Neutral"),
    ("It works fine, though I expected a bit more", "Neutral"),
    ("Nothing outstanding, just an ordinary purchase", "Neutral"),
    ("Decent enough for the price, no strong opinion either way", "Neutral"),
    ("It is fine, does what it is supposed to do", "Neutral"),
    ("Not bad, not great, just an average item overall", "Neutral"),
    ("A standard product, functions as expected without surprises", "Neutral"),
    ("Middle of the road experience, nothing memorable happened", "Neutral"),
    ("It is acceptable, though I would not call it impressive", "Neutral"),
    ("Fairly ordinary, does not stand out in any way", "Neutral"),
    ("Neither good nor bad, just an average product", "Neutral"),
    ("It's a regular item, works as you would expect", "Neutral"),
    ("Nothing to write home about, just okay overall", "Neutral"),
    ("Reasonably fine, no strong feelings about it", "Neutral"),

    # ---- Delivery Issue ----
    ("My package arrived a week late with no explanation", "Delivery Issue"),
    ("The box was crushed and the item inside was damaged", "Delivery Issue"),
    ("Shipping took way longer than promised by the courier", "Delivery Issue"),
    ("The courier lost my package and never delivered it", "Delivery Issue"),
    ("Delivery was delayed multiple times without any notice", "Delivery Issue"),
    ("The tracking information was wrong the entire time", "Delivery Issue"),
    ("My order arrived at the wrong address entirely", "Delivery Issue"),
    ("Package was left outside in the rain and got ruined", "Delivery Issue"),
    ("Extremely slow shipping, took over three weeks to arrive", "Delivery Issue"),
    ("The delivery driver never rang the bell and left", "Delivery Issue"),
    ("Parcel got stuck in transit for over two weeks", "Delivery Issue"),
    ("Received someone else's order instead of mine", "Delivery Issue"),
    ("The shipment was delayed with zero communication from the carrier", "Delivery Issue"),
    ("Box arrived torn open and missing parts", "Delivery Issue"),
    ("Courier marked it delivered but I never received the package", "Delivery Issue"),

    # ---- Product Quality ----
    ("The material feels cheap and flimsy to the touch", "Product Quality"),
    ("Product stopped working after just two days of use", "Product Quality"),
    ("Build quality is poor, parts feel loose and rattle", "Product Quality"),
    ("The stitching came undone after just one wash", "Product Quality"),
    ("Screen cracked on its own within a week of use", "Product Quality"),
    ("The battery drains extremely fast, seems poorly built", "Product Quality"),
    ("Fabric quality is much worse than the pictures showed", "Product Quality"),
    ("Item feels fragile and poorly manufactured overall", "Product Quality"),
    ("The paint started peeling off after only a few days", "Product Quality"),
    ("Component snapped the very first time I used it", "Product Quality"),
    ("Plastic parts feel brittle and cheaply made", "Product Quality"),
    ("Zipper broke almost instantly, poor manufacturing", "Product Quality"),
    ("Seams are already fraying after minimal use", "Product Quality"),
    ("Hinges are loose and the material feels weak", "Product Quality"),
    ("The device overheats and the casing is poorly built", "Product Quality"),

    # ---- Pricing ----
    ("Way too expensive for what you actually get", "Pricing"),
    ("Price is not justified by the quality of the product", "Pricing"),
    ("Found the exact same item cheaper somewhere else", "Pricing"),
    ("Overpriced compared to similar products on the market", "Pricing"),
    ("The cost does not match the value provided at all", "Pricing"),
    ("Too costly for a product of this quality level", "Pricing"),
    ("Price increased right after I made my purchase", "Pricing"),
    ("Simply not worth the money being charged", "Pricing"),
    ("Good product but the pricing feels quite unfair", "Pricing"),
    ("This should cost way less given the quality offered", "Pricing"),
    ("Charged more than the listed price at checkout", "Pricing"),
    ("Competitors offer the same thing for half the price", "Pricing"),
    ("The subscription fee is way too high for the value", "Pricing"),
    ("Hidden fees made the final price much higher than expected", "Pricing"),
    ("Expensive for something that feels quite basic", "Pricing"),

    # ---- Customer Service ----
    ("Customer support was rude and unhelpful throughout the call", "Customer Service"),
    ("The support team resolved my issue within minutes, great service", "Customer Service"),
    ("Nobody responded to my emails for over a week", "Customer Service"),
    ("Staff was very polite and quick to help me out", "Customer Service"),
    ("The refund process took forever and support ignored me", "Customer Service"),
    ("Customer care team was extremely professional and kind", "Customer Service"),
    ("Support kept transferring my call without solving anything", "Customer Service"),
    ("Quick and friendly response from the support team", "Customer Service"),
    ("The representative was dismissive and unhelpful the whole time", "Customer Service"),
    ("Support team went above and beyond to help me out", "Customer Service"),
    ("Live chat agent solved my problem in under five minutes", "Customer Service"),
    ("Waited on hold for an hour and still got no help", "Customer Service"),
    ("Helpdesk staff were courteous and very knowledgeable", "Customer Service"),
    ("Support closed my ticket without actually resolving anything", "Customer Service"),
    ("The agent was patient and walked me through every step", "Customer Service"),
]


# ==========================================================================
# 2. NLP Preprocessing
# ==========================================================================
# A small built-in stopword list is used instead of downloading NLTK data,
# so the app works immediately offline with no extra setup steps.
ENGLISH_STOPWORDS = {
    "a", "an", "the", "is", "am", "are", "was", "were", "be", "been", "being",
    "this", "that", "these", "those", "it", "its", "i", "me", "my", "we",
    "our", "you", "your", "he", "she", "they", "them", "their", "and", "or",
    "but", "if", "of", "at", "by", "for", "with", "about", "to", "from",
    "in", "on", "up", "down", "over", "under", "again", "further", "then",
    "once", "there", "here", "when", "where", "why", "how", "all", "any",
    "both", "each", "few", "more", "most", "other", "some", "such", "no",
    "nor", "not", "only", "so", "than", "too", "very", "s", "t", "can",
    "will", "just", "don", "should", "now", "do", "does", "did", "have",
    "has", "had", "having", "as", "into", "out", "off", "very"
}


def clean_text(raw_text):
    """
    Cleans raw feedback text before vectorization:
      1. Lowercase everything
      2. Remove punctuation and digits
      3. Collapse extra whitespace
      4. Remove common English stopwords
    """
    text = raw_text.lower()
    text = text.translate(str.maketrans("", "", string.punctuation))
    text = re.sub(r"\d+", " ", text)
    text = re.sub(r"\s+", " ", text).strip()

    words = [word for word in text.split() if word not in ENGLISH_STOPWORDS]
    return " ".join(words)


# ==========================================================================
# 3. Feedback Classifier (Phase 1 Algorithm: TF-IDF + Multinomial Naive Bayes)
# ==========================================================================
class FeedbackClassifier:
    """Wraps the TF-IDF + Multinomial Naive Bayes text classification pipeline."""

    def __init__(self):
        self.model = Pipeline([
            ("tfidf", TfidfVectorizer(preprocessor=clean_text, ngram_range=(1, 1), min_df=1)),
            ("classifier", MultinomialNB(alpha=0.3))
        ])
        self.is_trained = False
        self.last_accuracy = None
        self.categories = []
        self.trained_on_count = 0

    def train(self, feedback_texts, feedback_labels):
        """Trains the pipeline on the given feedback texts and category labels."""
        unique_categories = set(feedback_labels)
        if len(unique_categories) < 2:
            raise ValueError("Dataset must contain at least 2 different categories.")

        # Estimate accuracy using k-fold cross-validation, which is far more
        # stable than a single small train/test split on limited data. Falls
        # back to training-set accuracy only if there isn't enough data per
        # category to form folds.
        min_samples_per_class = min(feedback_labels.count(label) for label in unique_categories)
        num_folds = min(5, min_samples_per_class)

        if num_folds >= 2:
            fold_scores = cross_val_score(
                self.model, feedback_texts, feedback_labels, cv=num_folds
            )
            self.last_accuracy = fold_scores.mean()
            self.model.fit(feedback_texts, feedback_labels)
        else:
            self.model.fit(feedback_texts, feedback_labels)
            predictions = self.model.predict(feedback_texts)
            self.last_accuracy = accuracy_score(feedback_labels, predictions)

        self.categories = sorted(unique_categories)
        self.trained_on_count = len(feedback_texts)
        self.is_trained = True

    def predict(self, feedback_text):
        """Predicts the category for a single piece of feedback text."""
        if not self.is_trained:
            raise RuntimeError("Model has not been trained yet.")
        return self.model.predict([feedback_text])[0]

    def predict_with_confidence(self, feedback_text):
        """Predicts the category and returns the model's confidence score."""
        if not self.is_trained:
            raise RuntimeError("Model has not been trained yet.")
        probabilities = self.model.predict_proba([feedback_text])[0]
        predicted_index = probabilities.argmax()
        predicted_category = self.model.classes_[predicted_index]
        confidence = probabilities[predicted_index]
        return predicted_category, confidence


# ==========================================================================
# 4. Dataset loading helper
# ==========================================================================
def load_dataset_from_csv(file_path):
    """
    Loads a labeled feedback dataset from a CSV file.
    Expected columns: 'feedback' and 'category' (case-insensitive).
    Returns two lists: feedback_texts, feedback_labels
    """
    dataframe = pd.read_csv(file_path)
    dataframe.columns = [col.strip().lower() for col in dataframe.columns]

    if "feedback" not in dataframe.columns or "category" not in dataframe.columns:
        raise ValueError("CSV must contain 'feedback' and 'category' columns.")

    dataframe = dataframe.dropna(subset=["feedback", "category"])
    feedback_texts = dataframe["feedback"].astype(str).tolist()
    feedback_labels = dataframe["category"].astype(str).tolist()

    if len(feedback_texts) == 0:
        raise ValueError("CSV file contains no usable rows.")

    return feedback_texts, feedback_labels


# ==========================================================================
# 5. Main GUI Window
# ==========================================================================
class FeedbackAnalyzerWindow(QWidget):
    def __init__(self):
        super().__init__()
        self.classifier = FeedbackClassifier()
        self._build_ui()
        self._train_on_sample_data()

    # ---------------------- UI construction ----------------------
    def _build_ui(self):
        self.setWindowTitle("Customer Feedback Analyzer")
        self.resize(760, 680)

        title_label = QLabel("Customer Feedback Analyzer")
        title_label.setFont(QFont("Arial", 18, QFont.Bold))
        title_label.setAlignment(Qt.AlignCenter)

        subtitle_label = QLabel("Automatic feedback categorization using NLP (TF-IDF + Naive Bayes)")
        subtitle_label.setAlignment(Qt.AlignCenter)
        subtitle_label.setStyleSheet("color: gray;")

        # ---- Dataset status row ----
        self.dataset_status_label = QLabel("")
        self.dataset_status_label.setStyleSheet("color: #2a6cb0; font-style: italic;")
        self.dataset_status_label.setWordWrap(True)

        self.load_dataset_button = QPushButton("Load Dataset (CSV) && Retrain")
        self.load_dataset_button.clicked.connect(self.on_load_dataset_clicked)

        self.reset_dataset_button = QPushButton("Reset to Sample Data")
        self.reset_dataset_button.clicked.connect(self.on_reset_dataset_clicked)

        dataset_row_layout = QHBoxLayout()
        dataset_row_layout.addWidget(self.dataset_status_label, stretch=1)
        dataset_row_layout.addWidget(self.load_dataset_button)
        dataset_row_layout.addWidget(self.reset_dataset_button)

        divider = QFrame()
        divider.setFrameShape(QFrame.HLine)

        # ---- Feedback input area ----
        input_label = QLabel("Enter customer feedback:")
        input_label.setFont(QFont("Arial", 11, QFont.Bold))

        self.feedback_input = QTextEdit()
        self.feedback_input.setPlaceholderText(
            "e.g. The product arrived damaged and support never responded..."
        )
        self.feedback_input.setFixedHeight(100)

        self.classify_button = QPushButton("Classify Feedback")
        self.classify_button.setFont(QFont("Arial", 11, QFont.Bold))
        self.classify_button.setStyleSheet(
            "QPushButton { background-color: #2a6cb0; color: white; padding: 8px; border-radius: 6px; }"
            "QPushButton:hover { background-color: #1e5488; }"
        )
        self.classify_button.clicked.connect(self.on_classify_clicked)

        self.clear_button = QPushButton("Clear")
        self.clear_button.clicked.connect(self.on_clear_clicked)

        self.clear_history_button = QPushButton("Clear History")
        self.clear_history_button.clicked.connect(self.on_clear_history_clicked)

        button_row_layout = QHBoxLayout()
        button_row_layout.addWidget(self.classify_button)
        button_row_layout.addWidget(self.clear_button)
        button_row_layout.addStretch()
        button_row_layout.addWidget(self.clear_history_button)

        # ---- Result display ----
        self.result_label = QLabel("Predicted Category: --")
        self.result_label.setFont(QFont("Arial", 13, QFont.Bold))
        self.result_label.setAlignment(Qt.AlignCenter)
        self.result_label.setStyleSheet(
            "background-color: #eef4fb; padding: 12px; border-radius: 6px; color: #103a5f;"
        )

        # ---- History table ----
        history_label = QLabel("Classification History:")
        history_label.setFont(QFont("Arial", 11, QFont.Bold))

        self.history_table = QTableWidget(0, 3)
        self.history_table.setHorizontalHeaderLabels(["Feedback", "Predicted Category", "Confidence"])
        self.history_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.Stretch)
        self.history_table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeToContents)
        self.history_table.horizontalHeader().setSectionResizeMode(2, QHeaderView.ResizeToContents)
        self.history_table.setEditTriggers(QTableWidget.NoEditTriggers)

        # ---- Assemble main layout ----
        main_layout = QVBoxLayout()
        main_layout.addWidget(title_label)
        main_layout.addWidget(subtitle_label)
        main_layout.addLayout(dataset_row_layout)
        main_layout.addWidget(divider)
        main_layout.addWidget(input_label)
        main_layout.addWidget(self.feedback_input)
        main_layout.addLayout(button_row_layout)
        main_layout.addWidget(self.result_label)
        main_layout.addWidget(history_label)
        main_layout.addWidget(self.history_table)

        self.setLayout(main_layout)

    # ---------------------- Model training ----------------------
    def _train_on_sample_data(self):
        feedback_texts = [item[0] for item in SAMPLE_FEEDBACK]
        feedback_labels = [item[1] for item in SAMPLE_FEEDBACK]
        self.classifier.train(feedback_texts, feedback_labels)
        self._refresh_dataset_status("Built-in sample dataset")

    def _refresh_dataset_status(self, dataset_name):
        self.dataset_status_label.setText(
            f"Dataset: {dataset_name}  |  Trained on {self.classifier.trained_on_count} examples  |  "
            f"Categories: {len(self.classifier.categories)}  |  "
            f"Accuracy: {self.classifier.last_accuracy * 100:.1f}%"
        )

    # ---------------------- Event handlers ----------------------
    def on_classify_clicked(self):
        feedback_text = self.feedback_input.toPlainText().strip()

        if not feedback_text:
            QMessageBox.warning(self, "Empty Input", "Please enter some feedback text before classifying.")
            return

        try:
            predicted_category, confidence = self.classifier.predict_with_confidence(feedback_text)
        except Exception as error:
            QMessageBox.critical(self, "Classification Error", f"Could not classify feedback:\n{error}")
            return

        confidence_percent = f"{confidence * 100:.1f}%"
        self.result_label.setText(f"Predicted Category: {predicted_category}   (Confidence: {confidence_percent})")
        self._add_to_history(feedback_text, predicted_category, confidence_percent)

    def on_clear_clicked(self):
        self.feedback_input.clear()
        self.result_label.setText("Predicted Category: --")

    def on_clear_history_clicked(self):
        self.history_table.setRowCount(0)

    def on_load_dataset_clicked(self):
        file_path, _ = QFileDialog.getOpenFileName(
            self, "Select Feedback Dataset CSV", "", "CSV Files (*.csv)"
        )
        if not file_path:
            return

        try:
            feedback_texts, feedback_labels = load_dataset_from_csv(file_path)
            self.classifier.train(feedback_texts, feedback_labels)
        except Exception as error:
            QMessageBox.critical(self, "Dataset Error", f"Failed to load or train on dataset:\n{error}")
            return

        short_name = file_path.replace("\\", "/").split("/")[-1]
        self._refresh_dataset_status(short_name)
        QMessageBox.information(
            self, "Training Complete",
            f"Model retrained successfully on {len(feedback_texts)} feedback entries.\n"
            f"Categories: {', '.join(self.classifier.categories)}"
        )

    def on_reset_dataset_clicked(self):
        self._train_on_sample_data()
        QMessageBox.information(self, "Reset Complete", "Model has been reset to the built-in sample dataset.")

    def _add_to_history(self, feedback_text, predicted_category, confidence_percent):
        row_position = self.history_table.rowCount()
        self.history_table.insertRow(row_position)
        self.history_table.setItem(row_position, 0, QTableWidgetItem(feedback_text))
        self.history_table.setItem(row_position, 1, QTableWidgetItem(predicted_category))
        self.history_table.setItem(row_position, 2, QTableWidgetItem(confidence_percent))


# ==========================================================================
# 6. Application entry point
# ==========================================================================
def main():
    app = QApplication(sys.argv)
    window = FeedbackAnalyzerWindow()
    window.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
