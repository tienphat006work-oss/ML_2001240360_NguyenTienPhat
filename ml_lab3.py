# -*- coding: utf-8 -*-
"""ML_Lab3.py

Tuần 3: Phân lớp Naïve Bayes & Decision Tree
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import fetch_20newsgroups, load_iris, load_digits
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.naive_bayes import MultinomialNB, BernoulliNB, GaussianNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
)

# Hỗ trợ chạy cả trong môi trường Python thuần (.py) lẫn Jupyter/Colab
try:
    display  # type: ignore
except NameError:
    display = print


# ==========================================================
# BÀI 1: Thực nghiệm Naïve Bayes (Multinomial vs Bernoulli)
# ==========================================================
print("=== BÀI 1: NAÏVE BAYES (MULTINOMIAL VS BERNOULLI) ===")

categories = ['alt.atheism', 'soc.religion.christian', 'comp.graphics', 'sci.med']
newsgroups = fetch_20newsgroups(subset='all', categories=categories, remove=('headers', 'footers', 'quotes'))

X, y = newsgroups.data, newsgroups.target

vectorizer = TfidfVectorizer(max_features=5000)
X_tfidf = vectorizer.fit_transform(X)

split_ratios = [0.1, 0.2, 0.3]
results = []

for test_size in split_ratios:
    X_train, X_test, y_train, y_test = train_test_split(X_tfidf, y, test_size=test_size, random_state=42)

    mnb = MultinomialNB()
    mnb.fit(X_train, y_train)
    mnb_pred = mnb.predict(X_test)
    mnb_acc = accuracy_score(y_test, mnb_pred)

    bnb = BernoulliNB()
    bnb.fit(X_train, y_train)
    bnb_pred = bnb.predict(X_test)
    bnb_acc = accuracy_score(y_test, bnb_pred)

    results.append({
        'Test Size': test_size,
        'Train Size': 1 - test_size,
        'Multinomial NB Accuracy': mnb_acc,
        'Bernoulli NB Accuracy': bnb_acc
    })

df_results = pd.DataFrame(results)
display(df_results)


# ==========================================================
# BÀI 2: Phân loại email spam với Naïve Bayes
# ==========================================================
print("\n=== BÀI 2: PHÂN LOẠI EMAIL SPAM VỚI NAÏVE BAYES ===")

data = {
    'text': [
        'Free entry in 2 a weekly competition to win FA Cup final tickets 21st May.',
        'Hi, are you free to go for a movie tonight?',
        'U RGENT! Your mobile number has been awarded with a £2000 prize!',
        'Hey, can you send me the lecture notes from yesterday?',
        'WINNER!! As a valued network customer you have been selected to receivea £900 prize reward.',
        'Could you please call me back when you are free?',
        'Had your mobile 11 months or more? U R entitled to Update to the latest colour camera mobile for Free.',
        'Do you want to grab some lunch later?',
        'PRIVATE! Your 2004 Account Statement shows 800 un-claimed points.',
        "Let's meet at the library to finish our group project."
    ],
    'label': ['spam', 'ham', 'spam', 'ham', 'spam', 'ham', 'spam', 'ham', 'spam', 'ham']
}

df_spam = pd.DataFrame(data)
display(df_spam)

X_train, X_test, y_train, y_test = train_test_split(df_spam['text'], df_spam['label'], test_size=0.3, random_state=42)

vectorizer_spam = TfidfVectorizer(stop_words='english')
X_train_tfidf = vectorizer_spam.fit_transform(X_train)
X_test_tfidf = vectorizer_spam.transform(X_test)

spam_detector = MultinomialNB()
spam_detector.fit(X_train_tfidf, y_train)

y_pred = spam_detector.predict(X_test_tfidf)
print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred, zero_division=0))


# ==========================================================
# BÀI 3: Phân loại dữ liệu về bệnh tiểu đường với Naive Bayes
# ==========================================================
print("\n=== BÀI 3: PHÂN LOẠI BỆNH TIỂU ĐƯỜNG VỚI GAUSSIAN NB ===")

url_diabetes = "https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.data.csv"
column_names = ['Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI', 'DiabetesPedigreeFunction', 'Age', 'Outcome']
df_diabetes = pd.read_csv(url_diabetes, names=column_names)

X_diabetes = df_diabetes.drop('Outcome', axis=1)
y_diabetes = df_diabetes['Outcome']

X_train, X_test, y_train, y_test = train_test_split(X_diabetes, y_diabetes, test_size=0.2, random_state=42)

gnb = GaussianNB()
gnb.fit(X_train, y_train)

y_pred = gnb.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)

print(f"Accuracy:  {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall:    {recall:.4f}")
print(f"F1-score:  {f1:.4f}")
print("\nBáo cáo chi tiết:\n", classification_report(y_test, y_pred))


# ==========================================================
# BÀI 4: Thực nghiệm Decision Tree với các cách chia dữ liệu khác nhau
# ==========================================================
print("\n=== BÀI 4: DECISION TREE VỚI CÁC TỈ LỆ CHIA DỮ LIỆU ===")

iris = load_iris()
X_iris, y_iris = iris.data, iris.target

split_ratios = [0.1, 0.2, 0.3, 0.4]
dt_results = []

for test_size in split_ratios:
    X_train, X_test, y_train, y_test = train_test_split(
        X_iris, y_iris, test_size=test_size, random_state=42
    )

    dt_classifier = DecisionTreeClassifier(random_state=42)
    dt_classifier.fit(X_train, y_train)

    y_pred = dt_classifier.predict(X_test)
    acc = accuracy_score(y_test, y_pred)

    dt_results.append({
        'Test Size (Tỉ lệ kiểm tra)': test_size,
        'Train Size (Tỉ lệ huấn luyện)': round(1 - test_size, 1),
        'Decision Tree Accuracy': f"{acc * 100:.2f}%"
    })

df_dt_results = pd.DataFrame(dt_results)
display(df_dt_results)


# ==========================================================
# III. BÀI TẬP VỀ NHÀ
# Bài 1. Phân loại dữ liệu người dùng ngân hàng (Bank Marketing)
# ==========================================================
print("\n=== BTVN BÀI 1: PHÂN LOẠI DỮ LIỆU NGÂN HÀNG ===")

url_bank = "https://raw.githubusercontent.com/selva86/datasets/master/bank-full.csv"
df_bank = pd.read_csv(url_bank, sep=';')

print("Thông tin tập dữ liệu:")
display(df_bank.head())

cat_cols = df_bank.select_dtypes(include=['object']).columns
le = LabelEncoder()
for col in cat_cols:
    df_bank[col] = le.fit_transform(df_bank[col])

X_bank = df_bank.drop('y', axis=1)
y_bank = df_bank['y']

X_train, X_test, y_train, y_test = train_test_split(X_bank, y_bank, test_size=0.2, random_state=42)

gnb_bank = GaussianNB()
gnb_bank.fit(X_train, y_train)
y_pred_gnb = gnb_bank.predict(X_test)
acc_gnb = accuracy_score(y_test, y_pred_gnb)

dt_bank = DecisionTreeClassifier(random_state=42, max_depth=5)
dt_bank.fit(X_train, y_train)
y_pred_dt = dt_bank.predict(X_test)
acc_dt = accuracy_score(y_test, y_pred_dt)

print("\n--- KẾT QUẢ SO SÁNH ĐỘ CHÍNH XÁC ---")
print(f"Độ chính xác mô hình Naïve Bayes: {acc_gnb * 100:.2f}%")
print(f"Độ chính xác mô hình Decision Tree: {acc_dt * 100:.2f}%")


# ==========================================================
# Bài 2. Phân loại dữ liệu chữ số với Naive Bayes và Decision Tree
# ==========================================================
print("\n=== BTVN BÀI 2: PHÂN LOẠI CHỮ SỐ DIGITS VỚI NB VÀ DECISION TREE ===")

digits = load_digits()
X_digits, y_digits = digits.data, digits.target

scaler = StandardScaler()
X_digits_scaled = scaler.fit_transform(X_digits)

X_train, X_test, y_train, y_test = train_test_split(
    X_digits_scaled, y_digits, test_size=0.2, random_state=42
)

gnb_digits = GaussianNB()
gnb_digits.fit(X_train, y_train)
y_pred_gnb = gnb_digits.predict(X_test)
acc_gnb = accuracy_score(y_test, y_pred_gnb)

dt_digits = DecisionTreeClassifier(random_state=42)
dt_digits.fit(X_train, y_train)
y_pred_dt = dt_digits.predict(X_test)
acc_dt = accuracy_score(y_test, y_pred_dt)

print(f"Độ chính xác Gaussian NB: {acc_gnb * 100:.2f}%")
print(f"Độ chính xác Decision Tree: {acc_dt * 100:.2f}%")

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

cm_gnb = confusion_matrix(y_test, y_pred_gnb)
sns.heatmap(cm_gnb, annot=True, fmt='d', cmap='Blues', ax=axes[0])
axes[0].set_title('Confusion Matrix - Gaussian Naive Bayes')
axes[0].set_xlabel('Predicted Label')
axes[0].set_ylabel('True Label')

cm_dt = confusion_matrix(y_test, y_pred_dt)
sns.heatmap(cm_dt, annot=True, fmt='d', cmap='Greens', ax=axes[1])
axes[1].set_title('Confusion Matrix - Decision Tree')
axes[1].set_xlabel('Predicted Label')
axes[1].set_ylabel('True Label')

plt.tight_layout()
plt.show()
