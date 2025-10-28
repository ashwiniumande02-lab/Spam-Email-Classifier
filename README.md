Project Title: Spam Email Classifier
Goal:

The main objective of this project is to build an intelligent machine learning model that automatically detects whether an email is Spam (Unwanted) or Ham (Legitimate).

By analyzing the content of messages, the system helps reduce the number of spam emails received by users, improving email security and user experience.

⚙️ Technologies Used:

Programming Language: Python

Libraries: Scikit-learn, Pandas, NumPy

NLP Techniques: TF-IDF (Term Frequency–Inverse Document Frequency)

Algorithm: Multinomial Naive Bayes

Environment: Jupyter Notebook / Google Colab

📋 Project Workflow:

Data Collection:
Used the open-source SMS Spam Collection Dataset containing labeled text messages (Spam or Ham).

Data Preprocessing:

Removed unnecessary columns.

Converted text labels (ham, spam) into numerical format.

Cleaned text and handled missing data.

Feature Extraction:

Used TF-IDF Vectorizer to transform text messages into numerical feature vectors.

Removed common stopwords to improve accuracy.

Model Training:

Trained a Multinomial Naive Bayes classifier on the TF-IDF features.

Split dataset into training (80%) and testing (20%) data.

Model Evaluation:

Evaluated performance using accuracy, confusion matrix, and classification report.

Achieved ~97% accuracy on test data.

Prediction:

Tested model on custom email samples to classify messages as Spam 🚨 or Not Spam ✅.

📊 Results:

Accuracy: 96–98%

Algorithm Used: Multinomial Naive Bayes

Feature Extraction: TF-IDF

Dataset Size: ~5,500 email messages

💡 Key Skills Demonstrated:

Text preprocessing and Natural Language Processing (NLP)

Feature extraction using TF-IDF

Applying supervised machine learning algorithms

Model evaluation and optimization

Python scripting and Scikit-learn usage

🧩 Future Enhancements:

Deploy model as a web application using Flask or Streamlit

Integrate deep learning (LSTM/BERT) for advanced text understanding

Include real-time email scanning capability

1. The data
   # Load libraries and helper functions
import tools

   # Load the data
df = tools.load_data()

Let's have a look at a few rows from the dataset.
***Note:*** *label* is 0 for *non-spam* and 1 for *spam*.

df.sample(3)

Now, let's check the number of samples per class in the data.
tools.plot_class_frequency(df)

2. Text preprocessing
Good text preprocessing is an essential part of every NLP project!

Our goal here is to build a model that distinguishes non-spam from spam. The idea here is to "clean" and "standardize" raw text before feeding it to our machine learning model. We need to keep as many "informative" words as possible, while discarding the "uniformative" ones. Removing unnecessary content, i.e. the "noise", from our texts will help to improve the accuracy of our models.

Take a few minutes to look at the raw text. What do you think should be removed from the text?

Below are a few pointers:

HTML tags
URLs
E-mail addresses
Punctuation marks, digits (e.g. 2002, 1.1, ...)
Multiple whitespace
Case conversion (e.g. Dog vs dog, ...)
English STOPWORDS (e.g. a, is, my, i, all, and, by...)
...
The clean_corpus function below takes care of all of that!

df = tools.clean_corpus(df)
print('Data cleaned')
tools.show_clean_text(df)

3. Data Exploration :: What makes spam distinct?
2.1 Frequent words
Which words distinguish spam from non-spam? Can we identify the words in a text that are the most informative about its topic?

Let's find the most frequent words in spam and non-spam.

tools.plot_most_common_words(df=df, N=30)

**Frequent "spammish" words**: 

* click
* money
* business
* free
* email
* ...

**Frequent "non-spammish" words**:
* list
* linux
* message
* wrote
* users
* spam
* said
* file
* good
* ...

### 2.2 What about "spammish" signatures?

* Do spams contain more HTML tags? 
* Does non-spam contain more URLs and E-mail adresses? 
* Are spams mails longer than non-spam? 
* ...

Let's find out!

features = tools.get_features(df=df)

## 3. Feature engineering :: Extracting features from text

Computers don't understand natural language. So, how do we represent text?

One of the simplest but effective and commonly used models to represent text for machine learning is the ***Bag of Words*** model ([online documentation](https://en.wikipedia.org/wiki/Bag-of-words_model)). When using this model, we discard most of the structure of the input text (word order, chapters, paragraphs, sentences and formating) and only count how often each word appears in each text. Discarding the structure and counting only word occurencies leads to the mental image of representing text as a "bag".  

**Example:** Let our toy corpus contain four documents.

$ corpus = ['I\;enjoy\;paragliding.',  $  
$\hspace{2cm}'I\;like\;NLP.',$  
$\hspace{2cm}'I\;like\;deep\;learning.',$  
$\hspace{2cm}'O\;Captain!\;my\;Captain!']$ 

tools.show_bag_of_words_vector()

Bag of Words has converted all documents into numeric vectors. Each column represents a word from the corpus and each row one of the four documents. The value in each cell represents the number of times that word appears in a specific document. For example, the fourth document has the word `captain` occuring twice and the words `my` and `O` occuring once.

## 4. Build a spam detector

In the previous section, we saw how to perform text preprocessing and feature extraction from text. We are now ready to build our machine learning model for detecting spams. We will use a Logistic Regression classifier ([online documentation](https://en.wikipedia.org/wiki/Logistic_regression)).

First, we need to split the data into two sets: the `train` set and the `test` set. We will then use the train set to `fit` our model. The test set will be used to `evaluate` the performance of our model. 

### 4.1 Spam classification

# Train/test splitting
df_train, df_test = tools.train_test_split_(df)

# Fit model on the train data
model = tools.fit_model(df_train)

# Print predictions on test set
tools.plot_confusion_matrix(df_test,model);

**Confusion matrices**  

Confusion matrices are a nice way of evaluating the performance of models for classification models. Rows correspond to the true classes and the columns to the predicted classes. Entries on the main diagonal of the confusion matrix correspond to correct predictions while the other cells tell us how many mistakes made our model ([online documentation]((https://en.wikipedia.org/wiki/Confusion_matrix))).

* The first row represents non-spam mails: 1'187 were correctly classified as 'non-spam', while 29 (~2,3%) were misclassified as 'spam'.
* The second row represents spam mails: 437 were correctly classified as 'spam', while 13 (~2,8%) were misclassified as 'non-spam'.

Our model did quite well!

### 4.2 What did our model learn from the data?

Our logistic regression model has learned which words are the most indicative of non-spam and which words are the most indicative of spam. The positive coefficients on the right correspond to words that, according to the model, are indicative of spam. The negative coefficients on the left correspond to words that, according to the model, are indicative of non-spam.

tools.visualize_coefficients(model, n_top_features=30)

According to the model, words such as "date", "wrote", "yahoo", "said", "linux", "author", ... are strong indicators of non-spam.  

Words such as "click", "credit", "remove", "free", "offer", "money" ... indicate spam. 

### 4.3 Error analysis :: Where does our model fail?

We will now analyze the misclassified mails in order to get some insights on where the model failed to make correct predictions. The *error_analysis* function below will show us the top features responsible for the model making a decision of prediction whether the mail is spam or non-spam.

tools.error_analysis(df_test,model,doc_nbr=16)

## Coding 
# =============================
# STEP 1: Import Libraries
# =============================
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import pickle
python
Copy code
# =============================
# STEP 2: Load Dataset
# =============================

# You can download the dataset from:
# https://www.kaggle.com/datasets/uciml/sms-spam-collection-dataset
# and upload it in your Colab session or keep in your working directory.

data = pd.read_csv("spam.csv", encoding='latin-1')

# Keep only relevant columns
data = data[['v1', 'v2']]
data.columns = ['label', 'message']

print("✅ Dataset Loaded Successfully!")
print(data.head())
print("\nDataset shape:", data.shape)
python
Copy code
# =============================
# STEP 3: Data Preprocessing
# =============================

# Convert labels to numeric form
data['label_num'] = data['label'].map({'ham': 0, 'spam': 1})

# Check for missing values
print("\nMissing values per column:\n", data.isnull().sum())

# Distribution of spam vs ham
print("\nLabel distribution:\n", data['label'].value_counts())
python
Copy code
# =============================
# STEP 4: Split Data into Train & Test
# =============================

X = data['message']
y = data['label_num']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("Training samples:", X_train.shape[0])
print("Testing samples:", X_test.shape[0])
python
Copy code
# =============================
# STEP 5: Text Vectorization (TF-IDF)
# =============================

vectorizer = TfidfVectorizer(stop_words='english', max_df=0.7)
X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)

print("TF-IDF Feature Shape:", X_train_tfidf.shape)
python
Copy code
# =============================
# STEP 6: Train the Model (Naive Bayes)
# =============================

model = MultinomialNB()
model.fit(X_train_tfidf, y_train)

print("✅ Model Training Completed!")
python
Copy code
# =============================
# STEP 7: Evaluate the Model
# =============================

y_pred = model.predict(X_test_tfidf)

print("\n🎯 Accuracy:", accuracy_score(y_test, y_pred))
print("\n📊 Confusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("\n📋 Classification Report:\n", classification_report(y_test, y_pred))
python
Copy code
# =============================
# STEP 8: Test with Custom Messages
# =============================

sample_messages = [
    "Congratulations! You have won a $1000 Walmart gift card. Click here to claim now!",
    "Hey, are we still meeting for lunch tomorrow?",
    "URGENT! Your account has been suspended. Verify immediately.",
    "Hi Mom, can you send me the recipe again?"
]

sample_tfidf = vectorizer.transform(sample_messages)
predictions = model.predict(sample_tfidf)

for msg, pred in zip(sample_messages, predictions):
    label = "SPAM 🚨" if pred == 1 else "NOT SPAM ✅"
    print(f"\nMessage: {msg}\nPrediction: {label}")
python
Copy code
# =============================
# STEP 9 (Optional): Save Model & Vectorizer
# =============================

with open("spam_classifier_model.pkl", "wb") as f:
    pickle.dump(model, f)
with open("tfidf_vectorizer.pkl", "wb") as f:
    pickle.dump(vectorizer, f)

print("💾 Model and vectorizer saved successfully!")
