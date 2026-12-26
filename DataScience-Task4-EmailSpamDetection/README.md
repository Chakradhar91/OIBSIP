# Task 4 - Email Spam Detection with Machine Learning

**Intern:** Kallagunta Chakradhar Reddy

**Track:** Data Science

## Objective
Build an NLP classifier that separates spam messages from legitimate (ham) messages.

## Dataset
SMS Spam Collection (UCI Machine Learning Repository, via Kaggle: uciml/sms-spam-collection-dataset): 5,572 messages. After removing 403 duplicates, 5,169 messages were used: 4,516 ham (87.37%) and 653 spam (12.63%).

## Approach
1. Data cleaning: kept the label and message columns, checked nulls (none), removed duplicates.
2. Class distribution: counts, percentages and a chart (imbalanced data).
3. Text preprocessing: lowercase, punctuation removal, stopword removal, stemming.
4. TF-IDF vectorisation (unigrams and bigrams, 5,000 features).
5. Stratified 80/20 train/test split.
6. Models: Multinomial Naive Bayes and Logistic Regression.
7. Evaluation: accuracy, precision, recall, F1, confusion matrices and 5-fold stratified cross-validation.
8. Bonus: most frequent words in ham vs spam messages (bar charts).

## Results

| Model | Accuracy | Precision (spam) | Recall (spam) | F1 (spam) | CV F1 | CV Recall |
|---|---|---|---|---|---|---|
| Multinomial Naive Bayes | 0.9691 | 0.9901 | 0.7634 | 0.8621 | 0.863 | 0.761 |
| **Logistic Regression** | **0.9739** | 0.9000 | **0.8931** | **0.8966** | **0.895** | **0.913** |

**Best model:** Logistic Regression, with the best recall and F1. It caught 117 of 131 spam messages in the test set.

## Key Insights
- Recall matters most for spam detection: a missed spam message reaches the inbox. Naive Bayes missed 31 spam messages; Logistic Regression missed 14.
- Naive Bayes is more careful with precision (1 false positive vs 13), which is better if losing a real message is the bigger problem.
- Spam is dominated by words like call, free, txt, mobile, claim, prize and reply.

## Limitations
Only 5,169 unique SMS messages, so results may not carry over to other kinds of email.

## Demo
LinkedIn demo video: https://lnkd.in/p/d7b2ZY2u

## How to Run
```bash
pip install -r requirements.txt
jupyter notebook spam_detection.ipynb
```
The dataset file `spam.csv` is included in this folder.