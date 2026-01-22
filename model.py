import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.feature_extraction.text import CountVectorizer
import matplotlib.pyplot as plt
import seaborn as sns


data=pd.read_csv('synthetic_text_data.csv')
print(data)

X=data['text']
y=data['label']

X_train, X_test, y_train, y_test=train_test_split(X, y, test_size=0.2, random_state=42)

vec=CountVectorizer()
X_train_vectorized = vec.fit_transform(X_train)
X_test_vectorized=vec.transform(X_test)

model=MultinomialNB()
model.fit(X_train_vectorized, y_train)

y_pred=model.predict(X_test_vectorized)
accuracy = accuracy_score(y_test, y_pred)
conf_matrix = confusion_matrix(y_test, y_pred)

print(f'Accuracy: {accuracy *100}%')

class_labels = np.unique(y_test)

plt.figure(figsize=(8, 6))
sns.heatmap(conf_matrix, annot=True, fmt='d', cmap='Blues', xticklabels=class_labels, yticklabels=class_labels)
plt.title('Confusion Matrix Heatmap')
plt.xlabel('Predicted Label')
plt.ylabel('True Label')
plt.show()

user_inp='New movie was rolled out and it was perfect for GenZ'
user_inp_vec=vec.transform([user_inp])
predicted_label=model.predict(user_inp_vec)
print(f"the input is from '{predicted_label[0]}' category")