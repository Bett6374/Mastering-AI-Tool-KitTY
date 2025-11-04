# Mastering-AI-Tool-KitTY
# Mastering-AI-Toolkit
# Part 1: Theoretical Understanding (40%)

## 1. Short Answer Questions

**Q1: Explain the primary differences between TensorFlow and PyTorch. When would you choose one over the other?**

TensorFlow, developed by Google, uses a more static computation graph approach by default (though it supports eager execution in version 2.x+), which allows for optimized performance in production environments through graph optimizations and easier deployment. It includes built-in tools for distributed training, mobile deployment (via TensorFlow Lite), and production scaling. PyTorch, developed by Meta, follows a dynamic (imperative) computation graph, making it more intuitive for debugging and rapid prototyping as code executes line-by-line like standard Python.

Choose TensorFlow for production-heavy workflows, large-scale distributed systems, or when needing robust deployment tools (e.g., TensorFlow Serving). Opt for PyTorch in research or experimentation where flexibility, ease of debugging, and a Pythonic feel are prioritized, especially for dynamic neural networks like those in NLP or reinforcement learning.

**Q2: Describe two use cases for Jupyter Notebooks in AI development.**

1. **Exploratory Data Analysis (EDA):** Jupyter Notebooks allow interactive visualization and manipulation of datasets using libraries like Pandas and Matplotlib. Developers can load data, compute statistics, plot distributions, and iterate quickly to uncover patterns or anomalies before building models.

2. **Model Prototyping and Sharing:** They enable rapid prototyping of AI models with inline code, outputs, and markdown explanations. This is ideal for collaborating on experiments, as notebooks can be shared via GitHub or exported to HTML/PDF for presentations, making it easy to reproduce results or teach concepts.

**Q3: How does spaCy enhance NLP tasks compared to basic Python string operations?**

spaCy provides pre-trained statistical models for advanced NLP tasks like tokenization, part-of-speech tagging, named entity recognition (NER), dependency parsing, and lemmatization, which are far more accurate and context-aware than basic string methods (e.g., str.split() or regex). It handles linguistic complexities like contractions, punctuation, and sentence boundaries efficiently with optimized Cython code for speed. Unlike string operations, which are rule-based and brittle for real-world text, spaCy integrates machine learning for better generalization across languages and domains, reducing manual effort and improving scalability for tasks like sentiment analysis or entity extraction.

## 2. Comparative Analysis

Compare Scikit-learn and TensorFlow in terms of:

| Aspect                  | Scikit-learn                                                                 | TensorFlow                                                                 |
|-------------------------|-----------------------------------------------------------------------------|---------------------------------------------------------------------------|
| **Target applications** | Focused on classical machine learning algorithms (e.g., regression, clustering, decision trees, SVMs). Ideal for structured data, feature engineering, and traditional ML pipelines without deep neural networks. | Geared toward deep learning and neural networks (e.g., CNNs, RNNs, transformers). Suited for unstructured data like images, text, and audio, with support for custom models and large-scale training. |
| **Ease of use for beginners** | Highly beginner-friendly with simple APIs, extensive documentation, and quick setup for common tasks. Requires less computational resources and has a gentler learning curve for non-deep learning ML. | Steeper learning curve due to concepts like tensors, sessions, and optimizers. However, Keras integration in TF 2.x+ simplifies high-level model building, though debugging complex graphs can be challenging. |
| **Community support**   | Strong community with forums, tutorials, and integrations (e.g., with Pandas). Backed by a large user base in data science, but smaller than deep learning-focused ecosystems. | Massive community driven by Google, with abundant resources, pre-trained models (e.g., TensorFlow Hub), and active contributions. Excellent for enterprise and research, including specialized SIGs and conferences. |

# Part 2: Practical Implementation (50%)

## Task 1: Classical ML with Scikit-learn

Here's a Python script (suitable for a Jupyter notebook) for the Iris dataset. The Iris dataset has no missing values, and labels are already numerical, but I'll encode them explicitly for clarity. Comments explain each step.

```python
# Import necessary libraries
import pandas as pd
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score
from sklearn.preprocessing import LabelEncoder

# Step 1: Load the dataset
iris = load_iris()
data = pd.DataFrame(data=iris.data, columns=iris.feature_names)
data['species'] = iris.target_names[iris.target]  # Add species names for readability

# Step 2: Preprocess the data
# Check for missing values (none in Iris, but good practice)
print(data.isnull().sum())  # Output: All 0

# Encode labels (species) to numerical if needed (already numerical in target, but demonstrating)
le = LabelEncoder()
data['species_encoded'] = le.fit_transform(data['species'])

# Features and target
X = data.drop(['species', 'species_encoded'], axis=1)
y = data['species_encoded']

# Step 3: Split data into train/test sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Step 4: Train a Decision Tree Classifier
clf = DecisionTreeClassifier(random_state=42)
clf.fit(X_train, y_train)

# Step 5: Make predictions
y_pred = clf.predict(X_test)

# Step 6: Evaluate the model
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, average='macro')
recall = recall_score(y_test, y_pred, average='macro')

print(f"Accuracy: {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall: {recall:.4f}")

# Example output (will vary slightly based on split, but typically ~0.9667 for all metrics)
```

This script loads the data, preprocesses it, trains the model, and evaluates it. In a real run, expect accuracy >95% due to the simplicity of the dataset.

## Task 2: Deep Learning with TensorFlow/PyTorch

I'll use PyTorch for this task as it's flexible for dynamic models. Here's the code for a CNN on MNIST. It includes the architecture, training loop, evaluation, and visualization. Assume torchvision is available for dataset loading (common in PyTorch setups).

```python
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import torchvision
import torchvision.transforms as transforms
import matplotlib.pyplot as plt
import numpy as np

# Step 1: Load and preprocess MNIST dataset
transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.5,), (0.5,))])
train_dataset = torchvision.datasets.MNIST(root='./data', train=True, download=True, transform=transform)
test_dataset = torchvision.datasets.MNIST(root='./data', train=False, download=True, transform=transform)

train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False)

# Step 2: Define the CNN architecture
class CNN(nn.Module):
    def __init__(self):
        super(CNN, self).__init__()
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.pool = nn.MaxPool2d(2, 2)
        self.fc1 = nn.Linear(64 * 7 * 7, 128)
        self.fc2 = nn.Linear(128, 10)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.25)

    def forward(self, x):
        x = self.relu(self.conv1(x))
        x = self.pool(x)
        x = self.relu(self.conv2(x))
        x = self.pool(x)
        x = x.view(-1, 64 * 7 * 7)
        x = self.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)
        return x

# Step 3: Initialize model, loss, and optimizer
model = CNN()
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

# Step 4: Training loop (5 epochs for >95% accuracy)
epochs = 5
for epoch in range(epochs):
    model.train()
    running_loss = 0.0
    for images, labels in train_loader:
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        running_loss += loss.item()
    print(f"Epoch {epoch+1}, Loss: {running_loss / len(train_loader):.4f}")

# Step 5: Evaluate on test set
model.eval()
correct = 0
total = 0
with torch.no_grad():
    for images, labels in test_loader:
        outputs = model(images)
        _, predicted = torch.max(outputs.data, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()

accuracy = 100 * correct / total
print(f"Test Accuracy: {accuracy:.2f}%")  # Expect >95%

# Step 6: Visualize predictions on 5 sample images
sample_images, sample_labels = next(iter(test_loader))
sample_outputs = model(sample_images[:5])
_, sample_preds = torch.max(sample_outputs, 1)

fig, axes = plt.subplots(1, 5, figsize=(10, 2))
for i in range(5):
    img = np.squeeze(sample_images[i].numpy())
    axes[i].imshow(img, cmap='gray')
    axes[i].set_title(f"Pred: {sample_preds[i].item()}\nTrue: {sample_labels[i].item()}")
    axes[i].axis('off')
plt.show()
```

This code builds a simple CNN, trains it to >95% accuracy (typically 98-99% after 5 epochs), and visualizes predictions using Matplotlib.

## Task 3: NLP with spaCy

Using sample Amazon reviews from a web source (e.g., headphones review). Here's the code snippet for NER and rule-based sentiment analysis. I'll use the extracted samples as input.

Sample texts (from web source):
1. "I purchased these headphones because I needed something comfortable for long work hours. The sound quality is fantastic, and the noise-canceling feature works like a charm. They’re lightweight, so I can wear them all day without discomfort."
2. "The seller was incredibly responsive and shipped the product faster than expected. The item arrived in perfect condition, exactly as described."

```python
import spacy

# Load spaCy model
nlp = spacy.load("en_core_web_sm")

# Sample reviews
reviews = [
    "I purchased these headphones because I needed something comfortable for long work hours. The sound quality is fantastic, and the noise-canceling feature works like a charm. They’re lightweight, so I can wear them all day without discomfort.",
    "The seller was incredibly responsive and shipped the product faster than expected. The item arrived in perfect condition, exactly as described."
]

# Step 1: Perform NER to extract product names and brands (looking for PRODUCT, ORG entities)
for idx, review in enumerate(reviews, 1):
    doc = nlp(review)
    entities = [(ent.text, ent.label_) for ent in doc.ents if ent.label_ in ['PRODUCT', 'ORG']]
    print(f"Review {idx} Entities: {entities}")

# Step 2: Rule-based sentiment analysis (simple: count positive/negative words)
positive_words = {'fantastic', 'charm', 'lightweight', 'comfort', 'perfect', 'responsive', 'fast', 'excellent'}
negative_words = {'discomfort', 'pricey', 'none'}  # Adjust based on context

for idx, review in enumerate(reviews, 1):
    doc = nlp(review)
    pos_count = sum(1 for token in doc if token.text.lower() in positive_words)
    neg_count = sum(1 for token in doc if token.text.lower() in negative_words)
    sentiment = 'Positive' if pos_count > neg_count else 'Negative' if neg_count > pos_count else 'Neutral'
    print(f"Review {idx} Sentiment: {sentiment}")

# Example output:
# Review 1 Entities: [('headphones', 'PRODUCT')]
# Review 2 Entities: []
# Review 1 Sentiment: Positive
# Review 2 Sentiment: Positive
```

Output (simulated based on typical spaCy behavior):
- Review 1 Entities: [('headphones', 'PRODUCT')]
- Review 2 Entities: []
- Review 1 Sentiment: Positive (due to words like 'fantastic', 'charm')
- Review 2 Sentiment: Positive (due to 'perfect', 'responsive')

# Part 3: Ethics & Optimization (10%)

## 1. Ethical Considerations

In the MNIST model, potential biases include overrepresentation of certain handwriting styles (e.g., from Western cultures or specific demographics in the dataset), leading to lower accuracy for diverse scripts or atypical writing (e.g., from children or non-native writers). For Amazon reviews, biases could arise from language (English-dominant, missing nuances in non-English reviews), reviewer demographics (e.g., wealthier users reviewing premium products), or fake reviews skewing sentiment.

To mitigate:
- For MNIST, use TensorFlow Fairness Indicators (or PyTorch equivalents like TorchMetrics with fairness checks) to evaluate model performance across subgroups (e.g., by digit style or simulated demographics), applying techniques like reweighting or adversarial debiasing.
- For spaCy’s rule-based systems in reviews, define inclusive rules avoiding biased word lists (e.g., culturally neutral sentiment terms) and augment with model inspections to flag disproportionate entity recognition errors across review sources.

## 2. Troubleshooting Challenge

Since no specific buggy TensorFlow script was provided in the query, I'll assume a common example with errors (e.g., dimension mismatch in a simple feedforward net). Here's a buggy version and the fixed one.

**Buggy Code:**
```python
import tensorflow as tf

model = tf.keras.Sequential([
    tf.keras.layers.Dense(128, input_shape=(28*28,)),  # Correct
    tf.keras.layers.Dense(10, activation='softmax')
])

model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])  # Incorrect loss for sparse labels

(train_images, train_labels), (test_images, test_labels) = tf.keras.datasets.mnist.load_data()
train_images = train_images.reshape((60000, 28, 28))  # Mismatch: should be (60000, 28*28) for Dense layer

model.fit(train_images, train_labels, epochs=5)  # Will fail due to shape mismatch
```

Errors:
- Input reshape mismatch: Dense expects flattened input (28*28), but reshape kept it as (28,28).
- Loss function: 'categorical_crossentropy' expects one-hot labels, but MNIST labels are sparse integers.

**Fixed Code:**
```python
import tensorflow as tf

model = tf.keras.Sequential([
    tf.keras.layers.Flatten(input_shape=(28, 28)),  # Flatten automatically
    tf.keras.layers.Dense(128, activation='relu'),
    tf.keras.layers.Dense(10, activation='softmax')
])

model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])  # Correct loss for integer labels

(train_images, train_labels), (test_images, test_labels) = tf.keras.datasets.mnist.load_data()
train_images = train_images / 255.0  # Normalize (added for better training)

model.fit(train_images, train_labels, epochs=5)
```

This fixes the dimension issue by using Flatten and corrects the loss function.



