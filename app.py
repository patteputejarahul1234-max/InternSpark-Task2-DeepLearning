import pandas as pd
import torch
import torch.nn as nn
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# Load dataset
data = pd.read_csv("dataset/sentiment_dataset.csv")

# Features and labels
texts = data["text"]
labels = data["sentiment"]

# Convert text to numerical features
vectorizer = CountVectorizer(max_features=100)
X = vectorizer.fit_transform(texts).toarray()

# Convert to tensors
X = torch.tensor(X, dtype=torch.float32)
y = torch.tensor(labels.values, dtype=torch.float32).view(-1, 1)

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Neural Network
class SentimentModel(nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.fc1 = nn.Linear(input_size, 16)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(16, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        x = self.fc1(x)
        x = self.relu(x)
        x = self.fc2(x)
        return self.sigmoid(x)

model = SentimentModel(X.shape[1])

criterion = nn.BCELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

# Training
epochs = 50

for epoch in range(epochs):
    optimizer.zero_grad()

    outputs = model(X_train)

    loss = criterion(outputs, y_train)

    loss.backward()
    optimizer.step()

# Evaluation
with torch.no_grad():
    predictions = model(X_test)
    predictions = (predictions > 0.5).float()

accuracy = accuracy_score(
    y_test.numpy(),
    predictions.numpy()
)

print("\nDeep Learning Model Accuracy:", accuracy)

# Custom Prediction
sample_text = ["I really love this product"]

sample_vector = vectorizer.transform(sample_text).toarray()

sample_tensor = torch.tensor(
    sample_vector,
    dtype=torch.float32
)

with torch.no_grad():
    result = model(sample_tensor)

prediction = "Positive" if result.item() > 0.5 else "Negative"

print("Prediction:", prediction)

# Save model
torch.save(model.state_dict(), "sentiment_model.pth")

print("\nModel saved successfully!")