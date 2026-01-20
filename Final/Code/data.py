import pandas as pd
import torch 
from torch.utils.data import Dataset, DataLoader
from nltk.tokenize import word_tokenize
import nltk
from sklearn.model_selection import train_test_split
from collections import Counter


#Đọc dữ liệu từ file csv
data = pd.read_csv('../Generate_Data/sentiment_data.csv').dropna()
text = data['text'].tolist()
labels = data['label'].map({'Positive': 0, 'Negative': 1, 'Neutral': 2}).tolist()


#Tokenize và xây dựng từ điển
tokenize_texts = [word_tokenize(t.lower()) for t in text]
all_words = [w for txt in tokenize_texts for w in txt]
most_common = Counter(all_words).most_common(4998)
vocab = {'<PAD>': 0, '<UNK>': 1}
for i, (w, _) in enumerate(most_common, 2):
     vocab[w] = i
vocab_size = len(vocab)


def to_indices(tokens, max_len):
     idxs = [vocab.get(t, 1) for t in tokens][:max_len]
     return idxs + [0] * (max_len - len(idxs))

max_len_text = 50
text_indices = [to_indices(t, max_len_text) for t in tokenize_texts]


#Dataset và DataLoader
class SentimentDataset(Dataset):
    def __init__(self, texts, labels):
          self.texts = torch.tensor(texts)
          self.labels = torch.tensor(labels)
    def __len__(self):
          return len(self.labels)
    def __getitem__(self, idx):
            return self.texts[idx], self.labels[idx]    
    
train_texts, test_texts, train_labels, test_labels = train_test_split(text_indices, labels, test_size=0.2, random_state=42)
train_dataset = SentimentDataset(train_texts, train_labels)
test_dataset = SentimentDataset(test_texts, test_labels)
train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)


#Lưu kết quả vào file json
import json

# Prepare data to be saved
data_to_save = {
    "vocab_size": vocab_size,
    "vocab": vocab,
    "max_len_text": max_len_text,
    "train_texts": train_texts,
    "test_texts": test_texts,
    "train_labels": train_labels,
    "test_labels": test_labels,
}

# Save the data to a JSON file
with open('data.json', 'w') as json_file:
    json.dump(data_to_save, json_file, indent=4)
    
print("Data has been saved to 'data.json'")
