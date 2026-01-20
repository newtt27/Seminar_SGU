import torch
import torch.nn as nn
import torchtext.vocab as vocab_torch
from data import vocab

class RNNModel(nn.Module):
    def __init__(self, vocab_size, embedding_dim, hidden_dim, output_dim, pretrained=False):
        super().__init__()

        #Khởi tạo embedding layer (dùng GloVe nếu pretrained=True)
        if pretrained:
            glove = vocab_torch.GloVe(name='6B', dim=embedding_dim)
            self.embedding = nn.Embedding(vocab_size, embedding_dim)
            self.embedding.weight.data.copy_(glove.vectors[:vocab_size])
        else:
            self.embedding = nn.Embedding(vocab_size, embedding_dim)
        #Khởi tạo RNN layer
        self.rnn = nn.RNN(embedding_dim, hidden_dim, batch_first=True)

        #Khởi tạo tầng Dense để dự đoán 3 nhãn
        self.fc = nn.Linear(hidden_dim, output_dim)

    def forward(self, text):
        #Chuyển text thành embedding
        embedded = self.embedding(text)

        #Đưa qua khổi RNN để lấy hidden state cuối cùng
        output, hidden = self.rnn(embedded)

        #Đưa hidden state qua tầng Dense để dự đoán 3 nhãn
        hidden = hidden.squeeze(0)

        return self.fc(hidden) 

#Khởi tạo mô hình
vocab_size = len(vocab)  

model = RNNModel(vocab_size=vocab_size, embedding_dim=100, hidden_dim=100, output_dim=3, pretrained=True)