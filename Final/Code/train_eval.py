from data import train_loader, test_loader, vocab
from model import RNNModel
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import accuracy_score, f1_score
import json

def train_and_evaluate(model, train_loader, test_loader, epochs=10, lr=0.01):
    #Khởi tạo loss function và optimizer SGD (không dùng Adam)
    #[Sinh viên bổ sung: dùng CrossEntropyLoss và optim.SGD]
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(model.parameters(), lr=lr)

    #Vòng lặp huấn luyện
    for epoch in range(epochs):
        model.train()
        for texts, labels in train_loader:
            #Bổ sung forward, loss, backward, update bằng trọng số SGD
            optimizer.zero_grad()
            outputs = model(texts)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            #In ra loss mỗi epoch
            print (f"Epoch {epoch+1}/{epochs}, Loss: {loss.item()}")
    

    #Đánh giá mô hình
    model.eval()
    all_preds, all_labels = [], []
    with torch.no_grad():
        for texts, labels in test_loader:
            #Bổ sung forward và lưu preds và labels
            output = model(texts)
            preds = torch.argmax(output, dim=1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    #Tính toán độ chính xác và F1-score
    acc = accuracy_score(all_labels, all_preds)
    f1 = f1_score(all_labels, all_preds, average='macro')
    return acc, f1

#Thử nghiệm Pretrained vs Scratch
results = {}
for pretrained in [True, False]:
    model = RNNModel(vocab_size=len(vocab), embedding_dim=100, hidden_dim=100, output_dim=3, pretrained=pretrained)
    key = f"RNN_Pretrained={pretrained}"
    acc, f1 = train_and_evaluate(model, train_loader, test_loader)
    results[key] = {"Accuracy": acc, "F1-score": f1}
    print(f"{key} - Accuracy: {acc}, F1-score: {f1}")
with open("result.json","w") as f:
    json.dump(results, f, indent=4)
