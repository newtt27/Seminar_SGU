import numpy as np
import matplotlib.pyplot as plt

# Dữ liệu giả lập với y = 2X
X = np.array([1, 2, 3], dtype=np.float32)  # Input
y = np.array([5,7,9], dtype=np.float32) # Output (y = 2X)

# Khởi tạo tham số mô hình
# w = np.random.randn()  # Trọng số ban đầu
# b = np.random.randn()  # Bias ban đầu

w = 0.5
b = 0

learning_rate = 0.1
epochs = 100

# Lưu lịch sử mất mát
loss_history = []

# Thuật toán Gradient Descent
for epoch in range(epochs):
    # Dự đoán giá trị đầu ra
    y_pred = w * X + b  
    
    # Tính toán hàm mất mát (MSE)
    loss = np.mean((y_pred - y) ** 2)
    loss_history.append(loss)
    
    # Tính toán gradient của w và b (KHÔNG có hệ số 2)
    dw = (1 / len(X)) * np.sum((y_pred - y) * X)
    db = (1 / len(X)) * np.sum(y_pred - y)
    
    # Cập nhật tham số
    w -= learning_rate * dw
    b -= learning_rate * db
    
    # In thông tin mỗi 10 epoch
    if epoch % 10 == 0:
        print(f"Epoch {epoch}: Loss = {loss:.4f}, w = {w:.4f}, b = {b:.4f}")

# Vẽ biểu đồ hàm mất mát
plt.plot(loss_history)
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Gradient Descent Optimization (No Factor 2)")
plt.show()

print(f"Final parameters: w = {w:.4f}, b = {b:.4f}")
