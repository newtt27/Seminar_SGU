import numpy as np
import matplotlib.pyplot as plt

# Hàm kích hoạt và đạo hàm
def relu(x):
    return np.maximum(0, x)

def sigmoid(x):
    return 1 / (1 + np.exp(-x))

def relu_derivative(x):
    return np.where(x > 0, 1.0, 0.0)  # Trả về float, tránh lỗi AttributeError

# Danh sách lưu Loss trung bình qua các epoch
avg_losses = []

# Khởi tạo tham số
params = {
    'w11': 0.3, 'w12': 0.2, 'b1': -0.1,
    'w21': -0.5, 'b2': 0.1,
    'w31': 0.7, 'b3': -0.2
}

# Dữ liệu huấn luyện (4 mẫu)
data = [
    {'x1': 0.0, 'x2': 1.0, 'y': 1},
    {'x1': 1.0, 'x2': 0.0, 'y': 0},
    {'x1': 1.0, 'x2': 1.0, 'y': 1},
    {'x1': 0.0, 'x2': 0.0, 'y': 0}
]

# Tốc độ học
eta = 0.15

# Tính Loss cho Epoch 0 (trước khi huấn luyện)
total_loss = 0
print("\n=== Epoch 0 (Trước khi huấn luyện) ===")

for i, sample in enumerate(data):
    # Lan truyền xuôi
    x1, x2, y = sample['x1'], sample['x2'], sample['y']
    
    # Lớp ẩn 1
    z1 = params['w11'] * x1 + params['w12'] * x2 + params['b1']
    h1 = relu(z1)
    
    # Lớp ẩn 2
    z2 = params['w21'] * h1 + params['b2']
    h2 = relu(z2)
    
    # Lớp đầu ra
    z3 = params['w31'] * h2 + params['b3']
    y_pred = sigmoid(z3)
    
    # Tính loss
    loss = - (y * np.log10(y_pred) + (1 - y) * np.log10(1 - y_pred))
    total_loss += loss
    
    # In thông tin
    print(f"\nMẫu {i + 1}:")
    print(f"y_pred = {y_pred:.3f}, Loss = {loss:.3f}")
    print(f"h1 = {h1:.3f}, h2 = {h2:.3f}")

# Tính và lưu Loss trung bình cho Epoch 0
avg_loss = total_loss / len(data)
avg_losses.append(avg_loss)
print(f"\nLoss trung bình Epoch 0: {avg_loss:.3f}")

# Huấn luyện qua 2 epoch 1 và 2
for epoch in range(2):
    total_loss = 0
    print(f"\n=== Epoch {epoch + 1} ===")
    
    for i, sample in enumerate(data):
        # Lan truyền xuôi
        x1, x2, y = sample['x1'], sample['x2'], sample['y']
        
        # Lớp ẩn 1
        z1 = params['w11'] * x1 + params['w12'] * x2 + params['b1']
        h1 = relu(z1)
        
        # Lớp ẩn 2
        z2 = params['w21'] * h1 + params['b2']
        h2 = relu(z2)
        
        # Lớp đầu ra
        z3 = params['w31'] * h2 + params['b3']
        y_pred = sigmoid(z3)
        
        # Tính loss
        loss = - (y * np.log10(y_pred) + (1 - y) * np.log10(1 - y_pred))
        total_loss += loss
        
        # In thông tin trước khi cập nhật
        print(f"\nMẫu {i + 1}:")
        print(f"y_pred = {y_pred:.3f}, Loss = {loss:.3f}")
        print(f"h1 = {h1:.3f}, h2 = {h2:.3f}")

        # Lan truyền ngược
        dL_dz3 = y_pred - y
        dL_dw31 = dL_dz3 * h2
        dL_db3 = dL_dz3

        dL_dh2 = dL_dz3 * params['w31']
        dL_dz2 = dL_dh2 * relu_derivative(z2)
        dL_dw21 = dL_dz2 * h1
        dL_db2 = dL_dz2

        dL_dh1 = dL_dz2 * params['w21']
        dL_dz1 = dL_dh1 * relu_derivative(z1)
        dL_dw11 = dL_dz1 * x1
        dL_dw12 = dL_dz1 * x2
        dL_db1 = dL_dz1
        
        # Cập nhật tham số
        params['w31'] -= eta * dL_dw31
        params['b3'] -= eta * dL_db3
        params['w21'] -= eta * dL_dw21
        params['b2'] -= eta * dL_db2
        params['w11'] -= eta * dL_dw11
        params['w12'] -= eta * dL_dw12
        params['b1'] -= eta * dL_db1
        
        # In thông tin sau khi cập nhật
        print("Tham số sau cập nhật:")
        params_rounded = {k: float(round(v, 3)) for k, v in params.items()}
        print(params_rounded)
    
    # Tính loss trung bình và lưu vào danh sách
    avg_loss = total_loss / len(data)
    avg_losses.append(avg_loss)
    print(f"\nLoss trung bình Epoch {epoch + 1}: {avg_loss:.3f}")

# Vẽ biểu đồ Loss trung bình qua các epoch (bao gồm Epoch 0)
plt.plot(range(0, 3), avg_losses, marker='o', linestyle='-', color='b')
plt.title('Loss Trung Bình Qua Các Epoch')
plt.xlabel('Epoch')
plt.ylabel('Loss Trung Bình (ln)')
plt.grid(True)
plt.xticks(range(0, 3))  # Hiển thị epoch 0, 1, 2
plt.show()