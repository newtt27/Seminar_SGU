# MẠNG NEURON:
# - INPUT: 1
# - LAYER: 1
# - Số Neuron/Layer: 1
# - Hàm kích hoạt: 0
# - Dữ liệu: Tuyến tính

import numpy as np

class SingleNeuron:
    #y_pred = y_predict = y^
    #Khởi tạo w và n <=> update w và b
    def __init__(self, w_init = 0.5, b_init = 0.0):
        self.w = w_init
        self.b = b_init
    
    #Tính y_pred <=> z <=> a
    def forward(self, x):
        return self.w*x + self.b
    

    #Trainning
    def train(self, x_train, y_train, learning_rate=0.1, epochs=5):
        #x_train, y_train là data đầu vào
        #Epochs số để giới hạn vòng lặp
        for epoch in range(epochs):
            total_error = 0
            for x,y in zip(x_train, y_train):
                y_pred = self.forward(x) #Tính y_pred

                error = y_pred - y
                dw = error * x
                db = error
                self.w -= learning_rate * dw 
                self.b -=  learning_rate * db
                total_error += error ** 2 
            loss = total_error / len(y_train)
            if(epoch+1) % 1 == 0:
                    print(f"Epoch {epoch+1}/{epochs}, Loss:{loss:.4f}")
            
    
    def predict(self, x):
         return self.forward(x)
    

#Dữ liệu huấn luyện
x_train = np.array([1,2,3])
y_train = np.array([5,7,9])

#Tạo và huấn luyện Neuron
neuron = SingleNeuron()
neuron.train(x_train, y_train)

#Dự đoán
print(f"Trọng số cuối cùng: w={neuron.w: .4f}")
print(f"Bias cuối cùng: b = {neuron.b: .4f}")

#Dùng hàm predict để dự đoán x=4.5
x_test = 4.5
y_pred = neuron.predict(x_test)
print(f"Dự đoán với x = {x_test}: y = {y_pred:.4f}")
