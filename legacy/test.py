import torch
import torch.nn as nn
from torchvision import models

print(torch.cuda.is_available())
print(torch.cuda.device_count())
print(torch.cuda.current_device())  # 应该返回 0
print(torch.cuda.get_device_name(0))  # 应该显示你的 NVIDIA GPU 名称
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

# 检查 CUDA 是否可用
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

# 打印当前分配和缓存的内存量
print("Allocated memory:", torch.cuda.memory_allocated(device=device) / (1024 ** 2), "MB")
print("Reserved memory:", torch.cuda.memory_reserved(device=device) / (1024 ** 2), "MB")


# 检查 GPU 是否可用
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

# 定义一个简单的模型并移动到 GPU
model = models.resnet18().to(device)

# 创建一个假数据并移动到 GPU
dummy_input = torch.randn(8, 3, 224, 224).to(device)  # Batch size 8, 3 channels, 224x224 image
dummy_target = torch.randint(0, 1000, (8,)).to(device)  # For 1000 classes (e.g., ImageNet)

# 定义损失和优化器
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters())

# 前向传播
output = model(dummy_input)
loss = criterion(output, dummy_target)

# 反向传播
optimizer.zero_grad()
loss.backward()
optimizer.step()

# 打印 GPU 内存分配
print("Allocated memory:", torch.cuda.memory_allocated(device=device) / (1024 ** 2), "MB")
print("Reserved memory:", torch.cuda.memory_reserved(device=device) / (1024 ** 2), "MB")
