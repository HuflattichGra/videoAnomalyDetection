# import os
# import tensorflow as tf
#
# # 检查 TensorFlow 是否支持 GPU
# print("Is built with CUDA support:", tf.test.is_built_with_cuda())
# print("Is built with GPU support:", tf.test.is_built_with_gpu_support())
# print("Available GPUs:", tf.config.list_physical_devices('GPU'))
#
# # 检查环境变量中指定的 CUDA 路径
# cuda_path = os.environ.get("CUDA_PATH")
# print("CUDA_PATH environment variable:", cuda_path)
#
# # 确认 cuDNN 和 CUDA 的动态库是否被加载
# cuda_dll = os.path.join(cuda_path, "bin", "cudart64_112.dll") if cuda_path else "Not found"
# cudnn_dll = os.path.join(cuda_path, "bin", "cudnn64_8.dll") if cuda_path else "Not found"
# print("Expected CUDA DLL path:", cuda_dll)
# print("Expected cuDNN DLL path:", cudnn_dll)
import numpy as np
import tensorflow as tf

print("NumPy version:", np.__version__)
print("TensorFlow version:", tf.__version__)
print("Is built with CUDA support:", tf.test.is_built_with_cuda())
print("Available GPUs:", tf.config.list_physical_devices('GPU'))
import tensorflow as tf
import time

# 创建一个简单的模型
model = tf.keras.Sequential([
    tf.keras.layers.Dense(64, activation='relu'),
    tf.keras.layers.Dense(1)
])

# 模拟数据
x = tf.random.normal([10000, 100])
y = tf.random.normal([10000, 1])

# 编译模型
model.compile(optimizer='adam', loss='mse')

# 测试训练速度
start_time = time.time()
model.fit(x, y, epochs=10, batch_size=256, verbose=2)
end_time = time.time()

print(f"Training time: {end_time - start_time:.2f} seconds")
