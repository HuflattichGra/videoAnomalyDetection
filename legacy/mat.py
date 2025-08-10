import scipy.io
import numpy as np
# 打印详细的 .mat 文件结构
def inspect_mat_file_deep(mat_file):
    mat_data = scipy.io.loadmat(mat_file, squeeze_me=True, struct_as_record=False)
    
    print("Exploring detailed structure of .mat file:")
    for key, value in mat_data.items():
        if not key.startswith('__'):
            print(f"Key: {key}")
            print(f"Type: {type(value)}")
            if isinstance(value, np.ndarray):
                print(f"Shape: {value.shape}")
                # 打印第一个元素的类型和内容示例（如果是复杂的嵌套结构）
                print(f"First element type: {type(value[0])}")
                if hasattr(value[0], '__dict__'):
                    print("Attributes of the first element:")
                    print(value[0].__dict__)
                print("-" * 40)

# 使用示例
mat_file = 'D:/stevens/595/ground_truth_demo/testing_label_mask/1_label.mat'
inspect_mat_file_deep(mat_file)
