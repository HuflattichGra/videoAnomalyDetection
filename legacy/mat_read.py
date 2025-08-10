import scipy.io
import matplotlib.pyplot as plt
import numpy as np
import cv2

# 加载并详细检查 volLabel 数据
def explore_vol_label_content(mat_file):
    mat_data = scipy.io.loadmat(mat_file, squeeze_me=True)
    
    # 尝试直接访问 volLabel
    vol_label = None
    for key in mat_data:
        if key == 'volLabel':
            vol_label = mat_data[key]
            break
    
    if vol_label is not None:
        print("volLabel shape:", vol_label.shape)
        
        # 查看 volLabel 中的第一个元素
        first_item = vol_label[0]
        print("First item's type:", type(first_item))
        
        # 打印第一个元素的形状和部分内容
        if isinstance(first_item, np.ndarray):
            print("First item's shape:", first_item.shape)
            print("First few rows of the first item:", first_item[:5])

            # 可视化第一个元素（如果是图像数据）
            plt.imshow(first_item, cmap='gray', vmin=0, vmax=255)
            plt.title("Visualizing First Item in volLabel")
            plt.show()

            # 检查数据范围
            check_value_range(first_item)
    else:
        print("volLabel not found in the .mat file.")

# 检查数据的最小值、最大值和唯一值
def check_value_range(first_item):
    print("Min value:", np.min(first_item))
    print("Max value:", np.max(first_item))
    print("Unique values:", np.unique(first_item))

# 验证 .mat 文件数据是否与视频帧数匹配
def get_video_frame_count(video_path):
    cap = cv2.VideoCapture(video_path)
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    return frame_count

def check_mat_vs_video(mat_file, video_path):
    # 加载 .mat 文件
    mat_data = scipy.io.loadmat(mat_file, squeeze_me=True)
    
    vol_label = None
    for key in mat_data:
        if key == 'volLabel':
            vol_label = mat_data[key]
            break

    if vol_label is not None:
        # 打印 .mat 文件中的数据数量
        mat_data_count = len(vol_label)
        print("Number of entries in volLabel:", mat_data_count)

        # 获取视频帧数
        video_frame_count = get_video_frame_count(video_path)
        print("Number of frames in the video:", video_frame_count)

        # 对比数量
        if mat_data_count == video_frame_count:
            print("The .mat file entries match the video frame count. They may be related.")
        else:
            print("The .mat file entries do NOT match the video frame count. They may not be directly related.")
    else:
        print("volLabel not found in the .mat file.")

# 使用示例
mat_file = 'D:/stevens/595/Avenue Dataset/testing_vol/vol01.mat'
video_path = 'D:/stevens/595/Avenue Dataset/testing_videos/01.avi'  # 请替换为你的视频路径

explore_vol_label_content(mat_file)

# 检查 .mat 文件与视频的匹配性
check_mat_vs_video(mat_file, video_path)