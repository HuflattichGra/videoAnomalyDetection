import numpy as np

def check_label_distribution(data_loader, dataset_name=""):
    all_labels = []
    for _, labels in data_loader:
        all_labels.extend(labels.numpy())  # 收集所有标签

    all_labels = np.array(all_labels).flatten()  # 展平成一维数组
    unique_labels, counts = np.unique(all_labels, return_counts=True)
    label_distribution = dict(zip(unique_labels, counts))

    print(f"{dataset_name} 标签分布:")
    for label, count in label_distribution.items():
        print(f"标签 {int(label)}: {count} 个样本")
    print()

# 在主程序中调用
if __name__ == "__main__":
    # 检查训练集标签分布
    check_label_distribution(train_loader, dataset_name="训练集")

    # 检查测试集标签分布
    check_label_distribution(test_loader, dataset_name="测试集")

    # 继续其他程序...
