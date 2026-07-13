import os
from PIL import Image
import torch
from torch.utils.data import Dataset
import numpy as np


class CustomDataset(Dataset):
    def __init__(self, image_dir, label_dir, transform=None):
        self.image_dir = image_dir
        self.label_dir = label_dir
        self.transform = transform
        self.image_labels = []

        # 假设标签类别固定，定义7类标签（0到6）
        self.num_classes = 7

        # 遍历文件夹，收集图片和对应标签
        for folder in os.listdir(image_dir):
            folder_path = os.path.join(image_dir, folder)
            if os.path.isdir(folder_path):
                label_file = os.path.join(label_dir, folder + '.txt')
                if os.path.exists(label_file):
                    for image_file in os.listdir(folder_path):
                        if image_file.endswith(('.jpg', '.png')):
                            image_path = os.path.join(folder_path, image_file)
                            self.image_labels.append((image_path, label_file))

    def __len__(self):
        return len(self.image_labels)

    def __getitem__(self, idx):
        image_path, label_file = self.image_labels[idx]
        image = Image.open(image_path)

        # 读取标签并转换为独热编码
        with open(label_file, 'r') as file:
            labels = [line.strip() for line in file.readlines() if line.strip()]

        # 将标签转换为独热编码
        one_hot_labels = self._labels_to_one_hot(labels)

        if self.transform:
            image = self.transform(image)

        return image, one_hot_labels

    def _labels_to_one_hot(self, labels):
        """将标签转换为独热编码"""
        # 初始化一个长度为7的全零向量
        one_hot = np.zeros(self.num_classes, dtype=np.float32)

        # 处理多个标签（以';'分隔）
        for label in labels:
            label_list = label.split(';')  # 以分号分隔标签

            for label in label_list:
                label = label.strip()  # 去除多余的空格
                if label.isdigit():  # 如果标签是数字类型（0到6）
                    index = int(label)  # 转换为整数
                    if 0 <= index < self.num_classes:
                        one_hot[index] = 1

        # 转换为tensor类型
        return torch.tensor(one_hot, dtype=torch.float32)
