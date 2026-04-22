import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import numpy as np
from models.lstm_baseline import BaselineLSTM
from data_provider.dataset import ElectricLoadDataset

def main():
    # 配置
    SEQ_LEN = 5
    EPOCHS = 50
    BATCH_SIZE = 4
    
    # 模拟数据
    mock_load_data = [3500, 3950, 4600, 5100, 5900, 7100, 7850, 9200, 10500, 12100, 13800]
    
    # 数据加载
    dataset = ElectricLoadDataset(mock_load_data, seq_len=SEQ_LEN)
    dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False)
    
    # 模型与训练
    model = BaselineLSTM(input_size=1, hidden_size=16)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    
    print("🚀 开始训练...")
    for epoch in range(EPOCHS):
        for batch_x, batch_y in dataloader:
            optimizer.zero_grad()
            outputs = model(batch_x)
            loss = criterion(outputs, batch_y.view(-1, 1))
            loss.backward()
            optimizer.step()
            
    print("✅ 实验运行结束。请学生在 dataset.py 中注入 GM(1,1) 后对比效果。")

if __name__ == '__main__':
    main()
