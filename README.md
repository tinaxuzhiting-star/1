# VAE vs GM-VAE Comparison on Thyroid Dataset

本專案實現並比較了兩種變分自編碼器（Variational Autoencoder）模型在 Thyroid（甲狀腺）資料集上的性能表現：
- **VAE**: 標準的變分自編碼器
- **GM-VAE**: 使用高斯混合先驗的變分自編碼器

## 專案結構

```
.
├── models/                    # 模型定義
│   ├── __init__.py
│   ├── vae.py                # VAE 模型
│   └── gmvae.py              # GM-VAE 模型
├── data/                      # 資料載入模組
│   ├── __init__.py
│   └── thyroid_dataset.py    # Thyroid 資料集載入器
├── utils/                     # 工具函數
│   ├── __init__.py
│   ├── train_utils.py        # 訓練工具
│   └── evaluation.py         # 評估工具
├── results/                   # 實驗結果（執行後自動生成）
├── compare_models.py          # 主程式：模型比較腳本
├── requirements.txt           # Python 套件依賴
└── README.md                  # 本文件
```

## 安裝環境

### 1. 建立虛擬環境（建議）

```bash
python -m venv venv
source venv/bin/activate  # Linux/Mac
# 或
venv\Scripts\activate  # Windows
```

### 2. 安裝依賴套件

```bash
pip install -r requirements.txt
```

所需套件：
- PyTorch (>= 1.9.0)
- NumPy (>= 1.19.0)
- scikit-learn (>= 0.24.0)
- matplotlib (>= 3.3.0)
- pandas (>= 1.1.0)
- tqdm (>= 4.50.0)

## 使用方法

### 基本使用

執行以下命令進行 VAE 和 GM-VAE 的比較實驗：

```bash
python compare_models.py
```

這將使用預設參數進行訓練和評估，並將結果保存到 `./results/` 目錄。

### 自訂參數

您可以通過命令列參數自訂實驗設置：

```bash
python compare_models.py --epochs 100 --batch-size 256 --latent-dim 20 --hidden-dim 256
```

### 可用參數

#### 資料參數
- `--batch-size`: 訓練批次大小（預設: 128）
- `--test-size`: 測試集比例（預設: 0.2）

#### 模型參數
- `--hidden-dim`: 隱藏層維度（預設: 128）
- `--latent-dim`: 潛在空間維度（預設: 10）
- `--n-components`: GM-VAE 的高斯混合成分數量（預設: 10）

#### 訓練參數
- `--epochs`: 訓練輪數（預設: 50）
- `--lr`: 學習率（預設: 1e-3）
- `--beta`: KL 散度權重（預設: 1.0）

#### 其他參數
- `--seed`: 隨機種子（預設: 42）
- `--no-cuda`: 禁用 CUDA 訓練
- `--results-dir`: 結果保存目錄（預設: ./results）

### 範例

#### 範例 1: 快速測試（較少訓練輪數）
```bash
python compare_models.py --epochs 20 --batch-size 64
```

#### 範例 2: 深入實驗（較多訓練輪數和較大模型）
```bash
python compare_models.py --epochs 100 --hidden-dim 256 --latent-dim 20 --batch-size 128
```

#### 範例 3: 調整 GM-VAE 混合成分數量
```bash
python compare_models.py --n-components 5 --epochs 50
```

## 輸出結果

執行完成後，`results/` 目錄將包含：

1. **comparison_results.json**: JSON 格式的詳細比較結果
   - 包含兩個模型的所有評估指標
   - 實驗配置參數

2. **vae_model.pth**: 訓練好的 VAE 模型權重

3. **gmvae_model.pth**: 訓練好的 GM-VAE 模型權重

4. **vae_training_history.png**: VAE 訓練過程視覺化
   - 總損失曲線
   - 重建損失曲線
   - KL 散度曲線

5. **gmvae_training_history.png**: GM-VAE 訓練過程視覺化

6. **model_comparison.png**: 兩個模型的直接比較圖表

## 評估指標

專案會計算並比較以下指標：

1. **Total Loss**: 總損失（重建損失 + KL 散度）
2. **Reconstruction Loss**: 重建損失（MSE）
3. **KL Divergence**: KL 散度損失
4. **MSE**: 均方誤差
5. **MAE**: 平均絕對誤差
6. **Latent Statistics**: 潛在空間統計特性

## 模型說明

### VAE (Variational Autoencoder)
- 使用標準高斯分佈 N(0, I) 作為先驗
- 通過重參數化技巧學習潛在空間表示
- 適合捕捉資料的連續潛在結構

### GM-VAE (Gaussian Mixture VAE)
- 使用高斯混合模型作為先驗分佈
- 能夠學習多模態的潛在空間結構
- 更適合具有多個類別或群集的資料

## Thyroid 資料集

- 來源: UCI Machine Learning Repository
- 特徵數量: 21
- 樣本數量: 約 3,772 訓練樣本 + 3,428 測試樣本
- 任務: 甲狀腺疾病分類

如果無法下載資料集，程式會自動生成合成的類 Thyroid 資料用於演示。

## 常見問題

### Q: 沒有 GPU 怎麼辦？
A: 程式會自動檢測並使用 CPU 進行訓練。您可以使用 `--no-cuda` 參數強制使用 CPU。

### Q: 訓練時間太長？
A: 可以減少 `--epochs` 參數值，或增加 `--batch-size` 來加速訓練。

### Q: 想要更改資料集？
A: 可以修改 `data/thyroid_dataset.py` 中的資料載入邏輯來使用其他資料集。

## 授權

本專案採用 MIT 授權。

## 參考文獻

1. Kingma, D. P., & Welling, M. (2013). Auto-encoding variational bayes. arXiv preprint arXiv:1312.6114.
2. Dilokthanakul, N., et al. (2016). Deep unsupervised clustering with gaussian mixture variational autoencoders. arXiv preprint arXiv:1611.02648.

## 聯絡方式

如有問題或建議，歡迎開 Issue 討論。
