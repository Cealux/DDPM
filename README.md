# SimpleDDPM - Denoising Diffusion Probabilistic Models

基于PyTorch实现的简易版DDPM扩散模型，用于学习扩散模型原理和MVTec异常检测数据集上的应用。

## 项目结构

```
DDPM/
├── auroc_results.png      # AUROC图
├── diffusion_test.py      # 主训练脚本
├── diffusion_utils.py     # 扩散引擎实现（前向加噪、反向去噪）
├── unet_utils.py          # UNet模型和数据集工具
├── generate_dummy.py      # 生成测试用假数据
├── cable/                 # MVTec Cable数据集
├── grid/                  # MVTec Grid数据集
└── dummy_data/            # 生成的测试数据
```

## 核心组件

### 1. DiffusionEngine (`diffusion_utils.py`)
- 实现DDPM的前向加噪过程 `q_sample`
- 实现反向去噪采样过程 `p_sample` 和 `sample`
- 使用线性beta schedule

### 2. UNet模型 (`unet_utils.py`)
- `UnetModel`: 基础UNet架构，带时间嵌入
- `CustomizableUnet`: 可配置层数的UNet
- `Time_Embedding`: 正弦位置编码的时间嵌入
- `MVTecDataset`: MVTec数据集加载器

### 3. 训练脚本 (`diffusion_test.py`)
- 配置超参数（beta范围、训练步数等）
- 训练循环和模型保存
- 损失可视化

## 安装依赖

```bash
pip install torch torchvision matplotlib numpy tqdm einops pillow
```

## 使用方法

### 训练模型
```bash
python diffusion_test.py
```

### 主要超参数
| 参数 | 默认值 | 说明 |
|------|--------|------|
| BATCH_SIZE | 8 | 批次大小 |
| EPOCHS | 500 | 训练轮数 |
| LEARNING_RATE | 2e-5 | 学习率 |
| BETA_START | 0.0001 | 噪声schedule起始值 |
| BETA_END | 0.02 | 噪声schedule结束值 |
| STEPS | 1000 | 扩散步数 |
| BASE_CHANNEL | 64 | UNet基础通道数 |

## 数据集

项目使用 [MVTec AD](https://www.mvtec.com/company/research/datasets/mvtec-ad) 数据集进行实验：
- **Cable**: 电缆缺陷检测
- **Grid**: 网格缺陷检测

## 参考资料

- [Denoising Diffusion Probabilistic Models](https://arxiv.org/abs/2006.11239) (Ho et al., 2020)
- [MVTec AD Dataset](https://www.mvtec.com/company/research/datasets/mvtec-ad)

## License

本项目仅用于学习目的。MVTec数据集遵循其原始许可证。
