# CLI Image Classifier

一个基于 Python + PyTorch 的命令行图片分类工具，支持输入本地图像并输出预测结果。

## 功能
- 输入本地图像路径
- 使用预训练 ResNet18 模型进行分类预测
- 输出 Top-K 分类结果
- 将结果记录到日志文件

## 项目结构

```bash
cli-image-classifier/
├── main.py
├── predictor.py
├── utils.py
├── config.yaml
├── requirements.txt
├── README.md
├── .gitignore
├── data/
├── logs/
└── outputs/
```
## 运行方式
```Bash
python main.py --image data/cat.png
```
