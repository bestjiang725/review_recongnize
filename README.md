# 基于机器学习的中文外卖差评筛查系统

外卖店主或运营人员上传已有评论，按模型评分筛查重点记录，查看原文后确认差评并下载处理清单。系统面向本地单店使用，也可单独预测一条评论。

## 启动

在项目根目录使用 Python 3.11 创建虚拟环境。以下命令适用于 Windows PowerShell。

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

模型默认从 `artifacts/` 读取。已准备好模型时，在两个终端分别运行以下命令。模型缺失时，先按下文生成模型。

```powershell
.\.venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8000 --no-access-log
```

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py --server.address 127.0.0.1 --server.port 8501
```

- 网页入口 [外卖差评筛查](http://127.0.0.1:8501)
- 模型就绪检查 [Health](http://127.0.0.1:8000/api/v1/health)
- 接口调试 [OpenAPI](http://127.0.0.1:8000/docs)

Streamlit 默认调用 `http://127.0.0.1:8000/api/v1`，可通过 `REVIEW_API_BASE` 指定其他基础地址。启动后可用 [样例 CSV](samples/reviews.csv) 验证上传、筛选、复核和下载。

## 系统设计

```mermaid
flowchart LR
    CSV["waimai_10k.csv"] --> Train["离线训练与测试集评估"]
    Train --> Model["分类 Pipeline 与模型元数据"]
    Browser["浏览器"] <--> Page["Streamlit 页面与会话"]
    Page <-->|HTTP JSON / multipart| API["FastAPI 预测接口"]
    Model --> API
    Page --> Export["UTF-8 BOM 差评清单"]
```

- `training/train.py` 用分层训练集拟合字符级 TF-IDF 与逻辑回归，并根据验证集宏平均 F1 选择 C。留出测试集用于报告二分类指标与筛查指标。
- `backend/main.py` 提供就绪检查、单条预测和批量预测。`backend/model.py` 在服务启动时校验并加载模型，从 `classes_` 中定位差评类别。差评评分小于 0.35 显示正向，大于等于 0.65 显示疑似差评，中间区间显示待复核。
- `review_csv.py` 统一前端表头预览与后端 CSV 解析规则。批量预测原样返回评论文本，使用去除首尾空白后的文本做推理。空白和超长评论保留序号并标为无效。
- `app.py` 将当前批次和 `row_number → human_label` 保存于 Streamlit 会话中。成功导入新文件时清空旧批次的复核，导入失败时旧批次仍可操作。复核标签独立于模型状态。
- `review_export.py` 按原记录顺序导出全批次中人工确认的差评。导出保留原始分数，对可能被电子表格当作公式的文本加纯文本前缀。

## 训练数据与模型

使用 [SophonPlus/ChineseNlpCorpus 发布的 waimai_10k](https://github.com/SophonPlus/ChineseNlpCorpus/blob/master/datasets/waimai_10k/waimai_10k.csv)。数据说明中 `label=0` 为负向，`label=1` 为正向。上游说明原始语料的具体作者及来源不详，查阅的上游页面未发现明确的数据许可。项目的评估使用本地获取的语料，原始数据目录已列入 Git 忽略规则。对外使用时请依据原语料权利人的授权。 [上游数据说明](https://github.com/SophonPlus/ChineseNlpCorpus/blob/master/datasets/waimai_10k/intro.ipynb)

下载原始文件后保存为 `data/waimai_10k.csv`。也可以从 GitHub API 获取同一文件。

```powershell
New-Item -ItemType Directory -Force data | Out-Null
$datasetBlob = Invoke-RestMethod 'https://api.github.com/repos/SophonPlus/ChineseNlpCorpus/contents/datasets/waimai_10k/waimai_10k.csv'
$datasetPath = Join-Path (Get-Location) 'data/waimai_10k.csv'
[IO.File]::WriteAllBytes($datasetPath, [Convert]::FromBase64String($datasetBlob.content))
.\.venv\Scripts\python.exe -m training.train --data data/waimai_10k.csv
```

脚本生成 `artifacts/model.joblib`、`artifacts/model_metadata.json` 和 [模型评估](docs/模型评估.md)。仅加载本项目训练流程生成的可信模型文件。重新发布不同配置时可传入 `--model-version`。

## 验收

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

网页验收可先用样例确认两条差评，再把其中一条改为正向。筛选为其他状态时下载清单，仍会得到全批次中剩余的已确认差评。随后撤销最后一条差评的复核，下载按钮会禁用。

原始规格见 [需求文档](需求文档.md)、[技术栈要求文档](技术栈要求文档.md) 和 [接口文档](接口文档.md)。
