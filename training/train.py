"""Train and evaluate on the local waimai_10k CSV."""

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
from importlib.metadata import version
import io
from pathlib import Path
import platform
from tempfile import TemporaryDirectory

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from backend.model import DEPENDENCIES, PREPROCESSING, ModelMetadata
from review_csv import prepare_text

SEED = 42
NEGATIVE_LABEL = 0
BINARY_THRESHOLD = 0.50
REGULARIZATIONS = (0.5, 1.0, 2.0)


def read_dataset(path: Path):
    data = path.read_bytes()
    stream = io.StringIO(data.decode("utf-8-sig"), newline="")
    reader = csv.DictReader(stream, strict=True)
    if not reader.fieldnames or not {"label", "review"}.issubset(reader.fieldnames):
        raise ValueError("训练数据须包含 label 和 review 字段。")

    labels_by_text = defaultdict(set)
    stats = Counter(raw=0, positive=0, negative=0, empty=0, long=0, duplicates=0, conflicts=0)
    for number, row in enumerate(reader, start=1):
        if None in row or any(value is None for value in row.values()):
            raise ValueError(f"训练数据第 {number} 条记录的字段数不正确。")
        if row["label"] not in {"0", "1"}:
            raise ValueError(f"训练数据第 {number} 条记录的标签须为 0 或 1。")
        label = int(row["label"])
        stats["raw"] += 1
        stats["positive" if label == 1 else "negative"] += 1
        text, error = prepare_text(row["review"])
        if error:
            stats["empty" if error == "EMPTY_TEXT" else "long"] += 1
            continue
        if label in labels_by_text[text]:
            stats["duplicates"] += 1
        labels_by_text[text].add(label)

    texts, labels = [], []
    for text, candidates in labels_by_text.items():
        if len(candidates) != 1:
            stats["conflicts"] += 1
            continue
        texts.append(text)
        labels.append(next(iter(candidates)))

    if min(Counter(labels).get(label, 0) for label in (0, 1)) < 10:
        raise ValueError("清洗后每类评论至少需要 10 条才能完成分层划分。")
    return texts, labels, stats, hashlib.sha256(data).hexdigest()


def make_pipeline(regularization: float) -> Pipeline:
    return Pipeline([
        ("tfidf", TfidfVectorizer(analyzer="char", ngram_range=(2, 4), min_df=2, sublinear_tf=True)),
        ("classifier", LogisticRegression(C=regularization, solver="liblinear", random_state=SEED, max_iter=1000)),
    ])


def scores(pipeline: Pipeline, texts: list[str]) -> np.ndarray:
    negative_index = list(pipeline.classes_).index(NEGATIVE_LABEL)
    return pipeline.predict_proba(texts)[:, negative_index]


def binary_labels(probabilities: np.ndarray) -> np.ndarray:
    return np.where(probabilities >= BINARY_THRESHOLD, NEGATIVE_LABEL, 1)


def split_dataset(texts, labels):
    train_x, holdout_x, train_y, holdout_y = train_test_split(
        texts, labels, test_size=0.20, stratify=labels, random_state=SEED,
    )
    validation_x, test_x, validation_y, test_y = train_test_split(
        holdout_x, holdout_y, test_size=0.50, stratify=holdout_y, random_state=SEED,
    )
    return train_x, train_y, validation_x, validation_y, test_x, test_y


def make_report(metadata, stats, splits, validation_results, best_c, probabilities, test_y):
    predicted = binary_labels(probabilities)
    macro_f1 = f1_score(test_y, predicted, average="macro")
    precision = precision_score(test_y, predicted, pos_label=NEGATIVE_LABEL, zero_division=0)
    recall = recall_score(test_y, predicted, pos_label=NEGATIVE_LABEL, zero_division=0)
    matrix = confusion_matrix(test_y, predicted, labels=[1, NEGATIVE_LABEL])
    lower, upper = metadata.lower_threshold, metadata.upper_threshold
    true_negative = np.asarray(test_y) == NEGATIVE_LABEL
    covered = int(np.count_nonzero(true_negative & (probabilities >= lower)))
    total_negative = int(np.count_nonzero(true_negative))
    needs_review = int(np.count_nonzero((probabilities >= lower) & (probabilities < upper)))
    coverage = covered / total_negative
    review_share = needs_review / len(test_y)

    split_rows = "\n".join(
        f"| {name} | {len(labels)} | {labels.count(1)} | {labels.count(0)} |"
        for name, labels in splits.items()
    )
    tuning_rows = "\n".join(f"| {c} | {f1:.4f} |" for c, f1 in validation_results)
    return f"""# 模型训练与评估

模型版本 `{metadata.model_version}`。使用 Python {platform.python_version()} 在 CPU 上训练，随机种子为 `{SEED}`。

## 数据和实验设置

使用 waimai_10k 原始 CSV，SHA-256 为 `{metadata.data_sha256}`。数据标签 `0` 表示负向，`1` 表示正向。
原始数据共 {stats['raw']:,} 条，其中正向 {stats['positive']:,} 条、负向 {stats['negative']:,} 条。
去除 {stats['empty']:,} 条空白评论和 {stats['long']:,} 条超长评论。同一文本内删除 {stats['duplicates']:,} 条同标签重复记录，并剔除 {stats['conflicts']:,} 个存在标签冲突的文本。
清洗后按 80% / 10% / 10% 分层划分，样本数以实际取整结果为准。

| 数据集 | 总数 | 正向 | 负向 |
| --- | ---: | ---: | ---: |
{split_rows}

字符级 TF-IDF 使用 2–4 字符 n-gram、`min_df=2` 和亚线性词频。TF-IDF 和逻辑回归仅在训练集拟合。
以验证集 `s ≥ {BINARY_THRESHOLD:.2f}` 的宏平均 F1 选择逻辑回归的 `C={best_c}`。
业务阈值采用首版约定的 `{lower:.2f}` 和 `{upper:.2f}`。

| C | 验证集宏平均 F1 |
| ---: | ---: |
{tuning_rows}

## 留出测试集二分类结果

按 `s ≥ {BINARY_THRESHOLD:.2f}` 计为负向。测试集共 {len(test_y):,} 条，含 {total_negative:,} 条负向和 {len(test_y) - total_negative:,} 条正向。

| 指标 | 测量值 |
| --- | ---: |
| 宏平均 F1 | {macro_f1:.4f} |
| 差评精确率 | {precision:.4%} |
| 差评召回率 | {recall:.4%} |

| 真实标签 / 预测标签 | 正向 | 负向 |
| --- | ---: | ---: |
| 正向 | {matrix[0, 0]} | {matrix[0, 1]} |
| 负向 | {matrix[1, 0]} | {matrix[1, 1]} |

## 留出测试集筛查结果

| 指标 | 计算口径 | 测量值 |
| --- | --- | ---: |
| 复核覆盖率 | `s ≥ {lower:.2f}` 的真实差评 / 全部真实差评 | {covered} / {total_negative}（{coverage:.2%}） |
| 待复核比例 | `{lower:.2f} ≤ s < {upper:.2f}` 的评论 / 全部测试评论 | {needs_review} / {len(test_y)}（{review_share:.2%}） |
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/waimai_10k.csv"))
    parser.add_argument("--output", type=Path, default=Path("artifacts"))
    parser.add_argument("--report", type=Path, default=Path("docs/模型评估.md"))
    parser.add_argument("--model-version", default="1.0.0")
    args = parser.parse_args()

    texts, labels, stats, data_hash = read_dataset(args.data)
    metadata = ModelMetadata(
        model_version=args.model_version, negative_label=NEGATIVE_LABEL, lower_threshold=0.35,
        upper_threshold=0.65, preprocessing=PREPROCESSING, data_sha256=data_hash, random_seed=SEED,
        dependencies={name: version(name) for name in DEPENDENCIES},
    )
    train_x, train_y, validation_x, validation_y, test_x, test_y = split_dataset(texts, labels)
    best_f1 = -1.0
    validation_results = []
    for c in REGULARIZATIONS:
        candidate = make_pipeline(c).fit(train_x, train_y)
        validation_predictions = binary_labels(scores(candidate, validation_x))
        f1 = f1_score(validation_y, validation_predictions, average="macro")
        validation_results.append((c, f1))
        print(f"C={c:g}  validation_macro_f1={f1:.4f}", flush=True)
        if f1 > best_f1:
            best_c, best_f1, pipeline = c, f1, candidate

    report = make_report(
        metadata, stats, {"训练集": train_y, "验证集": validation_y, "测试集": test_y},
        validation_results, best_c, scores(pipeline, test_x), test_y,
    )
    args.output.mkdir(parents=True, exist_ok=True)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output) as temporary:
        output = Path(temporary)
        joblib.dump(pipeline, output / "model.joblib", compress=3)
        (output / "model_metadata.json").write_text(metadata.model_dump_json(indent=2) + "\n", encoding="utf-8")
        for filename in ("model.joblib", "model_metadata.json"):
            (output / filename).replace(args.output / filename)
    args.report.write_text(report, encoding="utf-8")
    print(f"Model and metadata saved to {args.output}. Report saved to {args.report}.")


if __name__ == "__main__":
    main()
