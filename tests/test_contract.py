import csv
import io
from types import SimpleNamespace

from fastapi.testclient import TestClient
import numpy as np
import pytest

from backend.main import create_app
from backend.model import ReviewModel
from review_csv import MAX_FILE_BYTES, preview_columns
from review_export import EXPORT_FIELDS, export_confirmed


SCORES = {"低于下界": 0.3499, "下界": 0.35, "低于上界": 0.6499, "上界": 0.65}


class FixedPipeline:
    classes_ = np.array([1, 0])

    def predict_proba(self, texts):
        scores = np.array([SCORES.get(text, 0.72) for text in texts])
        return np.column_stack((1 - scores, scores))


@pytest.fixture
def client():
    pipeline = FixedPipeline()
    metadata = SimpleNamespace(model_version="test", lower_threshold=0.35, upper_threshold=0.65)
    model = ReviewModel(pipeline, metadata, negative_index=list(pipeline.classes_).index(0))
    with TestClient(create_app(model=model)) as test_client:
        yield test_client


def upload(client, data, column=None, filename="reviews.CSV"):
    if isinstance(data, str):
        data = data.encode("utf-8")
    fields = {} if column is None else {"text_column": column}
    return client.post("/api/v1/batch-predictions", files={"file": (filename, data, "text/csv")}, data=fields)


@pytest.mark.parametrize(("text", "status"), [
    ("低于下界", "positive"), ("下界", "review"),
    ("低于上界", "review"), ("上界", "suspected_negative"),
])
def test_single_uses_original_score_and_trims(client, text, status):
    response = client.post("/api/v1/predictions", json={"text": f" \n{text}　"})
    assert response.status_code == 200
    assert response.json() == {"model_status": status, "negative_score": SCORES[text], "model_version": "test"}


@pytest.mark.parametrize("payload", [
    {}, {"text": 123}, {"text": " 　 "}, {"text": "🍱" * 2001},
])
def test_single_invalid_request(client, payload):
    response = client.post("/api/v1/predictions", json=payload)
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "INVALID_REQUEST"


def test_single_accepts_2000_unicode_characters(client):
    response = client.post("/api/v1/predictions", json={"text": " " + "🍱" * 2000 + "　"})
    assert response.status_code == 200


def test_batch_bom_and_original_order(client):
    csv_data = ('\r\n编号, 评论 \r\n'
                'A,"  下界  "\r\n'
                '\r\n'
                'B,"中文, ""逗号""\r\n还有换行"\r\n'
                'C,""\r\n'
                f'D,{"长" * 2001}\r\n'
                'E,低于下界').encode("utf-8-sig")
    assert preview_columns("reviews.CSV", csv_data) == ["编号", " 评论 "]
    response = upload(client, csv_data, column=" 评论 ")
    assert response.status_code == 200
    result = response.json()
    assert result["counts"] == {"positive": 1, "review": 1, "suspected_negative": 1, "invalid": 2}
    assert result["total_rows"] == 5
    items = result["items"]
    assert [item["row_number"] for item in items] == [1, 2, 3, 4, 5]
    assert items[0]["text"] == "  下界  "
    assert items[1]["text"] == '中文, "逗号"\r\n还有换行'
    assert items[2]["error_code"] == "EMPTY_TEXT"
    assert items[3]["error_code"] == "TEXT_TOO_LONG"
    assert items[3]["negative_score"] is None


def test_all_invalid_and_large_csv_field(client):
    response = upload(client, f'review\n""\n{"a" * 150000}\n')
    assert response.status_code == 200
    assert response.json()["counts"] == {"positive": 0, "review": 0, "suspected_negative": 0, "invalid": 2}


def test_inclusive_file_and_row_limits(client):
    data = b"review,other\n" + b"x,x\n" * 999 + b"x,"
    data += b"y" * (MAX_FILE_BYTES - len(data))
    response = upload(client, data)
    assert response.status_code == 200
    assert response.json()["total_rows"] == 1000


@pytest.mark.parametrize(("data", "column", "filename", "status", "error"), [
    (b"review\n\xff", None, "x.csv", 400, "CSV_ENCODING_ERROR"),
    ('review\n"缺右引号', None, "x.csv", 400, "CSV_PARSE_ERROR"),
    ('review\n未转义"引号', None, "x.csv", 400, "CSV_PARSE_ERROR"),
    ("review,review\n字,字", None, "x.csv", 400, "CSV_PARSE_ERROR"),
    ("review, \n字,字", None, "x.csv", 400, "CSV_PARSE_ERROR"),
    ("review,x\n字", None, "x.csv", 400, "CSV_PARSE_ERROR"),
    ("review\n字", "missing", "x.csv", 422, "CSV_COLUMN_NOT_FOUND"),
    ("review\n字", "", "x.csv", 422, "CSV_COLUMN_NOT_FOUND"),
    ("review\n\n", None, "x.csv", 422, "EMPTY_CSV"),
    (b"", None, "x.csv", 422, "EMPTY_CSV"),
    ("review\n字", None, "x.txt", 422, "INVALID_REQUEST"),
    pytest.param(b"x" * (MAX_FILE_BYTES + 1), None, "x.csv", 413, "FILE_TOO_LARGE", id="file-limit"),
    pytest.param("review\n" + "字\n" * 1001, None, "x.csv", 413, "ROW_LIMIT_EXCEEDED", id="row-limit"),
])
def test_responds_with_documented_errors(client, data, column, filename, status, error):
    response = upload(client, data, column, filename)
    assert response.status_code == status
    assert response.json()["error"]["code"] == error
    assert response.json()["error"]["message"]


def test_health_and_missing_model(client, tmp_path):
    assert client.get("/api/v1/health").json() == {"status": "ready", "model_version": "test"}
    with TestClient(create_app(artifact_dir=tmp_path)) as unavailable:
        routes = [
            unavailable.get("/api/v1/health"),
            unavailable.post("/api/v1/predictions", json={"text": "很好吃"}),
            upload(unavailable, "review\n很好吃"),
        ]
        for response in routes:
            assert response.status_code == 503
            assert response.json()["error"]["code"] == "MODEL_UNAVAILABLE"


def test_export_full_batch_and_undo(client):
    batch = upload(client, 'review\n上界\n"  =1+1"\n"带逗号, 和\n换行"\n""').json()
    labels = {1: "positive", 2: "negative", 3: "negative", 4: "negative"}
    count, data = export_confirmed(batch, labels)
    assert count == 2 and data.startswith(b"\xef\xbb\xbf")
    rows = list(csv.reader(io.StringIO(data.decode("utf-8-sig"), newline="")))
    assert tuple(rows[0]) == EXPORT_FIELDS
    assert rows[1] == ["2", "'  =1+1", "suspected_negative", "0.72", "negative", "test"]
    assert rows[2][0:2] == ["3", "带逗号, 和\n换行"]

    labels.pop(2)
    count, data = export_confirmed(batch, labels)
    assert count == 1 and "=1+1" not in data.decode("utf-8-sig")
    assert export_confirmed(batch, {})[0] == 0
