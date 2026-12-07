"""Shared import rules for the CSV column preview and prediction endpoint."""

import csv
import io
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

MAX_FILE_BYTES = 2 * 1024 * 1024
MAX_ROWS = 1000
MAX_TEXT_LENGTH = 2000
TEXT_ERRORS = {
    "EMPTY_TEXT": "评论为空，请输入至少 1 个字符。",
    "TEXT_TOO_LONG": "评论去除首尾空白后不能超过 2,000 个字符。",
}

# Allow oversized review fields to reach record-level validation.
csv.field_size_limit(MAX_FILE_BYTES)
# csv.reader accepts bare quotes in unquoted fields even with strict=True.
_FIELD = r'(?:"(?:[^"]|"")*+"|[^",\r\n]*+)'
_QUOTED_RECORD = re.compile(rf"{_FIELD}(?:,{_FIELD})*(?:\r\n|\r|\n)?")


class InputError(Exception):
    def __init__(self, status: int, code: str, message: str):
        super().__init__(message)
        self.status = status
        self.code = code
        self.message = message


@dataclass(frozen=True)
class ReviewRecord:
    row_number: int
    text: str
    cleaned: str
    error_code: str | None


def prepare_text(text: str) -> tuple[str, str | None]:
    cleaned = text.strip()
    if not cleaned:
        return cleaned, "EMPTY_TEXT"
    if len(cleaned) > MAX_TEXT_LENGTH:
        return cleaned, "TEXT_TOO_LONG"
    return cleaned, None


def check_upload(filename: str, size: int) -> None:
    if Path(filename).suffix.lower() != ".csv":
        raise InputError(422, "INVALID_REQUEST", "请选择 .csv 文件。")
    if size > MAX_FILE_BYTES:
        raise InputError(413, "FILE_TOO_LARGE", "CSV 文件不能超过 2 MiB。")


def _rows(data: bytes) -> Iterator[list[str]]:
    try:
        content = data.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise InputError(400, "CSV_ENCODING_ERROR", "请将 CSV 保存为 UTF-8 或 UTF-8 BOM 编码。") from exc

    stream = io.StringIO(content, newline="")
    reader = csv.reader(stream, strict=True)
    offset = 0
    try:
        for row in reader:
            end = stream.tell()
            if content.find('"', offset, end) != -1:
                if not _QUOTED_RECORD.fullmatch(content, offset, end):
                    raise csv.Error("invalid quoting")
            offset = end
            if row:
                yield row
    except csv.Error as exc:
        raise InputError(400, "CSV_PARSE_ERROR", f"CSV 第 {reader.line_num} 行附近的引号格式有误。") from exc


def _read_header(rows: Iterator[list[str]]) -> list[str]:
    header = next(rows, None)
    if header is None:
        raise InputError(422, "EMPTY_CSV", "CSV 文件为空，请添加表头和评论记录。")
    if any(not name.strip() for name in header) or len(set(header)) != len(header):
        raise InputError(400, "CSV_PARSE_ERROR", "CSV 表头包含空列名或重复列名。")
    return header


def preview_columns(filename: str, data: bytes) -> list[str]:
    check_upload(filename, len(data))
    return _read_header(_rows(data))


def parse_reviews(data: bytes, text_column: str) -> list[ReviewRecord]:
    rows = _rows(data)
    header = _read_header(rows)
    if text_column not in header:
        raise InputError(422, "CSV_COLUMN_NOT_FOUND", "未找到所选评论列，请检查 CSV 表头。")
    column_index = header.index(text_column)
    records = []
    for number, row in enumerate(rows, start=1):
        if number > MAX_ROWS:
            raise InputError(413, "ROW_LIMIT_EXCEEDED", "CSV 最多可包含 1,000 条数据记录。")
        if len(row) != len(header):
            raise InputError(400, "CSV_PARSE_ERROR", f"第 {number} 条数据记录的字段数与表头不一致。")
        text = row[column_index]
        cleaned, error_code = prepare_text(text)
        records.append(ReviewRecord(number, text, cleaned, error_code))
    if not records:
        raise InputError(422, "EMPTY_CSV", "CSV 只有表头，请添加至少一条数据记录。")
    return records
