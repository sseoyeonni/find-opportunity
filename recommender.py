import json
from datetime import date
from urllib.parse import urlparse

import pandas as pd

DATA_COLUMNS = [
    "id", "title", "kind", "organizer", "target_labels", "categories",
    "start_date", "end_date", "deadline_status", "keyword_tokens",
    "source_url", "collected_at"
]
LIST_COLUMNS = ["target_labels", "categories", "keyword_tokens"]
RESULT_COLUMNS = [
    "score", "matched_categories", "matched_keywords", "days_left",
    "qualification_state", "review_reasons"
]


def normalize_keywords(text):
    words = []
    for word in text.split(","):
        word = word.strip().casefold()
        if word != "" and word not in words:
            words.append(word)
    if len(words) > 5:
        raise ValueError("키워드는 최대 5개, 각각 30자 이내로 입력해 주세요.")
    for word in words:
        if len(word) > 30:
            raise ValueError("키워드는 최대 5개, 각각 30자 이내로 입력해 주세요.")
    return words


def validate_dataset(df):
    missing = []
    for column in DATA_COLUMNS:
        if column not in df.columns:
            missing.append(column)
    if len(missing) > 0:
        raise ValueError("데이터 필수 열 누락: " + ", ".join(sorted(missing)))
    result = df[DATA_COLUMNS].copy()
    if result.empty:
        return result
    # CSV에 문자열로 저장된 목록 복원
    for column in LIST_COLUMNS:
        values = []
        for value in result[column]:
            if isinstance(value, list):
                parsed = value
            else:
                try:
                    parsed = json.loads(value)
                except (TypeError, ValueError):
                    raise ValueError(column + ": JSON 배열 형식이 아닙니다.")
            if not isinstance(parsed, list):
                raise ValueError(column + ": 문자열 목록이어야 합니다.")
            unique = []
            for word in parsed:
                if not isinstance(word, str):
                    raise ValueError(column + ": 문자열 목록이어야 합니다.")
                if word not in unique:
                    unique.append(word)
            values.append(unique)
        result[column] = values
    for column in ["start_date", "end_date"]:
        dates = []
        for value in result[column]:
            if pd.isna(value) or str(value).strip() == "":
                dates.append(None)
            else:
                try:
                    day = date.fromisoformat(str(value))
                    dates.append(day.isoformat())
                except ValueError:
                    raise ValueError(column + ": 올바르지 않은 날짜 " + str(value))
        result[column] = dates
    for value in result["kind"]:
        if value not in ["공모전", "대외활동", "복합"]:
            raise ValueError("공고 유형이 올바르지 않습니다.")
    for value in result["deadline_status"]:
        if value not in ["known", "unknown", "ongoing"]:
            raise ValueError("마감 상태가 올바르지 않습니다.")
    for column in ["id", "title", "source_url", "collected_at"]:
        for value in result[column]:
            if pd.isna(value) or str(value).strip() == "":
                raise ValueError(column + ": 비어 있는 필수 값이 있습니다.")
    for url in result["source_url"]:
        address = urlparse(str(url))
        if address.scheme != "https":
            raise ValueError("공고 출처는 위비티 HTTPS 주소여야 합니다.")
        if address.hostname not in ["wevity.com", "www.wevity.com"]:
            raise ValueError("공고 출처는 위비티 HTTPS 주소여야 합니다.")
    collected = pd.to_datetime(result["collected_at"], errors="coerce", utc=True)
    if collected.isna().any():
        raise ValueError("수집 시각을 읽을 수 없습니다.")
    result["id"] = result["id"].astype(str)
    result["organizer"] = result["organizer"].fillna("정보 없음")
    result = result.drop_duplicates("id")
    return result.reset_index(drop=True)


def score_interest(item, categories, keywords):
    matched_categories = []
    for category in categories:
        if category in item["categories"]:
            matched_categories.append(category)
    # 제목, 분야, 본문 단어에서 키워드 검색
    texts = [item["title"]]
    for category in item["categories"]:
        texts.append(category)
    for word in item["keyword_tokens"]:
        texts.append(word)
    matched_keywords = []
    for keyword in keywords:
        for text in texts:
            if keyword.casefold() in text.casefold():
                matched_keywords.append(keyword)
                break
    field_score = 0
    if len(matched_categories) > 0:
        field_score = 1
    keyword_score = 0
    if len(keywords) > 0:
        keyword_score = len(matched_keywords) / len(keywords)
    if len(categories) > 0 and len(keywords) > 0:
        score = round(60 * field_score + 40 * keyword_score)
    elif len(categories) > 0:
        score = 100 * field_score
    elif len(keywords) > 0:
        score = round(100 * keyword_score)
    else:
        score = None
    return {
        "score": score,
        "matched_categories": matched_categories,
        "matched_keywords": matched_keywords
    }


def build_results(df, conditions, today):
    kinds = conditions["kinds"]
    if len(kinds) == 0:
        raise ValueError("공고 유형을 하나 이상 선택해 주세요.")
    for kind in kinds:
        if kind not in ["공모전", "대외활동"]:
            raise ValueError("공고 유형을 하나 이상 선택해 주세요.")
    if conditions["target"] not in ["대학생", "일반인", "청소년"]:
        raise ValueError("지원 대상 또는 준비 기간을 확인해 주세요.")
    if conditions["min_days"] < 0 or conditions["min_days"] > 30:
        raise ValueError("지원 대상 또는 준비 기간을 확인해 주세요.")
    results = {
        "recommended": [], "needs_review": [],
        "no_interest_match": [], "eligible": []
    }
    for item in df.to_dict("records"):
        if item["kind"] != "복합" and item["kind"] not in kinds:
            continue
        start = None
        end = None
        if item["start_date"]:
            start = date.fromisoformat(item["start_date"])
        if item["end_date"]:
            end = date.fromisoformat(item["end_date"])
        if start is not None and start > today:
            continue
        days_left = None
        if end is not None:
            days_left = (end - today).days
            if days_left < 0 or days_left < conditions["min_days"]:
                continue
        labels = item["target_labels"]
        matched_target = False
        if conditions["target"] in labels or "제한없음" in labels:
            matched_target = True
        unknown_target = False
        if len(labels) == 0 or "기타" in labels:
            unknown_target = True
        if not matched_target and not unknown_target:
            continue
        reasons = []
        if not matched_target:
            reasons.append("지원 대상 확인 필요")
        if start is None:
            reasons.append("모집 시작일 확인 필요")
        if end is None or item["deadline_status"] != "known":
            if item["deadline_status"] == "ongoing":
                reasons.append("상시 모집: 준비 기간 확인 필요")
            else:
                reasons.append("마감일 확인 필요")
        interest = score_interest(item, conditions["categories"], conditions["keywords"])
        row = item.copy()
        row["score"] = interest["score"]
        row["matched_categories"] = interest["matched_categories"]
        row["matched_keywords"] = interest["matched_keywords"]
        row["days_left"] = days_left
        row["review_reasons"] = reasons
        if len(reasons) > 0:
            row["qualification_state"] = "확인 필요"
            results["needs_review"].append(row)
        else:
            row["qualification_state"] = "명시 대상 일치"
            results["eligible"].append(row)
            if row["score"] == 0:
                results["no_interest_match"].append(row)
            else:
                results["recommended"].append(row)
    for name in results:
        table = pd.DataFrame(results[name], columns=DATA_COLUMNS + RESULT_COLUMNS)
        if not table.empty:
            table = table.sort_values(
                ["score", "end_date", "id"],
                ascending=[False, True, True], na_position="last"
            )
        results[name] = table.reset_index(drop=True)
    return results


def export_csv(df):
    output = df.copy()
    for column in output.columns:
        values = []
        for value in output[column]:
            if isinstance(value, list):
                value = json.dumps(value, ensure_ascii=False)
            elif isinstance(value, str):
                if value.lstrip().startswith(("=", "+", "-", "@")):
                    value = "'" + value
            values.append(value)
        output[column] = values
    return output.to_csv(index=False).encode("utf-8-sig")
