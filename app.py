import os
import math
import re
from collections import Counter
from datetime import datetime, timezone, timedelta

import pandas as pd
import plotly.express as px
import streamlit as st

from recommender import normalize_keywords, validate_dataset, build_results, export_csv
from collect import start_refresh_job, get_refresh_status

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
KST = timezone(timedelta(hours=9))


def load_data(path):
    df = pd.read_csv(path, dtype={"id": str}, encoding="utf-8-sig")
    df = validate_dataset(df)
    return df


def show_refresh_button(path):
    with st.sidebar:
        show_refresh_controls(path)


@st.fragment(run_every="2s")
def show_refresh_controls(path):
    st.subheader("공고 데이터")
    st.caption("기본 200건으로 바로 이용할 수 있어요. 버튼을 누를 때만 위비티에서 다시 수집합니다.")
    st.caption("수집은 10분 이상 걸릴 수 있습니다. 화면 연결이 끊겨도 서버가 실행 중이면 수집을 계속합니다.")
    status = get_refresh_status()
    if st.button("공고 새로 수집하기", key="refresh_data", disabled=status["running"]):
        try:
            start_refresh_job(path)
        except Exception as error:
            st.error("수집을 시작하지 못했습니다: " + str(error))
        status = get_refresh_status()
    if status["running"]:
        st.progress(status["progress"], text=status["message"])
        st.caption("수집 중에도 기존 데이터로 탐색할 수 있습니다. 서버 재시작 시에는 수집이 중단될 수 있습니다.")
    elif status["error"] is not None:
        st.error("갱신하지 못해 기존 데이터를 유지합니다. " + status["error"])
    elif status["count"] is not None:
        st.success("공고 " + str(status["count"]) + "건으로 갱신했습니다.")
    if status["job_id"] and not status["running"]:
        if st.session_state.get("refresh_seen_job") != status["job_id"]:
            st.session_state["refresh_seen_job"] = status["job_id"]
            st.session_state.pop("results_file_time", None)
            st.rerun()


def draw_treemap(df):
    words = []
    stopwords = ["모집", "공모전", "대학생", "참가자", "서포터즈", "2026", "2027", "제1회"]
    for title in df["title"]:
        title_words = re.findall(r"[A-Za-z0-9]+|[가-힣]+", title)
        for word in title_words:
            if len(word) >= 2 and word not in stopwords and not word.isdigit():
                words.append(word.casefold())
    counter = Counter(words)
    if len(counter) == 0:
        st.info("제목에서 집계할 단어가 없습니다.")
        return
    frequency = pd.DataFrame(counter.most_common(15), columns=["단어", "빈도"])
    fig = px.treemap(
        frequency, path=["단어"], values="빈도", color="빈도",
        color_continuous_scale="Purples", title="공고 제목에서 자주 등장한 단어"
    )
    st.plotly_chart(fig, use_container_width=True)
    st.caption("제목을 나눈 단순 단어 빈도이며, 형태소·의미 분석은 아닙니다.")


def count_fields_and_deadlines(df):
    fields = []
    weeks = []
    for item in df.to_dict("records"):
        for category in item["categories"]:
            fields.append(category)
        day = datetime.strptime(item["end_date"], "%Y-%m-%d").date()
        monday = day - timedelta(days=day.weekday())
        weeks.append(monday)
    field_count = Counter(fields)
    field_df = pd.DataFrame(field_count.most_common(), columns=["분야", "공고 수"])
    week_count = Counter(weeks)
    week_rows = []
    for monday in sorted(week_count):
        week_rows.append({"마감 주 시작일": monday, "공고 수": week_count[monday]})
    week_df = pd.DataFrame(week_rows, columns=["마감 주 시작일", "공고 수"])
    return field_df, week_df


def draw_charts(df):
    if df.empty:
        st.info("기본 조건을 통과한 공고가 없어 차트를 표시하지 않습니다.")
        return
    st.caption(f"집계 대상: 기본 조건을 통과한 {len(df)}건. 관심도 0점 포함, 확인필요 공고 제외.")
    field_df, week_df = count_fields_and_deadlines(df)
    left, right = st.columns(2)
    with left:
        if not field_df.empty:
            fig = px.bar(
                field_df, x="공고 수", y="분야", orientation="h",
                color_discrete_sequence=["#7863dd"], title="분야별 공고 분포"
            )
            fig.update_layout(yaxis={"categoryorder": "total ascending"})
            st.plotly_chart(fig, use_container_width=True)
            st.caption("여러 분야에 해당하는 공고는 각 분야에 중복 집계됩니다.")
    with right:
        fig = px.bar(
            week_df, x="마감 주 시작일", y="공고 수",
            color_discrete_sequence=["#a493ec"], title="주간 마감 일정"
        )
        st.plotly_chart(fig, use_container_width=True)
    draw_treemap(df)


def show_cards(df, prefix):
    if df.empty:
        st.info("해당하는 공고가 없습니다. 조건을 조정하거나 데이터를 갱신해 보세요.")
        return
    for item in df.to_dict("records"):
        with st.container(border=True):
            content, metric = st.columns([5, 1])
            with content:
                category_text = ", ".join(item["categories"])
                if category_text == "":
                    category_text = "분야 정보 없음"
                st.caption(item["kind"] + " · " + category_text)
                st.subheader(item["title"])
                st.write("주최: " + str(item["organizer"]))
                target_text = ", ".join(item["target_labels"])
                if target_text == "":
                    target_text = "확인 필요"
                st.caption("지원 대상: " + target_text)
            with metric:
                score = item.get("score")
                if score is not None and pd.notna(score):
                    st.metric("관심도", str(int(score)) + "점")
                days = item.get("days_left")
                if days is not None and pd.notna(days):
                    st.caption("D-" + str(int(days)))
                else:
                    st.caption("마감 확인 필요")
            start_text = item["start_date"]
            end_text = item["end_date"]
            if not start_text:
                start_text = "미상"
            if not end_text:
                end_text = "원문 확인"
            st.write("접수 기간: " + start_text + " ~ " + end_text)
            matches = []
            if item.get("matched_categories"):
                matches.append("분야 일치: " + ", ".join(item["matched_categories"]))
            if item.get("matched_keywords"):
                matches.append("키워드 일치: " + ", ".join(item["matched_keywords"]))
            if len(matches) > 0:
                st.success(" / ".join(matches))
            if item.get("review_reasons"):
                st.warning(" · ".join(item["review_reasons"]) + " — 원문에서 확인해 주세요.")
            else:
                st.caption("명시된 대상·마감 여유 조건 일치. 학년·전공 등 상세 자격은 원문에서 확인하세요.")
            st.caption("출처: 위비티 · 수집: " + str(item["collected_at"]))
            link, save = st.columns([3, 2])
            with link:
                st.link_button("상세 내용 · 위비티 원문 ↗", item["source_url"])
            with save:
                saved = item["id"] in st.session_state["saved_ids"]
                button_text = "♡ 관심 저장"
                if saved:
                    button_text = "♥ 저장 해제"
                if st.button(button_text, key=prefix + "_" + item["id"]):
                    if saved:
                        st.session_state["saved_ids"].remove(item["id"])
                    else:
                        st.session_state["saved_ids"].append(item["id"])
                    st.rerun()


def read_conditions(data):
    categories = []
    for values in data["categories"]:
        for value in values:
            if value not in categories:
                categories.append(value)
    categories.sort()
    default_fields = []
    if "광고/마케팅" in categories:
        default_fields.append("광고/마케팅")
    with st.sidebar:
        st.header("나의 탐색 조건")
        with st.form("conditions"):
            target = st.selectbox("지원 대상", ["대학생", "일반인", "청소년"])
            kinds = st.multiselect(
                "찾고 있는 기회", ["대외활동", "공모전"], default=["대외활동", "공모전"]
            )
            fields = st.multiselect("관심 분야 (선택)", categories, default=default_fields)
            keywords = st.text_input(
                "관심 키워드 (선택)", value="콘텐츠, SNS", max_chars=170,
                help="쉼표로 구분, 최대 5개·각각 30자. 영문 대소문자 무시."
            )
            days = st.slider("마감까지 최소 여유 (일)", 0, 30, 7)
            submitted = st.form_submit_button("내 조건으로 추천받기", use_container_width=True)
        st.caption("분야·키워드를 비우면 점수 없이 마감일 순으로 보여줍니다.")
    conditions = {
        "target": target, "kinds": kinds, "categories": fields,
        "keyword_text": keywords, "min_days": days
    }
    return conditions, submitted


def show_results(results, conditions):
    recommended = results["recommended"]
    st.subheader("나에게 맞는 추천 " + str(len(recommended)) + "건")
    fields = ", ".join(conditions["categories"])
    keywords = ", ".join(conditions["keywords"])
    if fields == "":
        fields = "미입력"
    if keywords == "":
        keywords = "미입력"
    st.info(
        "적용 조건: " + conditions["target"] + " / " + ", ".join(conditions["kinds"])
        + " / 분야: " + fields + " / 키워드: " + keywords
        + " / 최소 " + str(conditions["min_days"]) + "일 여유"
    )
    st.caption("관심도는 관심사와의 일치도이며, 상세 지원 자격·합격 가능성을 판정하지 않습니다.")
    st.download_button(
        "추천 결과 CSV 다운로드", export_csv(recommended),
        "recommendations.csv", "text/csv", key="download_results"
    )
    page_count = max(1, math.ceil(len(recommended) / 10))
    if st.session_state.get("result_page", 1) > page_count:
        st.session_state["result_page"] = 1
    page = st.selectbox("추천 결과 페이지", list(range(1, page_count + 1)), key="result_page")
    first = (page - 1) * 10
    last = first + 10
    show_cards(recommended.iloc[first:last], "recommended")
    with st.expander("조건 확인이 필요한 공고 (" + str(len(results["needs_review"])) + "건)"):
        show_cards(results["needs_review"], "review")
    with st.expander("기본 조건은 맞지만 관심사 일치가 없는 공고 (" + str(len(results["no_interest_match"])) + "건)"):
        show_cards(results["no_interest_match"], "unmatched")
    with st.expander("조건에 맞는 공고의 분포와 제목 단어 분석"):
        draw_charts(results["eligible"])


def show_saved(data, results):
    st.caption("저장 내용은 현재 접속 중에 유지됩니다. 새로고침·연결 종료 시 초기화될 수 있으므로 CSV로 보관하세요.")
    available_ids = data["id"].tolist()
    missing = 0
    for number in st.session_state["saved_ids"]:
        if number not in available_ids:
            missing += 1
    if missing > 0:
        st.info("저장한 공고 중 " + str(missing) + "건은 현재 수집 목록에 없어 표시하지 못합니다. 갱신 전에 CSV로 보관해 주세요.")
    current = {}
    for name in ["recommended", "needs_review", "no_interest_match"]:
        for item in results[name].to_dict("records"):
            current[item["id"]] = item
    saved_rows = []
    for item in data.to_dict("records"):
        if item["id"] not in st.session_state["saved_ids"]:
            continue
        if item["id"] in current:
            item = current[item["id"]]
        else:
            item["score"] = None
            item["days_left"] = None
            item["matched_categories"] = []
            item["matched_keywords"] = []
            item["review_reasons"] = ["현재 검색 조건의 기본 결과에 포함되지 않음"]
        saved_rows.append(item)
    columns = data.columns.tolist() + [
        "score", "days_left", "matched_categories", "matched_keywords", "review_reasons"
    ]
    saved_df = pd.DataFrame(saved_rows, columns=columns)
    st.download_button(
        "관심 공고 CSV 다운로드", export_csv(saved_df),
        "saved_opportunities.csv", "text/csv", key="download_saved"
    )
    show_cards(saved_df, "saved")


def show_guide():
    st.subheader("목적 · 주요 기능 · 사용법")
    st.write("위비티에서 수집한 공고를 지원 대상·유형·준비 기간과 관심사로 비교합니다.")
    st.write("조건 입력 → 추천받기 → 추천 이유와 원문 확인 → 관심 저장 또는 CSV 다운로드")
    st.write("분야·주간 마감·제목 단어 빈도 차트도 제공합니다.")
    st.subheader("관심도 계산")
    st.write("분야 일치 60점 + 일치한 키워드 비율 × 40점. 한쪽만 입력하면 해당 기준을 100점으로 환산합니다.")
    st.write("예: 분야 일치, 키워드 2개 중 1개 일치 → 60 + 40×1/2 = 80점. 동점이면 마감이 가까운 순입니다.")
    st.write("키워드는 제목·분야·본문 단어와 문자열로 비교합니다. 비슷한 뜻이어도 표현이 다르면 놓칠 수 있습니다.")
    st.subheader("정보의 한계와 결과 해석")
    st.write("명시 대상이 맞아도 학년·전공·지역 등 추가 요건은 원문에서 확인해야 합니다. 마감 시각은 미반영이며 날짜 기준입니다.")
    st.write("대상·날짜 미상 또는 상시 모집은 별도로 표시합니다. 결과가 0건이어도 입력 조건을 자동으로 바꾸지 않습니다.")
    st.write("왼쪽의 ‘공고 새로 수집하기’를 누르면 접수중·마감임박 목록에서 중복을 제외한 공고 200건을 다시 수집합니다. 같은 시점에 누르면 결과가 같을 수 있습니다.")
    st.write("200건을 확보한 뒤에만 CSV를 갱신합니다. 수집 실패·접근 제한·건수 부족 시 기존 데이터를 유지합니다. 최신 목록의 표본이므로 전체 공고를 포함하지는 않습니다.")
    st.write("배포 서버에서는 여러 사용자가 같은 CSV를 사용하며, 서버 재시작·재배포 시 갱신 내용이 초기화될 수 있습니다.")
    st.link_button("데이터 출처 · 위비티", "https://www.wevity.com/")


def main():
    st.set_page_config(page_title="나에게 맞는 기회", page_icon="↗", layout="wide")
    st.title("↗ 나에게 맞는 기회")
    st.write("위비티 공고를 내 조건으로 찾고, 관심사와 맞는 이유까지 확인하세요.")
    with st.expander("처음 사용하시나요? 목적과 사용 방법"):
        st.write("① 왼쪽에서 조건 입력 → ② 추천받기 클릭 → ③ 원문 확인 후 관심 저장")
        st.write("관심도는 관심사의 일치도이며 합격 확률이 아닙니다.")
    path = os.path.join(BASE_DIR, "data", "opportunities.csv")
    show_refresh_button(path)
    try:
        data = load_data(path)
        file_time = os.path.getmtime(path)
    except (OSError, ValueError, pd.errors.ParserError) as error:
        st.error("저장 데이터를 읽을 수 없습니다: " + str(error))
        st.info("왼쪽의 ‘공고 새로 수집하기’를 누르거나 기본 data/opportunities.csv 파일을 확인해 주세요.")
        return
    if data.empty:
        st.info("수집 데이터가 비어 있습니다. 데이터를 갱신해 주세요.")
        return
    today = datetime.now(KST).date()
    oldest = pd.to_datetime(data["collected_at"], utc=True).min().tz_convert(KST)
    st.caption(f"저장 공고 {len(data):,}건 · 데이터 수집: {oldest.strftime('%Y-%m-%d %H:%M')} KST · 전체 공고가 아닌 수집 표본")
    if (today - oldest.date()).days > 7:
        st.warning("수집 후 7일이 지난 데이터입니다. 새 공고가 누락될 수 있으니 원문 확인 또는 데이터 갱신이 필요합니다.")
    if "saved_ids" not in st.session_state:
        st.session_state["saved_ids"] = []
    else:
        st.session_state["saved_ids"] = list(st.session_state["saved_ids"])
    inputs, submitted = read_conditions(data)
    if submitted or "search_conditions" not in st.session_state:
        try:
            inputs["keywords"] = normalize_keywords(inputs["keyword_text"])
            results = build_results(data, inputs, today)
        except ValueError as error:
            st.error(str(error))
        else:
            st.session_state["search_conditions"] = inputs
            st.session_state["results"] = results
            st.session_state["results_day"] = today
            st.session_state["results_file_time"] = file_time
            st.session_state["result_page"] = 1
    if "search_conditions" not in st.session_state:
        return
    conditions = st.session_state["search_conditions"]
    if st.session_state["results_day"] != today or st.session_state.get("results_file_time") != file_time:
        st.session_state["results"] = build_results(data, conditions, today)
        st.session_state["results_day"] = today
        st.session_state["results_file_time"] = file_time
    results = st.session_state["results"]
    search_tab, saved_tab, guide_tab = st.tabs([
        "맞춤 탐색", "관심 공고 (" + str(len(st.session_state["saved_ids"])) + ")", "이용 안내"
    ])
    with search_tab:
        show_results(results, conditions)
    with saved_tab:
        show_saved(data, results)
    with guide_tab:
        show_guide()


if __name__ == "__main__":
    main()
