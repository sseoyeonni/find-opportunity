import argparse
import json
import os
import re
import time
import threading
import traceback
from datetime import datetime, timezone, timedelta, date
from urllib.parse import urljoin, urlparse, parse_qs
from urllib.robotparser import RobotFileParser

import requests
import pandas as pd
from bs4 import BeautifulSoup

from recommender import DATA_COLUMNS, LIST_COLUMNS, validate_dataset

BASE_URL = "https://www.wevity.com/"
USER_AGENT = "WevityCourseProject/1.0"
KST = timezone(timedelta(hours=9))
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
REFRESH_LOCK = threading.Lock()
REFRESH_JOB_LOCK = threading.Lock()
REFRESH_JOB = {
    "job_id": 0, "running": False, "progress": 0,
    "message": "", "count": None, "error": None
}


def get_refresh_status():
    with REFRESH_JOB_LOCK:
        return REFRESH_JOB.copy()


class RefreshProgress:
    def progress(self, value, text=""):
        with REFRESH_JOB_LOCK:
            REFRESH_JOB["progress"] = value
            REFRESH_JOB["message"] = text


def run_refresh_job(path):
    try:
        count = refresh_data(path, RefreshProgress())
    except Exception as error:
        traceback.print_exc()
        with REFRESH_JOB_LOCK:
            REFRESH_JOB["error"] = str(error)
            REFRESH_JOB["message"] = "갱신 실패: 기존 데이터 유지"
            REFRESH_JOB["running"] = False
        print("공고 갱신 실패: " + str(error), flush=True)
    else:
        with REFRESH_JOB_LOCK:
            REFRESH_JOB["count"] = count
            REFRESH_JOB["progress"] = 1
            REFRESH_JOB["message"] = "데이터 저장 완료"
            REFRESH_JOB["running"] = False
        print("공고 갱신 완료: " + str(count) + "건 저장", flush=True)


def start_refresh_job(path):
    with REFRESH_JOB_LOCK:
        if REFRESH_JOB["running"]:
            return False
        REFRESH_JOB.update({
            "job_id": REFRESH_JOB["job_id"] + 1,
            "running": True, "progress": 0,
            "message": "위비티 연결 중", "count": None, "error": None
        })
    try:
        worker = threading.Thread(
            target=run_refresh_job, args=(path,),
            name="opportunity-refresh", daemon=True
        )
        worker.start()
    except Exception as error:
        with REFRESH_JOB_LOCK:
            REFRESH_JOB["running"] = False
            REFRESH_JOB["error"] = str(error)
            REFRESH_JOB["message"] = "수집 시작 실패"
        raise
    return True


def get_post_key(item):
    title = re.sub(r"\W+", "", item["title"]).casefold()
    organizer = re.sub(r"\W+", "", str(item["organizer"])).casefold()
    return (title, organizer, item["start_date"], item["end_date"])


def split_values(text):
    words = []
    for word in re.split(r"[,，\n]+", text):
        word = word.strip()
        if word != "" and word not in words:
            words.append(word)
    return words


def parse_list(html, base_url=BASE_URL):
    soup = BeautifulSoup(html, "html.parser")
    links = []
    for a in soup.find_all("a", href=True):
        url = urljoin(base_url, a["href"])
        address = urlparse(url)
        values = parse_qs(address.query)
        number = values.get("ix", [""])[0]
        if address.hostname not in ["wevity.com", "www.wevity.com"]:
            continue
        if values.get("gbn") != ["view"] or not number.isdigit():
            continue
        url = BASE_URL + "?c=find&s=1&gbn=view&ix=" + number
        if url not in links:
            links.append(url)
    return links


def parse_detail(html, url, collected_at):
    soup = BeautifulSoup(html, "html.parser")
    title = soup.select_one(".contest-detail .tit-area .tit")
    if title is None:
        raise ValueError("공고 제목을 찾지 못했습니다. 사이트 구조나 접근 상태를 확인하세요.")
    info = {}
    for li in soup.select(".cd-info-list li"):
        label = li.find("span", class_="tit")
        if label:
            name = label.get_text(" ", strip=True)
            value = li.get_text(" ", strip=True)
            value = value.replace(name, "", 1).strip()
            info[name] = value
    categories = split_values(info.get("분야", ""))
    has_activity = False
    has_contest = False
    for category in categories:
        if category in ["대외활동/서포터즈", "봉사활동"]:
            has_activity = True
        else:
            has_contest = True
    if has_activity and has_contest:
        kind = "복합"
    elif has_activity:
        kind = "대외활동"
    else:
        kind = "공모전"
    period = info.get("접수기간", "")
    dates = []
    found_dates = re.findall(r"(\d{4})[-./](\d{1,2})[-./](\d{1,2})", period)
    for year, month, day in found_dates:
        try:
            day = date(int(year), int(month), int(day))
            dates.append(day.isoformat())
        except ValueError:
            continue
    ongoing = False
    for word in ["상시", "채용시", "채용 시"]:
        if word in period:
            ongoing = True
    start = None
    end = None
    if len(dates) >= 2:
        start = dates[0]
        if not ongoing:
            end = dates[1]
    if ongoing:
        deadline_status = "ongoing"
    elif end is not None:
        deadline_status = "known"
    else:
        deadline_status = "unknown"
    text = ""
    body = soup.find(id="viewContents")
    if body:
        for tag in body.find_all(["script", "style"]):
            tag.decompose()
        text = body.get_text(" ", strip=True)
    text = re.sub(r"https?://\S+|[\w.+-]+@[\w.-]+|\b\d[\d-]{6,}\d\b", " ", text)
    tokens = []
    for word in re.findall(r"[A-Za-z0-9]+|[가-힣]+", text):
        if len(word) >= 2:
            word = word.casefold()
            if word not in tokens:
                tokens.append(word)
    values = parse_qs(urlparse(url).query)
    number = values.get("ix", [""])[0]
    organizer = info.get("주최/주관", "")
    if organizer == "":
        organizer = "정보 없음"
    return {
        "id": number,
        "title": title.get_text(" ", strip=True),
        "kind": kind,
        "organizer": organizer,
        "target_labels": split_values(info.get("응모대상", "")),
        "categories": categories,
        "start_date": start,
        "end_date": end,
        "deadline_status": deadline_status,
        "keyword_tokens": tokens,
        "source_url": BASE_URL + "?c=find&s=1&gbn=view&ix=" + number,
        "collected_at": collected_at
    }


def save_data(df, path):
    if df.empty:
        raise ValueError("수집 결과가 0건이라 기존 데이터는 보존합니다.")
    output = validate_dataset(df)
    for column in LIST_COLUMNS:
        values = []
        for value in output[column]:
            values.append(json.dumps(value, ensure_ascii=False))
        output[column] = values
    path = str(path)
    folder = os.path.dirname(path)
    if folder != "":
        os.makedirs(folder, exist_ok=True)
    temp = os.path.splitext(path)[0] + ".csv.tmp"
    output.to_csv(temp, index=False, encoding="utf-8-sig")
    os.replace(temp, path)


def fetch_page(session, url):
    for attempt in range(2):
        time.sleep(3.1)
        try:
            response = session.get(url, timeout=15)
            if response.status_code in [403, 429]:
                raise PermissionError("HTTP " + str(response.status_code) + ": 요청을 중단합니다.")
            response.raise_for_status()
            response.encoding = "utf-8"
            return response.text
        except requests.RequestException:
            if attempt == 1:
                raise


def open_browser(browser):
    from selenium import webdriver
    if browser == "edge":
        options = webdriver.EdgeOptions()
    else:
        options = webdriver.ChromeOptions()
    options.add_argument("--headless=new")
    options.add_argument("--user-agent=" + USER_AGENT)
    if browser == "edge":
        driver = webdriver.Edge(options=options)
    else:
        driver = webdriver.Chrome(options=options)
    driver.set_page_load_timeout(25)
    return driver


def get_html(session, url, robots, driver, detail=False):
    if not robots.can_fetch(USER_AGENT, url):
        raise PermissionError("robots.txt 제한 경로라 수집을 중단합니다.")
    if driver is None:
        return fetch_page(session, url)
    from selenium.webdriver.common.by import By
    from selenium.webdriver.support import expected_conditions as EC
    from selenium.webdriver.support.ui import WebDriverWait
    time.sleep(3.1)
    driver.get(url)
    selector = "a[href*='gbn=view']"
    if detail:
        selector = ".contest-detail .tit-area .tit"
    WebDriverWait(driver, 15).until(EC.presence_of_element_located((By.CSS_SELECTOR, selector)))
    return driver.page_source


def collect_opportunities(engine="requests", max_pages=20, limit=200, browser="chrome", progress_bar=None):
    if limit < 1 or limit > 200 or max_pages < 1 or max_pages > 20:
        raise ValueError("수집 건수 1~200, 페이지 수 1~20 범위로 설정하세요.")
    session = requests.Session()
    session.headers.update({"User-Agent": USER_AGENT})
    driver = None
    try:
        robots = RobotFileParser()
        robots_text = fetch_page(session, urljoin(BASE_URL, "robots.txt"))
        robots.parse(robots_text.splitlines())
        if engine == "selenium":
            driver = open_browser(browser)
        elif engine != "requests":
            raise ValueError("engine은 requests 또는 selenium이어야 합니다.")
        rows = []
        seen = []
        seen_posts = []
        stamp = datetime.now(KST).isoformat(timespec="seconds")
        for mode in ["ing", "soon"]:
            for page in range(1, max_pages + 1):
                if progress_bar is not None:
                    progress_bar.progress(len(rows) / limit, text="공고 " + str(len(rows)) + "/" + str(limit) + "건 수집 중")
                url = BASE_URL + "?c=find&s=1&mode=" + mode + "&gp=" + str(page)
                html = get_html(session, url, robots, driver)
                links = parse_list(html)
                fresh = []
                for link in links:
                    if link not in seen:
                        fresh.append(link)
                if len(fresh) == 0:
                    break
                for link in fresh:
                    seen.append(link)
                    try:
                        html = get_html(session, link, robots, driver, detail=True)
                        item = parse_detail(html, link, stamp)
                        post_key = get_post_key(item)
                        if post_key in seen_posts:
                            continue
                        seen_posts.append(post_key)
                        rows.append(item)
                        if progress_bar is not None:
                            progress_bar.progress(len(rows) / limit, text="공고 " + str(len(rows)) + "/" + str(limit) + "건 수집 중")
                        print("수집 " + str(len(rows)) + ": " + item["title"], flush=True)
                    except PermissionError:
                        raise
                    except (requests.RequestException, ValueError) as error:
                        print("건너뜀 " + link + ": " + str(error), flush=True)
                    if len(rows) >= limit:
                        break
                if len(rows) >= limit:
                    break
            if len(rows) >= limit:
                break
        return pd.DataFrame(rows, columns=DATA_COLUMNS)
    finally:
        if driver is not None:
            driver.quit()
        session.close()


def refresh_data(path, progress_bar=None):
    if not REFRESH_LOCK.acquire(blocking=False):
        raise ValueError("다른 수집이 진행 중입니다. 잠시 후 다시 눌러 주세요.")
    try:
        data = collect_opportunities(limit=200, max_pages=20, progress_bar=progress_bar)
        data = validate_dataset(data)
        unique_rows = []
        seen_posts = []
        for item in data.to_dict("records"):
            post_key = get_post_key(item)
            if post_key not in seen_posts:
                seen_posts.append(post_key)
                unique_rows.append(item)
        if len(unique_rows) != 200:
            raise ValueError("중복을 제외한 공고가 " + str(len(unique_rows)) + "건입니다. 200건을 확보하지 못해 갱신하지 않았습니다.")
        save_data(pd.DataFrame(unique_rows, columns=DATA_COLUMNS), path)
        return len(unique_rows)
    finally:
        REFRESH_LOCK.release()


def main():
    parser = argparse.ArgumentParser(description="위비티 공개 공고 수집")
    parser.add_argument("--engine", choices=["requests", "selenium"], default="requests")
    parser.add_argument("--browser", choices=["chrome", "edge"], default="chrome")
    parser.add_argument("--max-pages", type=int, default=20)
    parser.add_argument("--limit", type=int, default=200)
    parser.add_argument("--output", default=os.path.join(BASE_DIR, "data", "opportunities.csv"))
    args = parser.parse_args()
    try:
        df = collect_opportunities(args.engine, args.max_pages, args.limit, args.browser)
        save_data(df, args.output)
        print("저장 완료: " + args.output + " (" + str(len(df.drop_duplicates("id"))) + "건)")
    except (requests.RequestException, PermissionError, ValueError) as error:
        parser.exit(1, "수집 중단: " + str(error) + "\n기존 CSV는 변경하지 않았습니다.\n")


if __name__ == "__main__":
    main()
