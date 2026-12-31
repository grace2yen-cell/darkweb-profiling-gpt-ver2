"""
4단계: 문서별 성향 분석 (GPT API)
- 각 문서에 Topic/Role/Style 라벨링 (3차원)
- 개선된 프롬프트: 차원별 판단 기준 분리 + Few-shot 예시
- 중단 시 재시작 가능 (이미 처리된 doc_hash 스킵)
- 병렬 처리 + 딜레이로 Rate Limit 방지
"""

import csv
import json
import os
import sys
import time
from datetime import datetime
from typing import Dict, List, Optional
from concurrent.futures import ThreadPoolExecutor, as_completed
from collections import defaultdict
from common import mask_identifiers

try:
    from openai import OpenAI
    HAS_OPENAI = True
except ImportError:
    HAS_OPENAI = False


# -------------------- 입력 파일 --------------------
INPUT_CSV = "results/profiling_docs_sampled.csv"        # 샘플링된 문서 CSV

# -------------------- 출력 설정 --------------------
OUTPUT_DIR = "results"                              # 출력 디렉토리
OUTPUT_LABELS_CSV = "doc_labels.csv"                # 문서별 라벨 CSV
OUTPUT_LOG = "04_labeling_result.txt"               # 처리 로그

# -------------------- API 설정 --------------------
OPENAI_MODEL = "gpt-4o-mini"                        # 사용할 모델
MAX_WORKERS = 1                                     # 직렬 처리 (Rate Limit 방지)
REQUEST_DELAY = 0.5                                 # 요청 사이 딜레이 (초)
REST_INTERVAL = 500                                 # N개마다 휴식
REST_MINUTES = 30                                   # 휴식 시간 (분)

# -------------------- 테스트 설정 --------------------
TEST_RUN = None                                     # None이면 전체 처리, 숫자면 해당 개수만 처리
                                                    # 예: TEST_RUN = 100  (100개만 처리)

# -------------------- 재시작 설정 --------------------
RESUME = True                                       # True면 이전 결과 이어서 처리
FRESH_START = False                                 # True면 기존 결과 무시하고 새로 시작



# ========== 성향 스키마 (3차원) ==========
TOPIC_LABELS = [
    "drugs",        # 마약, 약물
    "hacking",      # 해킹, 익스플로잇
    "fraud",        # 사기, 스캠, 피싱
    "counterfeit",  # 위조품
    "data_leak",    # 데이터 유출
    "malware",      # 악성코드
    "weapons",      # 무기
    "finance",      # 암호화폐, 카딩
    "opsec",        # 보안, 익명성
    "other"         # 기타
]

ROLE_LABELS = [
    "vendor",       # 판매자
    "buyer",        # 구매자
    "sharer",       # 정보 공유자
    "seeker",       # 질문자
    "reviewer",     # 리뷰어
    "recruiter",    # 모집자
    "other"         # 기타
]

STYLE_LABELS = [
    "professional", # 전문적, 비즈니스적
    "casual",       # 캐주얼, 친근한
    "aggressive",   # 공격적, 위협적
    "cautious",     # 조심스러운, 신중한
    "newbie",       # 초보자, 미숙한
    "other"         # 기타
]


# ========== 프롬프트 (3차원) ==========
SYSTEM_PROMPT = """You are a dark web text classifier for cyber threat intelligence research.

Classify the given text into THREE dimensions. Each dimension requires different analysis:

---
## 1. TOPIC (What is the text about?)
Identify the main subject matter based on keywords and context.

Categories:
- drugs: Drug-related (MDMA, cocaine, cannabis, pills, opioids, etc.)
- hacking: Exploits, vulnerabilities, tools, shells, botnets
- fraud: Scams, phishing, social engineering
- counterfeit: Fake IDs, passports, currency, documents
- data_leak: Data dumps, personal information, databases
- malware: Ransomware, keyloggers, trojans, RATs
- weapons: Firearms, explosives, ammunition
- finance: Cryptocurrency, money laundering, carding
- opsec: Security, anonymity, VPN/Tor, encryption
- other: General discussion or doesn't fit above

---
## 2. ROLE (What is the author's intent?)
Determine what the author is trying to do. Consider the overall context, not just individual words.

Helpful signals (use as reference, not strict rules):
- vendor: Often includes product listings, prices, shipping info, terms of service
- buyer: May express interest in purchasing, ask about availability
- sharer: Provides information, tutorials, news without commercial intent
- seeker: Asks questions, requests help or recommendations
- reviewer: Describes past experiences with vendors or products
- recruiter: Looking for partners, team members, collaborators
- other: Casual chat, greetings, or unclear intent

Note: Focus on the overall purpose of the post. A vendor asking "Any questions?" is still a vendor. A reviewer who includes a question is still primarily reviewing.

Examples for reference:
- "Selling premium CC dumps, $20 each, bulk discounts available" → vendor
- "Can anyone recommend a reliable vendor for MDMA?" → seeker
- "Received my package today, excellent stealth, 5/5" → reviewer
- "Here's a guide on staying anonymous using Tor" → sharer

---
## 3. STYLE (How does the author communicate?)
Assess the overall tone and attitude of the writing.

Helpful signals (use as reference, not strict rules):
- professional: Tends to be formal, structured, business-like language
- casual: Often informal, friendly, uses slang or abbreviations
- aggressive: May contain hostility, threats, confrontational tone
- cautious: Shows concern for security, warns others, careful language
- newbie: Appears inexperienced, uncertain, asks basic questions
- other: Neutral or mixed tone that doesn't clearly fit above

Note: Consider the overall impression, not just specific words. Someone can be professional while using simple language, or casual while discussing serious topics.

Examples for reference:
- "Quality products, escrow accepted, shipping within 24h" → professional
- "hey guys whats up, anyone tried this vendor?" → casual
- "SCAMMER! Avoid this piece of trash!" → aggressive
- "Always use PGP, never share personal info" → cautious

---
Important:
1. DO NOT use placeholder tags (<URL>, <IP>, <WALLET>, <PGP>) as classification evidence
2. Consider the full context, not just keywords
3. When genuinely uncertain, choose "other"

Output ONLY valid JSON:
{"topic": "...", "role": "...", "style": "...", "confidence": 0-100}"""


USER_PROMPT_TEMPLATE = """Classify this dark web forum post:

TEXT:
{text}

Consider:
- Topic: What subject is being discussed?
- Role: What is the author trying to do?
- Style: What is the overall tone?

Output JSON only:"""


class Logger:
    def __init__(self, filepath: str):
        self.filepath = filepath
        self.lines = []
        os.makedirs(os.path.dirname(filepath) if os.path.dirname(filepath) else '.', exist_ok=True)

    def log(self, message: str = ""):
        print(message)
        self.lines.append(message)

    def save(self):
        with open(self.filepath, 'w', encoding='utf-8') as f:
            f.write('\n'.join(self.lines))


def classify_text(client, text: str, model: str, delay: float) -> Dict:
    """단일 텍스트 분류 (3차원) + 딜레이"""
    try:
        text = mask_identifiers(text)
        if len(text) > 2000:
            text = text[:2000] + "..."

        response = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": USER_PROMPT_TEMPLATE.format(text=text)}
            ],
            temperature=0,
            max_tokens=100
        )

        content = response.choices[0].message.content.strip()

        # ```json ... ``` 형태 처리
        if content.startswith("```"):
            content = content.split("```")[1]
            if content.startswith("json"):
                content = content[4:]

        result = json.loads(content)

        # 유효성 검증
        topic = result.get('topic', 'other').lower()
        role = result.get('role', 'other').lower()
        style = result.get('style', 'other').lower()
        confidence = int(result.get('confidence', 50))

        if topic not in TOPIC_LABELS:
            topic = 'other'
        if role not in ROLE_LABELS:
            role = 'other'
        if style not in STYLE_LABELS:
            style = 'other'

        # Rate Limit 방지 딜레이
        time.sleep(delay)

        return {
            'topic': topic,
            'role': role,
            'style': style,
            'confidence': confidence,
            'error': None
        }

    except Exception as e:
        # 에러 시에도 딜레이 (Rate Limit 에러일 수 있음)
        time.sleep(delay)
        
        return {
            'topic': 'other',
            'role': 'other',
            'style': 'other',
            'confidence': 0,
            'error': str(e)
        }


def process_single_doc(args):
    """단일 문서 처리"""
    client, doc, model, delay = args
    result = classify_text(client, doc['text'], model, delay)
    return {
        'bucket_id': doc['bucket_id'],
        'doc_hash': doc['doc_hash'],
        'topic': result['topic'],
        'role': result['role'],
        'style': result['style'],
        'confidence': result['confidence'],
        'error': result['error']
    }


def label_documents(
    input_csv: str,
    output_dir: str,
    output_labels_csv: str,
    output_log: str,
    model: str,
    max_workers: int,
    request_delay: float,
    test_run: Optional[int],
    resume: bool,
    fresh_start: bool
):
    """문서별 성향 분석 메인 함수 (병렬 + 딜레이)"""

    if not HAS_OPENAI:
        print("openai 패키지 설치 필요: pip install openai")
        return

    os.makedirs(output_dir, exist_ok=True)

    labels_csv_path = os.path.join(output_dir, output_labels_csv)
    log_path = os.path.join(output_dir, output_log)

    logger = Logger(log_path)

    logger.log("=" * 70)
    logger.log("4단계: 문서별 성향 분석 (GPT API) - 3차원")
    logger.log("=" * 70)
    logger.log(f"실행 시간: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    logger.log("")

    # 설정 출력
    logger.log("> 설정")
    logger.log("-" * 50)
    exists = "O" if os.path.exists(input_csv) else "X(없음)"
    logger.log(f"[입력 파일] {input_csv} {exists}")
    logger.log(f"[출력 디렉토리] {output_dir}")
    logger.log(f"[출력 파일]")
    logger.log(f"- 라벨 CSV: {labels_csv_path}")
    logger.log(f"- 로그: {log_path}")
    logger.log(f"[모델] {model}")
    logger.log(f"[병렬 처리] {max_workers} workers + {request_delay}초 딜레이")
    logger.log(f"[테스트 모드] {test_run if test_run else '전체 처리'}")
    logger.log(f"[이어서 처리] {resume}")
    logger.log(f"[새로 시작] {fresh_start}")
    logger.log("")
    logger.log("> 성향 스키마 (3차원)")
    logger.log("-" * 50)
    logger.log(f"Topic ({len(TOPIC_LABELS)}): {', '.join(TOPIC_LABELS)}")
    logger.log(f"Role ({len(ROLE_LABELS)}):  {', '.join(ROLE_LABELS)}")
    logger.log(f"Style ({len(STYLE_LABELS)}): {', '.join(STYLE_LABELS)}")
    logger.log("")
    logger.log("> 프롬프트 특징")
    logger.log("-" * 50)
    logger.log("- 차원별 분석 방법 분리")
    logger.log("- 참고용 신호 제공 (규칙 아님)")
    logger.log("- 전체 문맥 고려 강조")
    logger.log("- Few-shot 예시 포함")
    logger.log("")

    # 입력 파일 체크
    if not os.path.exists(input_csv):
        logger.log(f"입력 파일이 없음: {input_csv}")
        logger.log("먼저 3단계(03_sample_buckets.py) 실행 필요.")
        logger.save()
        return

    # ========== 1. 데이터 로드 ==========
    logger.log("1. 데이터 로드")
    logger.log("-" * 50)

    docs = []
    with open(input_csv, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            docs.append(row)

    logger.log(f"총 문서 수: {len(docs):,}")

    # ========== 2. 이전 결과 로드 ==========
    processed_hashes = set()
    existing_results = []

    # FRESH_START = True면 기존 결과 무시
    if fresh_start:
        logger.log("새로 시작 모드: 기존 결과 무시")
    elif resume and os.path.exists(labels_csv_path):
        with open(labels_csv_path, 'r', encoding='utf-8') as f:
            reader = csv.DictReader(f)
            for row in reader:
                # 에러가 있는 것은 다시 처리하도록 제외
                if row.get('error') and row['error'] != 'None' and row['error'] != '':
                    continue
                processed_hashes.add(row['doc_hash'])
                existing_results.append(row)
        logger.log(f"기존 성공 결과: {len(processed_hashes):,}개 (에러 제외)")

    # 현재 입력 데이터와 겹치는 것 계산
    current_hashes = set(d['doc_hash'] for d in docs)

    docs_to_process = [d for d in docs if d['doc_hash'] not in processed_hashes]

    if test_run:
        docs_to_process = docs_to_process[:test_run]

    # 출력 메시지
    logger.log(f"처리 대상: {len(docs_to_process):,}개")

    if not docs_to_process:
        logger.log("")
        logger.log("모든 문서가 이미 처리됨")
        logger.save()
        return

    # ========== 3. API 클라이언트 ==========
    api_key = os.environ.get('OPENAI_API_KEY')
    if not api_key:
        logger.log("")
        logger.log("OPENAI_API_KEY 환경변수가 설정되지 않았음")
        logger.log("export OPENAI_API_KEY='your-api-key'")
        logger.save()
        return

    client = OpenAI(api_key=api_key)

    # ========== 4. 병렬 처리 (딜레이 포함) ==========
    logger.log("")
    logger.log(f"4. 성향 분석 시작 (직렬 {max_workers}개 + {request_delay}초 딜레이)")
    logger.log("-" * 50)

    # 기존 결과 중 현재 샘플에 포함된 것만 유지
    if fresh_start:
        results = []
    else:
        results = [r for r in existing_results if r['doc_hash'] in current_hashes]

    error_count = 0
    start_time = time.time()
    total = len(docs_to_process)
    processed = 0

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {
            executor.submit(process_single_doc, (client, doc, model, request_delay)): doc
            for doc in docs_to_process
        }

        for future in as_completed(futures):
            try:
                result = future.result()
                results.append(result)

                if result['error']:
                    error_count += 1

                processed += 1

                if processed % 100 == 0 or processed == total:
                    elapsed = time.time() - start_time
                    rate = processed / elapsed if elapsed > 0 else 0
                    remaining = (total - processed) / rate if rate > 0 else 0
                    print(f"\r진행: {processed:,}/{total:,} ({processed/total*100:.1f}%) | "
                          f"{rate:.1f} docs/s | 남은 시간: {remaining/60:.1f}분 | "
                          f"에러: {error_count}", end="")

                # 중간 저장 (500개마다)
                if processed % REST_INTERVAL == 0:
                    with open(labels_csv_path, 'w', newline='', encoding='utf-8') as f:
                        fieldnames = ['bucket_id', 'doc_hash', 'topic', 'role', 'style', 'confidence', 'error']
                        writer = csv.DictWriter(f, fieldnames=fieldnames)
                        writer.writeheader()
                        writer.writerows(results)
                    
                    # Rate Limit 예방 휴식
                    if processed < total:  # 마지막이 아니면
                        print(f"\n> {REST_MINUTES}분 휴식 시작... (Rate Limit 예방)")
                        for remaining in range(REST_MINUTES, 0, -1):
                            print(f"\r   남은 시간: {remaining}분", end="")
                            time.sleep(60)
                        print(f"\r> 휴식 완료! 재시작...          ")
                        start_time = time.time() - (processed / 0.7)  # 속도 계산 리셋

            except Exception as e:
                error_count += 1
                processed += 1

    print()

    elapsed_total = time.time() - start_time
    logger.log(f"완료: {processed:,} 문서")
    logger.log(f"오류: {error_count:,} 건")
    logger.log(f"소요 시간: {elapsed_total/60:.1f} 분")

    # ========== 5. 저장 ==========
    logger.log("")
    logger.log("5. 결과 저장")
    logger.log("-" * 50)

    with open(labels_csv_path, 'w', newline='', encoding='utf-8') as f:
        fieldnames = ['bucket_id', 'doc_hash', 'topic', 'role', 'style', 'confidence', 'error']
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)

    logger.log(f"{labels_csv_path}")
    logger.log(f"→ {len(results):,} rows")

    # ========== 6. 통계 ==========
    logger.log("")
    logger.log("6. 라벨 분포")
    logger.log("-" * 50)

    topic_counts = defaultdict(int)
    role_counts = defaultdict(int)
    style_counts = defaultdict(int)
    valid_count = 0

    for r in results:
        if not r.get('error') or r.get('error') == 'None' or r.get('error') == '':
            topic_counts[r['topic']] += 1
            role_counts[r['role']] += 1
            style_counts[r['style']] += 1
            valid_count += 1

    logger.log("")
    logger.log("  Topic 분포:")
    for topic in TOPIC_LABELS:
        count = topic_counts.get(topic, 0)
        pct = count / valid_count * 100 if valid_count > 0 else 0
        bar = '█' * int(pct / 5)
        logger.log(f"    {topic:<12}: {count:>6,} ({pct:>5.1f}%) {bar}")

    logger.log("")
    logger.log("  Role 분포:")
    for role in ROLE_LABELS:
        count = role_counts.get(role, 0)
        pct = count / valid_count * 100 if valid_count > 0 else 0
        bar = '█' * int(pct / 5)
        logger.log(f"    {role:<12}: {count:>6,} ({pct:>5.1f}%) {bar}")

    logger.log("")
    logger.log("  Style 분포:")
    for style in STYLE_LABELS:
        count = style_counts.get(style, 0)
        pct = count / valid_count * 100 if valid_count > 0 else 0
        bar = '█' * int(pct / 5)
        logger.log(f"    {style:<12}: {count:>6,} ({pct:>5.1f}%) {bar}")

    # ========== 7. 요약 ==========
    logger.log("")
    logger.log("=" * 70)
    logger.log("7. 라벨링 완료")
    logger.log("=" * 70)
    logger.log(f"[출력 파일] {labels_csv_path}")
    logger.log(f"[처리 문서] {len(results):,}")
    logger.log(f"[성공] {valid_count:,} / [에러] {len(results) - valid_count:,}")
    logger.log(f"[다음 단계] python 05_aggregate_profiles.py")
    logger.log("=" * 70)

    logger.save()


if __name__ == "__main__":
    print("")
    print("┌" + "─" * 68 + "┐")
    print("│" + "4단계: 문서별 성향 분석 (GPT API) - 3차원".ljust(60) + "│")
    print("├" + "─" * 68 + "┤")
    print("│" + f" 입력: {INPUT_CSV}".ljust(67) + "│")
    print("│" + f" 출력: {OUTPUT_DIR}/{OUTPUT_LABELS_CSV}".ljust(67) + "│")
    print("│" + f" 모델: {OPENAI_MODEL}".ljust(67) + "│")
    print("│" + f" 성향: Topic({len(TOPIC_LABELS)}) + Role({len(ROLE_LABELS)}) + Style({len(STYLE_LABELS)})".ljust(67) + "│")
    print("│" + f" 병렬: {MAX_WORKERS}개 + {REQUEST_DELAY}초 딜레이".ljust(67) + "│")
    print("│" + f" 새로 시작: {FRESH_START}".ljust(67) + "│")
    print("│" + f" 테스트: {TEST_RUN if TEST_RUN else '전체 처리'}".ljust(67) + "│")
    print("└" + "─" * 68 + "┘")
    print("")

    label_documents(
        input_csv=INPUT_CSV,
        output_dir=OUTPUT_DIR,
        output_labels_csv=OUTPUT_LABELS_CSV,
        output_log=OUTPUT_LOG,
        model=OPENAI_MODEL,
        max_workers=MAX_WORKERS,
        request_delay=REQUEST_DELAY,
        test_run=TEST_RUN,
        resume=RESUME,
        fresh_start=FRESH_START
    )
