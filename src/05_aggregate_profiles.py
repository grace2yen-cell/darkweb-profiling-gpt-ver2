"""
5단계: 사용자별 성향 집계
- bucket별로 문서 성향을 집계하여 대표값 계산
- 엔트로피(다양성 지표) 계산 (Topic, Role, Style 각각)
- 최종 사용자 프로파일 생성
"""

import csv
import json
import os
import sys
import math
from datetime import datetime
from typing import Dict, List, Optional
from collections import defaultdict, Counter

# -------------------- 입력 파일 --------------------
INPUT_LABELS_CSV = "results/doc_labels.csv"                  # 4단계에서 생성된 라벨 CSV
INPUT_AUTHORS_CSV = "results/profiling_bucket_authors.csv"   # 2단계에서 생성된 author 매핑 (선택)

# -------------------- 출력 설정 --------------------
OUTPUT_DIR = "results"                          # 출력 디렉토리
OUTPUT_PROFILES_CSV = "user_profiles.csv"           # 사용자 프로파일 CSV
OUTPUT_LOG = "05_aggregate_result.txt"              # 처리 로그


# ========== 성향 스키마 (3차원) ==========
TOPIC_LABELS = ["drugs", "hacking", "fraud", "counterfeit", "data_leak",
                "malware", "weapons", "finance", "opsec", "other"]
ROLE_LABELS = ["vendor", "buyer", "sharer", "seeker", "reviewer", "recruiter", "other"]
STYLE_LABELS = ["professional", "casual", "aggressive", "cautious", "newbie", "other"]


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
        print(f"\n로그 저장됨: {self.filepath}")


def entropy(labels: List[str]) -> float:
    """Shannon 엔트로피 계산"""
    if not labels:
        return 0.0
    counts = Counter(labels)
    total = len(labels)
    ent = 0.0
    for count in counts.values():
        if count > 0:
            p = count / total
            ent -= p * math.log2(p)
    return round(ent, 3)


def get_dominant(labels: List[str]) -> str:
    """가장 빈번한 라벨 반환"""
    if not labels:
        return "unknown"
    counts = Counter(labels)
    return counts.most_common(1)[0][0]


def get_distribution(labels: List[str]) -> Dict[str, float]:
    """라벨별 비율 계산"""
    if not labels:
        return {}
    counts = Counter(labels)
    total = len(labels)
    return {label: round(count / total, 3) for label, count in counts.items()}


def interpret_profile(profile: dict) -> str:
    """종합적인 사용자 프로파일 해석 (Topic + Role + Style)"""
    
    topic = profile['dominant_topic']
    role = profile['dominant_role']
    style = profile['dominant_style']
    
    topic_ent = profile['topic_entropy']
    role_ent = profile['role_entropy']
    style_ent = profile['style_entropy']
    
    interpretations = []
    
    # === Topic 해석 ===
    if topic_ent < 0.5:
        interpretations.append(f"[주제] {topic} 전문 (단일 주제 집중)")
    elif topic_ent < 1.5:
        interpretations.append(f"[주제] {topic} 중심, 일부 다른 주제도 다룸")
    else:
        interpretations.append(f"[주제] 다양한 주제 활동 (주로 {topic})")
    
    # === Role 해석 ===
    role_desc = {
        'vendor': '판매자',
        'buyer': '구매자',
        'sharer': '정보 공유자',
        'seeker': '질문자',
        'reviewer': '리뷰어',
        'recruiter': '모집자',
        'other': '일반 참여자'
    }
    
    if role_ent < 0.5:
        interpretations.append(f"[역할] 일관된 {role_desc.get(role, role)} 역할")
    elif role_ent < 1.0:
        interpretations.append(f"[역할] 주로 {role_desc.get(role, role)}, 가끔 다른 역할")
    else:
        interpretations.append(f"[역할] 다중 역할 수행 (주로 {role_desc.get(role, role)})")
    
    # === Style 해석 ===
    style_desc = {
        'professional': '전문적/비즈니스적',
        'casual': '캐주얼/친근한',
        'aggressive': '공격적/직설적',
        'cautious': '신중한/조심스러운',
        'newbie': '초보자/미숙한',
        'other': '중립적'
    }
    
    if style_ent < 0.5:
        interpretations.append(f"[스타일] 일관된 {style_desc.get(style, style)} 톤")
    elif style_ent < 1.0:
        interpretations.append(f"[스타일] 주로 {style_desc.get(style, style)}")
    else:
        interpretations.append(f"[스타일] 상황에 따라 톤 변화 (주로 {style_desc.get(style, style)})")
    
    # === 종합 유형 ===
    if topic_ent < 0.5 and role_ent < 0.5:
        user_type = "> 전문화된 단일 활동 사용자"
    elif role == 'vendor' and style == 'professional':
        user_type = "> 전문 판매자"
    elif role == 'vendor' and topic == 'drugs':
        user_type = "> 마약 판매자"
    elif role == 'sharer' and topic == 'opsec':
        user_type = "> 보안 전문가/정보 공유자"
    elif role == 'sharer' and topic_ent > 1.5:
        user_type = "> 다방면 정보 공유자"
    elif role == 'seeker':
        user_type = "> 정보 탐색자"
    elif role == 'reviewer':
        user_type = "> 활발한 리뷰어"
    elif topic_ent > 2.0 and role_ent > 1.5:
        user_type = "> 다방면 활동 사용자"
    elif style == 'aggressive':
        user_type = "> 공격적/논쟁적 사용자"
    elif style == 'cautious':
        user_type = "> 신중한 사용자"
    elif style == 'newbie':
        user_type = "> 신규/초보 사용자"
    else:
        user_type = "👤 일반 커뮤니티 참여자"
    
    return f"{user_type}\n    " + "\n    ".join(interpretations)


def aggregate_profiles(
    input_labels_csv: str,
    input_authors_csv: Optional[str],
    output_dir: str,
    output_profiles_csv: str,
    output_log: str
):
    """사용자별 성향 집계 메인 함수"""
    
    os.makedirs(output_dir, exist_ok=True)
    
    profiles_csv_path = os.path.join(output_dir, output_profiles_csv)
    log_path = os.path.join(output_dir, output_log)
    
    logger = Logger(log_path)
    
    logger.log("=" * 70)
    logger.log("5단계: 사용자별 성향 집계 (3차원)")
    logger.log("=" * 70)
    logger.log(f"실행 시간: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    logger.log("")
    
    # 설정 출력
    logger.log("> 설정")
    logger.log("-" * 50)
    labels_exists = "O" if os.path.exists(input_labels_csv) else "X"
    authors_exists = "O" if input_authors_csv and os.path.exists(input_authors_csv) else "X(없음/선택)"
    logger.log(f"[입력 파일]")
    logger.log(f"- 라벨 CSV: {input_labels_csv} {labels_exists}")
    logger.log(f"- Author CSV: {input_authors_csv} {authors_exists}")
    logger.log(f"[출력 디렉토리] {output_dir}")
    logger.log(f"[출력 파일]")
    logger.log(f"- 프로파일 CSV: {profiles_csv_path}")
    logger.log(f"- 로그: {log_path}")
    logger.log("")
    logger.log("> 성향 스키마 (3차원)")
    logger.log("-" * 50)
    logger.log(f"Topic ({len(TOPIC_LABELS)}): {', '.join(TOPIC_LABELS)}")
    logger.log(f"Role ({len(ROLE_LABELS)}):  {', '.join(ROLE_LABELS)}")
    logger.log(f"Style ({len(STYLE_LABELS)}): {', '.join(STYLE_LABELS)}")
    logger.log("")
    
    # 입력 파일 체크
    if not os.path.exists(input_labels_csv):
        logger.log(f"입력 파일 없음: {input_labels_csv}")
        logger.log("먼저 4단계(04_label_docs.py) 실행 필요")
        logger.save()
        return
    
    # ========== 1. 데이터 로드 ==========
    logger.log("1. 데이터 로드")
    logger.log("-" * 50)
    
    bucket_labels: Dict[str, List[dict]] = defaultdict(list)
    
    with open(input_labels_csv, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            bucket_id = row['bucket_id']
            if row.get('error') and row['error'] != 'None' and row['error'] != '':
                continue
            bucket_labels[bucket_id].append({
                'topic': row['topic'],
                'role': row['role'],
                'style': row.get('style', 'other'),  # Style 추가
                'confidence': int(row.get('confidence', 50))
            })
    
    logger.log(f"라벨 CSV: {input_labels_csv}")
    logger.log(f"유효 bucket 수: {len(bucket_labels):,}")
    total_docs = sum(len(docs) for docs in bucket_labels.values())
    logger.log(f"유효 문서 수: {total_docs:,}")
    
    # Author 매핑 로드
    bucket_authors: Dict[str, str] = {}
    if input_authors_csv and os.path.exists(input_authors_csv):
        with open(input_authors_csv, 'r', encoding='utf-8') as f:
            reader = csv.DictReader(f)
            for row in reader:
                bucket_authors[row['bucket_id']] = row.get('authors', '')
        logger.log(f"  Author CSV: {input_authors_csv}")
    
    # ========== 2. 집계 ==========
    logger.log("")
    logger.log("2. bucket별 성향 집계 (3차원)")
    logger.log("-" * 50)
    
    profiles = []
    
    for bucket_id, docs in bucket_labels.items():
        topics = [d['topic'] for d in docs]
        roles = [d['role'] for d in docs]
        styles = [d['style'] for d in docs]
        confidences = [d['confidence'] for d in docs]
        
        profile = {
            'bucket_id': bucket_id,
            'doc_count': len(docs),
            'user_ids': bucket_authors.get(bucket_id, bucket_id),
            
            # 대표 성향 (3차원)
            'dominant_topic': get_dominant(topics),
            'dominant_role': get_dominant(roles),
            'dominant_style': get_dominant(styles),
            
            # 엔트로피 (3차원)
            'topic_entropy': entropy(topics),
            'role_entropy': entropy(roles),
            'style_entropy': entropy(styles),
            
            # 분포 (3차원, JSON)
            'topic_dist': json.dumps(get_distribution(topics), ensure_ascii=False),
            'role_dist': json.dumps(get_distribution(roles), ensure_ascii=False),
            'style_dist': json.dumps(get_distribution(styles), ensure_ascii=False),
            
            # 평균 신뢰도
            'avg_confidence': round(sum(confidences) / len(confidences), 1) if confidences else 0
        }
        profiles.append(profile)
    
    profiles.sort(key=lambda x: x['doc_count'], reverse=True)
    logger.log(f"집계 완료: {len(profiles):,} buckets")
    
    # ========== 3. 저장 ==========
    logger.log("")
    logger.log("3. 결과 저장")
    logger.log("-" * 50)
    
    fieldnames = [
        'bucket_id', 'doc_count', 'user_ids',
        'dominant_topic', 'dominant_role', 'dominant_style',
        'topic_entropy', 'role_entropy', 'style_entropy',
        'topic_dist', 'role_dist', 'style_dist',
        'avg_confidence'
    ]
    
    with open(profiles_csv_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(profiles)
    
    logger.log(f"{profiles_csv_path}")
    logger.log(f"→ {len(profiles):,} rows")
    
    # ========== 4. 통계 ==========
    logger.log("")
    logger.log("4. 프로파일 통계")
    logger.log("-" * 50)
    
    doc_counts = [p['doc_count'] for p in profiles]
    logger.log(f"> 문서 수: 평균 {sum(doc_counts)/len(doc_counts):.1f}, "
               f"최소 {min(doc_counts)}, 최대 {max(doc_counts)}")
    
    # 대표 Topic 분포
    logger.log("")
    logger.log("> 대표 Topic 분포:")
    topic_counts = Counter(p['dominant_topic'] for p in profiles)
    for topic in TOPIC_LABELS:
        count = topic_counts.get(topic, 0)
        pct = count / len(profiles) * 100
        bar = '█' * int(pct / 5)
        logger.log(f"    {topic:<12}: {count:>5,} ({pct:>5.1f}%) {bar}")
    
    # 대표 Role 분포
    logger.log("")
    logger.log("> 대표 Role 분포:")
    role_counts = Counter(p['dominant_role'] for p in profiles)
    for role in ROLE_LABELS:
        count = role_counts.get(role, 0)
        pct = count / len(profiles) * 100
        bar = '█' * int(pct / 5)
        logger.log(f"    {role:<12}: {count:>5,} ({pct:>5.1f}%) {bar}")
    
    # 대표 Style 분포
    logger.log("")
    logger.log("> 대표 Style 분포:")
    style_counts = Counter(p['dominant_style'] for p in profiles)
    for style in STYLE_LABELS:
        count = style_counts.get(style, 0)
        pct = count / len(profiles) * 100
        bar = '█' * int(pct / 5)
        logger.log(f"    {style:<12}: {count:>5,} ({pct:>5.1f}%) {bar}")
    
    # 엔트로피 통계
    logger.log("")
    logger.log("> 엔트로피 통계:")
    topic_ents = [p['topic_entropy'] for p in profiles]
    role_ents = [p['role_entropy'] for p in profiles]
    style_ents = [p['style_entropy'] for p in profiles]
    logger.log(f"Topic 엔트로피: 평균 {sum(topic_ents)/len(topic_ents):.2f}")
    logger.log(f"Role 엔트로피:  평균 {sum(role_ents)/len(role_ents):.2f}")
    logger.log(f"Style 엔트로피: 평균 {sum(style_ents)/len(style_ents):.2f}")
    
    # ========== 5. 예시 (종합 해석) ==========
    logger.log("")
    logger.log("5. 사용자 유형 예시 - 종합 해석")
    logger.log("-" * 50)
    
    for i, p in enumerate(profiles[:10], 1):
        logger.log(f"")
        logger.log(f"[{i}] {p['bucket_id']}")
        logger.log(f"    문서: {p['doc_count']}개")
        logger.log(f"    성향: {p['dominant_topic']} / {p['dominant_role']} / {p['dominant_style']}")
        logger.log(f"    엔트로피: topic={p['topic_entropy']:.2f}, role={p['role_entropy']:.2f}, style={p['style_entropy']:.2f}")
        logger.log(f"    ---")
        interpretation = interpret_profile(p)
        logger.log(f"    {interpretation}")
    
    # ========== 6. 요약 ==========
    logger.log("")
    logger.log("=" * 70)
    logger.log("6. 집계 완료 (3차원)")
    logger.log("=" * 70)
    logger.log(f"[출력 파일] {profiles_csv_path}")
    logger.log(f"[총 사용자] {len(profiles):,}")
    logger.log(f"[총 문서] {total_docs:,}")
    logger.log(f"[성향 차원] Topic + Role + Style")
    logger.log("=" * 70)
    
    logger.save()


if __name__ == "__main__":
    print("")
    print("┌" + "─" * 68 + "┐")
    print("│" + "5단계: 사용자별 성향 집계 (3차원)".ljust(67) + "│")
    print("├" + "─" * 68 + "┤")
    print("│" + f" 입력: {INPUT_LABELS_CSV}".ljust(67) + "│")
    print("│" + f"       {INPUT_AUTHORS_CSV}".ljust(67) + "│")
    print("│" + f" 출력: {OUTPUT_DIR}/{OUTPUT_PROFILES_CSV}".ljust(67) + "│")
    print("│" + f" 성향: Topic + Role + Style (3차원)".ljust(67) + "│")
    print("└" + "─" * 68 + "┘")
    print("")
    
    aggregate_profiles(
        input_labels_csv=INPUT_LABELS_CSV,
        input_authors_csv=INPUT_AUTHORS_CSV,
        output_dir=OUTPUT_DIR,
        output_profiles_csv=OUTPUT_PROFILES_CSV,
        output_log=OUTPUT_LOG
    )
