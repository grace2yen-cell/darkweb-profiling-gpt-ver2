"""
1단계: 데이터셋 분석
- train, val, test jsonl 파일을 합쳐서 분석
- same=true인 경우 Union-Find로 같은 사용자로 병합
- 사용자별 문서 수 분포 분석
"""

import json
import os
import sys
from collections import defaultdict, Counter
from typing import Dict, List, Set
from datetime import datetime
import hashlib

# -------------------- 입력 파일 --------------------
INPUT_FILES = [
    "../data/raw/darknet_authorship_verification_train_nodupe_anon.jsonl",    # train 데이터
    "../data/raw/darknet_authorship_verification_val_nodupe_anon.jsonl",      # validation 데이터
    "../data/raw/darknet_authorship_verification_test_nodupe_anon.jsonl",     # test 데이터
]

# -------------------- 출력 설정 --------------------
OUTPUT_DIR = "results"                              # 출력 디렉토리
OUTPUT_LOG = "01_analysis_result.txt"               # 분석 결과 로그 파일


class UnionFind:
    def __init__(self):
        self.parent: Dict[str, str] = {}
        self.rank: Dict[str, int] = {}
    
    def find(self, x: str) -> str:
        if x not in self.parent:
            self.parent[x] = x
            self.rank[x] = 0
        if self.parent[x] != x:
            self.parent[x] = self.find(self.parent[x])
        return self.parent[x]
    
    def union(self, x: str, y: str) -> None:
        px, py = self.find(x), self.find(y)
        if px == py:
            return
        if self.rank[px] < self.rank[py]:
            px, py = py, px
        self.parent[py] = px
        if self.rank[px] == self.rank[py]:
            self.rank[px] += 1
    
    def get_components(self) -> Dict[str, Set[str]]:
        components = defaultdict(set)
        for node in self.parent:
            root = self.find(node)
            components[root].add(node)
        return dict(components)


def text_hash(text: str) -> str:
    return hashlib.md5(text.encode('utf-8')).hexdigest()[:16]


def load_jsonl(filepath: str) -> List[dict]:
    data = []
    with open(filepath, 'r', encoding='utf-8') as f:
        for line in f:
            if line.strip():
                data.append(json.loads(line))
    return data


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
        print(f"\n결과 저장됨: {self.filepath}")


def analyze_dataset(input_files: List[str], output_dir: str, output_log: str):
    """데이터셋 분석 메인 함수"""
    
    os.makedirs(output_dir, exist_ok=True)
    log_path = os.path.join(output_dir, output_log)
    logger = Logger(log_path)
    
    logger.log("=" * 70)
    logger.log("1단계: 데이터셋 분석")
    logger.log("=" * 70)
    logger.log(f"실행 시간: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    logger.log("")
    
    # 설정 출력
    logger.log("> 설정")
    logger.log("-" * 50)
    logger.log("[입력 파일]")
    for f in input_files:
        exists = "O" if os.path.exists(f) else "X"
        logger.log(f"- {f} {exists}")
    logger.log(f"[출력 디렉토리] {output_dir}")
    logger.log(f"[출력 로그] {log_path}")
    logger.log("")
    
    # ========== 1. 데이터 로드 ==========
    all_pairs = []
    split_counts = defaultdict(int)
    
    logger.log("1. 데이터 로드")
    logger.log("-" * 50)
    
    for filepath in input_files:
        if not os.path.exists(filepath):
            logger.log(f"파일 없음: {filepath}")
            continue
        
        basename = os.path.basename(filepath).lower()
        if 'train' in basename:
            split_name = 'train'
        elif 'val' in basename:
            split_name = 'val'
        elif 'test' in basename:
            split_name = 'test'
        else:
            split_name = 'unknown'
        
        data = load_jsonl(filepath)
        logger.log(f"{filepath}")
        logger.log(f"→ {len(data):,} pairs (split: {split_name})")
        
        for item in data:
            item['_split'] = split_name
            all_pairs.append(item)
        split_counts[split_name] += len(data)
    
    if not all_pairs:
        logger.log("")
        logger.log("로드된 데이터 X. 입력 파일 경로를 확인.")
        logger.save()
        return
    
    logger.log("")
    logger.log(f"총 로드: {len(all_pairs):,} pairs")
    
    # ========== 2. 기본 통계 ==========
    logger.log("")
    logger.log("2. 기본 통계")
    logger.log("-" * 50)
    
    same_true = sum(1 for p in all_pairs if p.get('same', False))
    same_false = len(all_pairs) - same_true
    
    logger.log(f"same=true:  {same_true:>12,} ({same_true/len(all_pairs)*100:.1f}%)")
    logger.log(f"same=false: {same_false:>12,} ({same_false/len(all_pairs)*100:.1f}%)")
    
    # ========== 3. Union-Find ==========
    logger.log("")
    logger.log("3. Union-Find 사용자 그룹핑")
    logger.log("-" * 50)
    
    uf = UnionFind()
    all_authors = set()
    
    for pair in all_pairs:
        authors = pair.get('authors', [])
        if len(authors) >= 2:
            if authors[0]:
                all_authors.add(authors[0])
            if authors[1]:
                all_authors.add(authors[1])
    
    for author in all_authors:
        uf.find(author)
    
    union_count = 0
    for pair in all_pairs:
        if pair.get('same', False):
            authors = pair.get('authors', [])
            if len(authors) >= 2 and authors[0] and authors[1]:
                uf.union(authors[0], authors[1])
                union_count += 1
    
    components = uf.get_components()
    
    logger.log(f"고유 author_id: {len(all_authors):,}")
    logger.log(f"Union 연산 횟수: {union_count:,}")
    logger.log(f"결과 bucket 수: {len(components):,}")
    
    # ========== 4. 문서 수집 ==========
    logger.log("")
    logger.log("4. 문서 수집 (중복 제거)")
    logger.log("-" * 50)
    
    bucket_docs: Dict[str, List[dict]] = defaultdict(list)
    seen_texts: Dict[str, str] = {}
    duplicate_count = 0
    total_docs = 0
    
    for pair in all_pairs:
        pair_texts = pair.get('pair', ['', ''])
        authors = pair.get('authors', ['', ''])
        split = pair.get('_split', 'unknown')
        
        if len(pair_texts) < 2:
            continue
        
        for text, author in zip(pair_texts, authors):
            if not text or not author:
                continue
            
            total_docs += 1
            th = text_hash(text)
            
            if th in seen_texts:
                duplicate_count += 1
                continue
            
            bucket_id = uf.find(author)
            seen_texts[th] = bucket_id
            
            bucket_docs[bucket_id].append({
                'text': text,
                'author': author,
                'split': split,
                'text_hash': th
            })
    
    unique_docs = len(seen_texts)
    logger.log(f"총 문서 수 (중복 포함): {total_docs:,}")
    logger.log(f"고유 문서 수: {unique_docs:,}")
    logger.log(f"중복 제거됨: {duplicate_count:,}")
    
    # ========== 5. Bucket별 분포 ==========
    logger.log("")
    logger.log("5. Bucket(사용자)별 문서 수 분포")
    logger.log("-" * 50)
    
    bucket_sizes = [len(docs) for docs in bucket_docs.values()]
    bucket_sizes.sort(reverse=True)
    
    size_ranges = [
        (1, 1, "1개"),
        (2, 4, "2-4개"),
        (5, 9, "5-9개"),
        (10, 19, "10-19개"),
        (20, 49, "20-49개"),
        (50, 99, "50-99개"),
        (100, float('inf'), "100개 이상")
    ]
    
    logger.log(f"  {'구간':<12} {'bucket 수':>12} {'비율':>10} {'문서 수':>12}")
    logger.log(f"  {'-'*48}")
    
    for min_val, max_val, label in size_ranges:
        count = sum(1 for s in bucket_sizes if min_val <= s <= max_val)
        docs_in_range = sum(s for s in bucket_sizes if min_val <= s <= max_val)
        pct = count / len(bucket_sizes) * 100 if bucket_sizes else 0
        logger.log(f"  {label:<12} {count:>12,} {pct:>9.1f}% {docs_in_range:>12,}")
    
    # ========== 6. 10개 이상 bucket ==========
    logger.log("")
    logger.log("6. 문서 10개 이상 보유 bucket (실험 대상)")
    logger.log("-" * 50)
    
    buckets_10plus = [(bid, docs) for bid, docs in bucket_docs.items() if len(docs) >= 10]
    docs_in_10plus = sum(len(docs) for _, docs in buckets_10plus)
    
    logger.log(f"bucket 수: {len(buckets_10plus):,} / {len(bucket_docs):,} ({len(buckets_10plus)/len(bucket_docs)*100:.2f}%)")
    logger.log(f"문서 수:   {docs_in_10plus:,} / {unique_docs:,} ({docs_in_10plus/unique_docs*100:.2f}%)")
    
    if buckets_10plus:
        sizes_10plus = [len(docs) for _, docs in buckets_10plus]
        logger.log(f"평균 문서/bucket: {sum(sizes_10plus)/len(sizes_10plus):.1f}")
        logger.log(f"최소: {min(sizes_10plus)}, 최대: {max(sizes_10plus)}")
    
    # ========== 7. API 예상 ==========
    logger.log("")
    logger.log("7. 성향 분석 API 호출 예상 (10+ bucket만)")
    logger.log("-" * 50)
    logger.log(f"총 문서 수: {docs_in_10plus:,}")
    logger.log(f"예상 시간 (2초/문서, 병렬5개): {docs_in_10plus * 2 / 3600 / 5:.1f} 시간")
    logger.log(f"예상 비용 (gpt-4o-mini): ${docs_in_10plus * 0.0002:.2f}")
    
    # ========== 8. 요약 ==========
    logger.log("")
    logger.log("=" * 70)
    logger.log("8. 분석 요약")
    logger.log("=" * 70)
    logger.log(f"총 pair 수:          {len(all_pairs):>12,}")
    logger.log(f"same=true:           {same_true:>12,}")
    logger.log(f"same=false:          {same_false:>12,}")
    logger.log(f"고유 author_id:      {len(all_authors):>12,}")
    logger.log(f"bucket(사용자) 수:   {len(bucket_docs):>12,}")
    logger.log(f"고유 문서 수:        {unique_docs:>12,}")
    logger.log(f"10+ bucket 수:       {len(buckets_10plus):>12,}")
    logger.log(f"10+ bucket 문서:     {docs_in_10plus:>12,}")
    logger.log("=" * 70)
    
    logger.save()


if __name__ == "__main__":
    # 명령행 인자가 있으면 사용, 없으면 상단 설정 사용
    if len(sys.argv) > 1:
        input_files = sys.argv[1:]
    else:
        input_files = INPUT_FILES
    
    print("")
    print("┌" + "─" * 68 + "┐")
    print("│" + "1단계: 데이터셋 분석".ljust(67) + "│")
    print("├" + "─" * 68 + "┤")
    print("│" + f"입력: {input_files}".ljust(67)[:67] + "│")
    print("│" + f"출력: {OUTPUT_DIR}/{OUTPUT_LOG}".ljust(67) + "│")
    print("└" + "─" * 68 + "┘")
    print("")
    
    analyze_dataset(input_files, OUTPUT_DIR, OUTPUT_LOG)
