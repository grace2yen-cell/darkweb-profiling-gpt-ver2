"""
2단계: 전처리 (성향 분석용 데이터셋 구축)
- Union-Find로 same=true인 author들을 같은 bucket으로 병합
- 문서 10개 이상 보유한 bucket만 추출
"""

import json
import csv
import os
import sys
from collections import defaultdict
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

# 출력 파일들 (OUTPUT_DIR 아래에 생성됨)
OUTPUT_DOCS_CSV = "profiling_docs.csv"              # bucket별 문서 CSV
OUTPUT_AUTHORS_CSV = "profiling_bucket_authors.csv" # bucket-author 매핑 CSV
OUTPUT_LOG = "02_preprocess_result.txt"             # 처리 로그

# -------------------- 필터 설정 --------------------
MIN_DOCS_PER_BUCKET = 10                            # bucket당 최소 문서 수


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
        print(f"\n로그 저장됨: {self.filepath}")


def preprocess_for_profiling(
    input_files: List[str],
    output_dir: str,
    output_docs_csv: str,
    output_authors_csv: str,
    output_log: str,
    min_docs: int
):
    """전처리 메인 함수"""
    
    os.makedirs(output_dir, exist_ok=True)
    
    # 전체 경로 생성
    docs_csv_path = os.path.join(output_dir, output_docs_csv)
    authors_csv_path = os.path.join(output_dir, output_authors_csv)
    log_path = os.path.join(output_dir, output_log)
    
    logger = Logger(log_path)
    
    logger.log("=" * 70)
    logger.log("2단계: 전처리 (성향 분석용 데이터셋 구축)")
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
    logger.log(f"[출력 파일]")
    logger.log(f"- 문서 CSV: {docs_csv_path}")
    logger.log(f"- Author CSV: {authors_csv_path}")
    logger.log(f"- 로그: {log_path}")
    logger.log(f"[최소 문서 수] {min_docs}")
    logger.log("")
    
    # ========== 1. 데이터 로드 ==========
    logger.log("1. 데이터 로드")
    logger.log("-" * 50)
    
    all_pairs = []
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
        logger.log(f"  {filepath}: {len(data):,} pairs (split: {split_name})")
        
        for item in data:
            item['_split'] = split_name
            all_pairs.append(item)
    
    if not all_pairs:
        logger.log("")
        logger.log("로드된 데이터가 없음.")
        logger.save()
        return
    
    logger.log(f"총 로드: {len(all_pairs):,} pairs")
    
    # ========== 2. Union-Find ==========
    logger.log("")
    logger.log("2. Union-Find 구성")
    logger.log("-" * 50)
    
    uf = UnionFind()
    all_authors = set()
    
    for pair in all_pairs:
        authors = pair.get('authors', [])
        if len(authors) >= 2:
            for author in authors:
                if author:
                    uf.find(author)
                    all_authors.add(author)
    
    union_count = 0
    for pair in all_pairs:
        if pair.get('same', False):
            authors = pair.get('authors', [])
            if len(authors) >= 2 and authors[0] and authors[1]:
                uf.union(authors[0], authors[1])
                union_count += 1
    
    components = uf.get_components()
    
    logger.log(f"고유 author_id: {len(all_authors):,}")
    logger.log(f"Union 연산: {union_count:,}")
    logger.log(f"결과 bucket 수: {len(components):,}")
    
    # ========== 3. 문서 수집 ==========
    logger.log("")
    logger.log("3. 문서 수집 (중복 제거)")
    logger.log("-" * 50)
    
    bucket_docs: Dict[str, List[dict]] = defaultdict(list)
    seen_hashes: Set[str] = set()
    total_docs = 0
    
    for pair in all_pairs:
        pair_texts = pair.get('pair', ['', ''])
        authors = pair.get('authors', ['', ''])
        split = pair.get('_split', 'unknown')
        
        if len(pair_texts) < 2 or len(authors) < 2:
            continue
        
        for text, author in zip(pair_texts, authors):
            if not text or not author:
                continue
            
            total_docs += 1
            th = text_hash(text)
            
            if th in seen_hashes:
                continue
            seen_hashes.add(th)
            
            bucket_id = uf.find(author)
            bucket_docs[bucket_id].append({
                'bucket_id': bucket_id,
                'user_id': author,
                'text': text,
                'split': split,
                'doc_hash': th
            })
    
    logger.log(f"총 문서 (중복 포함): {total_docs:,}")
    logger.log(f"고유 문서: {len(seen_hashes):,}")
    logger.log(f"bucket 수: {len(bucket_docs):,}")
    
    # ========== 4. 필터링 ==========
    logger.log("")
    logger.log(f"4. 문서 {min_docs}개 이상 bucket 필터링")
    logger.log("-" * 50)
    
    filtered_docs = []
    filtered_buckets = {}
    
    for bucket_id, docs in bucket_docs.items():
        if len(docs) >= min_docs:
            filtered_buckets[bucket_id] = docs
            filtered_docs.extend(docs)
    
    logger.log(f"필터 전 bucket: {len(bucket_docs):,}")
    logger.log(f"필터 후 bucket: {len(filtered_buckets):,}")
    logger.log(f"필터 후 문서: {len(filtered_docs):,}")
    
    # ========== 5. CSV 저장 ==========
    logger.log("")
    logger.log("5. CSV 저장")
    logger.log("-" * 50)
    
    # 문서 CSV
    fieldnames = ['bucket_id', 'user_id', 'text', 'split', 'doc_hash']
    filtered_docs.sort(key=lambda x: (x['bucket_id'], x['doc_hash']))
    
    with open(docs_csv_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(filtered_docs)
    
    logger.log(f"{docs_csv_path}")
    logger.log(f"→ {len(filtered_docs):,} rows")
    
    # Author CSV
    bucket_author_rows = []
    for bucket_id, docs in filtered_buckets.items():
        connected_authors = components.get(bucket_id, {bucket_id})
        bucket_author_rows.append({
            'bucket_id': bucket_id,
            'doc_count': len(docs),
            'author_count': len(connected_authors),
            'authors': '|'.join(sorted(connected_authors))
        })
    
    bucket_author_rows.sort(key=lambda x: x['doc_count'], reverse=True)
    
    with open(authors_csv_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=['bucket_id', 'doc_count', 'author_count', 'authors'])
        writer.writeheader()
        writer.writerows(bucket_author_rows)
    
    logger.log(f"{authors_csv_path}")
    logger.log(f"→ {len(bucket_author_rows):,} buckets")
    
    # ========== 6. 요약 ==========
    logger.log("")
    logger.log("=" * 70)
    logger.log("6. 전처리 완료")
    logger.log("=" * 70)
    logger.log(f"[출력 파일]")
    logger.log(f"- {docs_csv_path} ({len(filtered_docs):,} 문서)")
    logger.log(f"- {authors_csv_path} ({len(filtered_buckets):,} buckets)")
    logger.log(f"[다음 단계]")
    logger.log(f"python 03_sample_buckets.py")
    logger.log("=" * 70)
    
    logger.save()


if __name__ == "__main__":
    print("")
    print("┌" + "─" * 68 + "┐")
    print("│" + "2단계: 전처리".ljust(67) + "│")
    print("├" + "─" * 68 + "┤")
    print("│" + f"입력: {len(INPUT_FILES)}개 파일".ljust(67) + "│")
    print("│" + f"출력: {OUTPUT_DIR}/{OUTPUT_DOCS_CSV}".ljust(67) + "│")
    print("│" + f"       {OUTPUT_DIR}/{OUTPUT_AUTHORS_CSV}".ljust(67) + "│")
    print("│" + f"필터: bucket당 최소 {MIN_DOCS_PER_BUCKET}개 문서".ljust(67) + "│")
    print("└" + "─" * 68 + "┘")
    print("")
    
    preprocess_for_profiling(
        input_files=INPUT_FILES,
        output_dir=OUTPUT_DIR,
        output_docs_csv=OUTPUT_DOCS_CSV,
        output_authors_csv=OUTPUT_AUTHORS_CSV,
        output_log=OUTPUT_LOG,
        min_docs=MIN_DOCS_PER_BUCKET
    )
