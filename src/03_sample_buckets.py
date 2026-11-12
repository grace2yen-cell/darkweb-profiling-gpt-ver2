"""
3단계: Bucket 기준 샘플링
- 문서 수 많은 상위 bucket 선택
- 목표 문서 수: ~10,000개
- bucket 단위로 완전한 프로파일 유지
"""

import csv
import os
from collections import Counter
from datetime import datetime


# 입력 파일
INPUT_CSV = "results/profiling_docs.csv"

# 출력 파일
OUTPUT_CSV = "results/profiling_docs_sampled.csv"
OUTPUT_LOG = "results/03_sample_buckets_result.txt"

# 목표 문서 수
TARGET_DOCS = 10000

#######################################################################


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


def sample_by_bucket(input_csv, output_csv, output_log, target_docs):
    logger = Logger(output_log)

    logger.log("=" * 60)
    logger.log("3단계: Bucket 기준 샘플링")
    logger.log("=" * 60)
    logger.log(f"실행 시간: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    logger.log("")

    # 설정 출력
    logger.log("> 설정")
    logger.log("-" * 40)
    logger.log(f"[입력 파일] {input_csv}")
    logger.log(f"[출력 파일] {output_csv}")
    logger.log(f"[로그 파일] {output_log}")
    logger.log(f"[목표 문서] {target_docs:,}개")
    logger.log("")

    # 1. 데이터 로드
    logger.log("1. 데이터 로드")
    logger.log("-" * 40)
    with open(input_csv, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        docs = list(reader)
        fieldnames = reader.fieldnames

    logger.log(f"전체 문서: {len(docs):,}개")
    logger.log("")

    # 2. Bucket별 문서 수 계산
    logger.log("2. Bucket 분석")
    logger.log("-" * 40)
    bucket_counts = Counter(d['bucket_id'] for d in docs)
    logger.log(f"전체 bucket: {len(bucket_counts):,}개")
    logger.log(f"평균 문서/bucket: {len(docs) / len(bucket_counts):.1f}개")
    logger.log("")

    # 상위 10개 bucket
    logger.log("문서 많은 상위 10개 bucket:")
    for bucket_id, count in bucket_counts.most_common(10):
        logger.log(f"{bucket_id}: {count}개")
    logger.log("")

    # 3. 상위 bucket 선택 (목표 문서 수까지)
    logger.log(f"3. 상위 Bucket 선택 (목표: ~{target_docs:,}개)")
    logger.log("-" * 40)

    sorted_buckets = bucket_counts.most_common()
    selected_buckets = []
    total_docs = 0

    for bucket_id, count in sorted_buckets:
        if total_docs + count > target_docs:
            # 목표 초과 시 멈춤 (또는 포함할지 선택)
            # 여기서는 약간 초과해도 포함
            if total_docs < target_docs * 0.9:  # 90% 미만이면 포함
                selected_buckets.append(bucket_id)
                total_docs += count
            break
        selected_buckets.append(bucket_id)
        total_docs += count

    logger.log(f"선택된 bucket: {len(selected_buckets):,}개")
    logger.log(f"선택된 문서: {total_docs:,}개")
    logger.log("")

    # 4. 필터링
    logger.log("4. 문서 필터링")
    logger.log("-" * 40)
    selected_set = set(selected_buckets)
    filtered_docs = [d for d in docs if d['bucket_id'] in selected_set]
    logger.log(f"필터링 후 문서: {len(filtered_docs):,}개")
    logger.log("")

    # 5. 저장
    logger.log("5. CSV 저장")
    logger.log("-" * 40)
    with open(output_csv, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(filtered_docs)

    logger.log(f"{output_csv}")
    logger.log(f"→ {len(filtered_docs):,} rows")
    logger.log("")

    # 6. 요약
    logger.log("=" * 60)
    logger.log("> 샘플링 완료")
    logger.log("=" * 60)
    logger.log(f"[입력] {len(docs):,}개 문서, {len(bucket_counts):,} buckets")
    logger.log(f"[출력] {len(filtered_docs):,}개 문서, {len(selected_buckets):,} buckets")
    logger.log("")
    logger.log("> 다음 단계:")
    logger.log("python 04_label_docs.py")
    logger.log("=" * 60)

    logger.save()

    return len(filtered_docs), len(selected_buckets)


if __name__ == "__main__":
    print("")
    print("┌" + "─" * 58 + "┐")
    print("│" + "3단계: Bucket 기준 샘플링".ljust(57) + "│")
    print("├" + "─" * 58 + "┤")
    print("│" + f" 입력: {INPUT_CSV}".ljust(57) + "│")
    print("│" + f" 출력: {OUTPUT_CSV}".ljust(57) + "│")
    print("│" + f" 목표: {TARGET_DOCS:,}개 문서".ljust(57) + "│")
    print("└" + "─" * 58 + "┘")
    print("")

    sample_by_bucket(INPUT_CSV, OUTPUT_CSV, OUTPUT_LOG, TARGET_DOCS)
