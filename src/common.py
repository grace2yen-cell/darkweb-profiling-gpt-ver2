"""
공통 유틸리티 및 설정
"""

import os
import hashlib
from typing import Dict, List, Set
from collections import defaultdict


# ========== 경로 설정 ==========
SRC_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(SRC_DIR)
DATA_DIR = os.path.join(ROOT_DIR, "data")
RESULTS_DIR = os.path.join(ROOT_DIR, "results")


# ========== 성향 스키마 ==========
# Topic (10개) - CoDA, DUTA-10K 데이터셋 기반
TOPIC_LABELS = [
    "drugs",        # 마약, 약물 (CoDA: Drugs)
    "hacking",      # 해킹, 익스플로잇 (CoDA: Hacking, DUTA: Hacking)
    "fraud",        # 사기, 스캠, 피싱 (CoDA: Fraud)
    "counterfeit",  # 위조품 (CoDA: Counterfeit)
    "data_leak",    # 데이터 유출 (DUTA: Personal)
    "malware",      # 악성코드 (DarkBERT: Leak site)
    "weapons",      # 무기 (CoDA: Weapons)
    "finance",      # 암호화폐, 카딩 (DUTA: Cryptocurrency, C.Credit Cards)
    "opsec",        # 보안, 익명성 (DUTA: Hosting & Software)
    "other"         # 기타
]

# Role (7개) - CTI 연구 기반
ROLE_LABELS = [
    "vendor",       # 판매자 (CTI: seller, vendor)
    "buyer",        # 구매자 (CTI: buyer)
    "sharer",       # 정보 공유자 (CTI: key hackers sharing)
    "seeker",       # 질문자
    "reviewer",     # 리뷰어
    "recruiter",    # 모집자
    "other"         # 기타
]


# ========== 유틸리티 함수 ==========
def text_hash(text: str) -> str:
    """텍스트 해시 (중복 체크용)"""
    return hashlib.md5(text.encode('utf-8')).hexdigest()[:16]


def mask_identifiers(text: str) -> str:
    """식별자 마스킹 (URL, IP, 지갑 주소 등)"""
    import re

    # URL
    text = re.sub(r'https?://\S+', '<URL>', text)
    text = re.sub(r'\b\w+\.onion\b', '<URL>', text)

    # IP 주소
    text = re.sub(r'\b\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}\b', '<IP>', text)

    # Bitcoin 주소 (1 또는 3 또는 bc1로 시작하는 26-35자)
    text = re.sub(r'\b[13][a-km-zA-HJ-NP-Z1-9]{25,34}\b', '<WALLET>', text)
    text = re.sub(r'\bbc1[a-zA-HJ-NP-Z0-9]{39,59}\b', '<WALLET>', text)

    # PGP 키
    text = re.sub(r'-----BEGIN PGP.*?-----END PGP.*?-----', '<PGP>', text, flags=re.DOTALL)

    return text


class UnionFind:
    """Union-Find (Disjoint Set) 자료구조"""

    def __init__(self):
        self.parent: Dict[str, str] = {}
        self.rank: Dict[str, int] = {}

    def find(self, x: str) -> str:
        if x not in self.parent:
            self.parent[x] = x
            self.rank[x] = 0
        if self.parent[x] != x:
            self.parent[x] = self.find(self.parent[x])  # Path compression
        return self.parent[x]

    def union(self, x: str, y: str) -> None:
        px, py = self.find(x), self.find(y)
        if px == py:
            return
        # Union by rank
        if self.rank[px] < self.rank[py]:
            px, py = py, px
        self.parent[py] = px
        if self.rank[px] == self.rank[py]:
            self.rank[px] += 1

    def get_components(self) -> Dict[str, Set[str]]:
        """각 루트별로 연결된 모든 노드를 반환"""
        components = defaultdict(set)
        for node in self.parent:
            root = self.find(node)
            components[root].add(node)
        return dict(components)

    def connected(self, x: str, y: str) -> bool:
        """두 노드가 같은 컴포넌트에 있는지 확인"""
        return self.find(x) == self.find(y)


# ========== 참고 논문 ==========
REFERENCES = """
성향 스키마 참고 논문:

[Topic 분류]
1. CoDA (NAACL 2022)
   - Jin et al., "Shedding New Light on the Language of the Dark Web"
   - 10개 카테고리: Drugs, Weapons, Finance, Hacking, Fraud, etc.
   - https://aclanthology.org/2022.naacl-main.412/

2. DUTA-10K
   - Al-Nabki et al., "DUTA: A Large-Scale Dark Web Dataset"
   - 25개 메인 클래스

3. DarkBERT (ACL 2023)
   - Jin et al., "DarkBERT: A Language Model for the Dark Side of the Internet"
   - Noteworthy Thread Detection, Ransomware Leak Site Detection

[Role 분류]
4. CTI Framework (ACM TOPS 2020)
   - Samtani et al., "Proactively Identifying Emerging Hacker Threats"
   - Vendor/Buyer 분류, Key Hackers 식별

5. Dark Web Marketplaces
   - Buyer/Seller 분류 알고리즘
   - Multihomers 개념
"""


if __name__ == "__main__":
    print("성향 스키마:")
    print(f"  Topic ({len(TOPIC_LABELS)}개): {', '.join(TOPIC_LABELS)}")
    print(f"  Role ({len(ROLE_LABELS)}개): {', '.join(ROLE_LABELS)}")
    print()
    print(REFERENCES)
