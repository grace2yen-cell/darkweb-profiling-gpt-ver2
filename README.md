# 다크웹 사용자 성향 프로파일링 (LLM 기반)

다크웹 포럼 게시글을 **작성자(사용자) 단위로 묶고**, 각 게시글을 GPT로 **주제(Topic) · 역할(Role) · 문체(Style)** 세 가지 기준으로 분류한 뒤, 사용자별로 집계해서 **"이 사용자는 어떤 성향의 사람인가"** 를 프로파일로 만드는 연구용 파이프라인입니다.

사이버 위협 인텔리전스(CTI) 관점에서, 수많은 다크웹 사용자 중 누가 판매자이고 누가 정보 공유자인지, 한 가지 주제에 집중하는지 여러 분야에서 활동하는지를 자동으로 파악하는 것이 목표입니다.

---

## 한눈에 보기

```
저자 검증 데이터셋 (pair 형식 jsonl, 약 68만 쌍)
        │
        ▼  ① 분석        같은 작성자끼리 묶었을 때 사용자/문서 분포 확인
        ▼  ② 전처리      작성자별 문서 모으기 + 중복 제거 + 문서 10개 이상 사용자만
        ▼  ③ 샘플링      문서가 많은 상위 사용자부터 약 1만 문서 선택
        ▼  ④ 라벨링      GPT(gpt-4o-mini)로 문서마다 Topic / Role / Style 분류
        ▼  ⑤ 집계        사용자별 대표 성향 + 다양성(엔트로피) + 유형 해석
        │
        ▼
사용자 프로파일 (user_profiles.csv)
```

예를 들어 최종 결과는 이런 식으로 나옵니다.

```
[2] user_A
    문서: 1799개
    성향: opsec / sharer / cautious
    엔트로피: topic=2.10, role=0.55, style=1.86
    ---
    > 보안 전문가/정보 공유자
    [주제] 다양한 주제 활동 (주로 opsec)
    [역할] 주로 정보 공유자, 가끔 다른 역할
    [스타일] 상황에 따라 톤 변화 (주로 신중한/조심스러운)
```

---

## 왜 이런 구조인가

### 입력 데이터의 특징
사용한 데이터는 [**VeriDark**](https://github.com/bit-ml/VeriDark) 벤치마크(Manolache et al., NeurIPS 2022 Datasets and Benchmarks)의 다크웹 **저자 검증(Authorship Verification)** 데이터셋입니다. VeriDark에는 DarkReddit+, SilkRoad1, Agora 세 가지 저자 검증 데이터셋이 있습니다. 이 프로젝트의 pair 수(train 614,656 / val 34,300 / test 32,255)는 논문 Table 1의 **SilkRoad1**(Silk Road 마켓 포럼 게시글) 수치와 일치합니다.

문서가 사용자별로 정리돼 있지 않고, 아래처럼 "두 글이 같은 사람이 쓴 것인가?"를 묻는 **쌍(pair)** 형태입니다.

```json
{"id": "...", "same": true, "authors": ["user_A", "user_A"], "pair": ["글 A", "글 B"]}
```

- `same`: 두 글의 작성자가 같은지 여부
- `authors`: 각 글의 (익명화된) 작성자 ID
- `pair`: 두 글의 본문

같은 글이 여러 쌍에 반복해서 등장하기 때문에(전체 136만 건 중 고유 문서는 약 36만 건), 사용자 프로파일을 만들려면 **쌍을 풀어서 작성자별로 문서를 다시 모으고 중복을 제거**하는 작업이 먼저 필요합니다.

### 사용자 묶기 (Union-Find)
`same=true`인 쌍의 두 작성자 ID를 Union-Find로 연결해 하나의 사용자 그룹(코드에서는 **bucket**)으로 만듭니다. bucket ID는 그룹의 대표 작성자 ID입니다.

> 참고: 현재 데이터셋에서는 `same=true`인 쌍의 두 작성자 ID가 항상 동일해서, 실제로 서로 다른 ID가 합쳐지는 경우는 없었습니다 (고유 작성자 30,206명 = bucket 30,206개). 즉 이 데이터에서는 bucket = 작성자 ID입니다. 다른 데이터셋에서 별칭(alias)이 연결되는 경우를 위해 로직을 남겨둔 것입니다.

### 성향 3차원 스키마

| 차원 | 질문 | 라벨 |
|---|---|---|
| **Topic** (10개) | 무엇에 대한 글인가? | drugs, hacking, fraud, counterfeit, data_leak, malware, weapons, finance, opsec, other |
| **Role** (7개) | 작성자가 무엇을 하려는가? | vendor(판매자), buyer(구매자), sharer(정보 공유자), seeker(질문자), reviewer(리뷰어), recruiter(모집자), other |
| **Style** (6개) | 어떤 태도로 말하는가? | professional, casual, aggressive, cautious, newbie, other |

- Topic은 CoDA(Jin et al., NAACL 2022)와 DUTA(Al Nabki et al., EACL 2017; DUTA-10K는 Al-Nabki et al., ESWA 2019)의 다크웹 분류 체계를 참고해 포럼 게시글에 맞게 재구성했습니다. CoDA의 10개 카테고리를 그대로 쓴 것이 아니며, data_leak·opsec은 본 연구에서 추가한 라벨입니다.
- Role은 CTI 연구의 문제의식(포럼 내 행위자 식별)을 참고해 본 연구에서 정의했습니다.
- Style은 다크웹 전용 학술 스키마가 없어서, 감성 분석 개념을 다크웹 맥락에 맞게 본 연구에서 정의했습니다.

### 다양성 지표 (Shannon 엔트로피)
사용자별로 라벨이 얼마나 고르게 퍼져 있는지를 `H = -Σ p·log₂p` 로 계산합니다.

| 값 | 의미 |
|---|---|
| < 0.5 | 거의 한 가지 (90% 이상 하나의 라벨) |
| 0.5 ~ 1.0 | 주 라벨 + 약간의 다른 라벨 |
| 1.0 ~ 2.0 | 2~4개 라벨에 분산 |
| > 2.0 | 4개 이상 라벨에 고르게 분포 |

예: Topic 엔트로피가 낮고 Role이 vendor면 "특정 품목 전문 판매자", Topic 엔트로피가 높고 Role이 sharer면 "다방면 정보 공유자"로 해석합니다.

---

## 단계별 상세

### ① `src/01_analyze_dataset.py` — 데이터셋 분석
train/val/test 세 파일을 합쳐서 기본 통계를 냅니다. 파일을 쓰지 않고 로그만 남깁니다.
- `same=true/false` 비율
- Union-Find 결과 사용자(bucket) 수
- 중복 제거 전후 문서 수
- 사용자별 문서 수 분포 (1개, 2-4개, …, 100개 이상)
- 문서 10개 이상 사용자 수와, 그 문서를 전부 라벨링할 때의 예상 API 시간·비용

### ② `src/02_preprocess.py` — 전처리
- 쌍을 풀어 각 문서를 작성자의 bucket에 배정합니다.
- 본문 md5 해시(앞 16자리)로 **처음 등장한 문서만** 남겨 중복을 제거합니다.
- 문서가 `MIN_DOCS_PER_BUCKET`(기본 10)개 이상인 사용자만 남깁니다. 문서가 너무 적으면 성향을 판단하기 어렵기 때문입니다.
- 출력: `profiling_docs.csv`(문서), `profiling_bucket_authors.csv`(bucket–작성자 매핑)

### ③ `src/03_sample_buckets.py` — 샘플링
전체(약 30만 문서)를 모두 GPT로 라벨링하면 시간과 비용이 크므로, **문서가 많은 사용자부터** 차례로 골라 목표 문서 수(`TARGET_DOCS`, 기본 10,000)까지 담습니다. 사용자 단위로 통째로 넣기 때문에 한 사용자의 문서가 중간에 잘리지 않습니다.
- 출력: `profiling_docs_sampled.csv`

### ④ `src/04_label_docs.py` — GPT 라벨링
- 문서마다 OpenAI API(`gpt-4o-mini`, temperature 0)를 호출해 `{"topic", "role", "style", "confidence"}` JSON을 받습니다.
- 프롬프트는 차원마다 판단 방법을 따로 설명하고, 엄격한 규칙 대신 "참고 신호"와 few-shot 예시를 주며, 키워드보다 전체 문맥을 보도록 지시합니다. 본문은 2,000자까지만 보냅니다.
- 스키마에 없는 값이 오면 `other`로 보정합니다.
- **이어서 처리**: 다시 실행하면 이미 성공한 문서는 건너뛰고, 에러가 났던 문서만 다시 처리합니다.
- **Rate Limit 관리**: 요청 사이 0.5초 대기, 500개마다 중간 저장 후 30분 휴식.
- 출력: `doc_labels.csv`

### ⑤ `src/05_aggregate_profiles.py` — 사용자 집계
- 사용자별로 Topic/Role/Style의 최빈값(대표 성향), 비율 분포, 엔트로피, 평균 confidence를 계산합니다.
- 대표 성향과 엔트로피 조합으로 사용자 유형을 붙입니다 (전문 판매자, 보안 전문가/정보 공유자, 다방면 정보 공유자, 정보 탐색자 등 12가지).
- 출력: `user_profiles.csv`, 상위 10명 해석이 담긴 로그

### `src/common.py`
경로, Topic/Role 라벨, Union-Find, 텍스트 해시, 식별자 마스킹(URL/IP/지갑 주소/PGP) 함수와 참고 논문 목록을 모아둔 파일입니다. 4단계 스크립트는 이 파일의 마스킹 함수를 불러와 쓰고, 나머지 스크립트는 필요한 것을 각자 정의해서 씁니다.

---

## 실행 결과 요약 (2025-12 실행)

| 항목 | 값 |
|---|---|
| 전체 pair | 681,211 (train 614,656 / val 34,300 / test 32,255) |
| 고유 작성자 | 30,206 |
| 고유 문서 (중복 제거 후) | 360,248 |
| 문서 10개 이상 사용자 | 6,449명, 299,170 문서 |
| 샘플링 결과 | 상위 6명, 9,117 문서 |
| 라벨링 | 9,117건 전부 성공 (gpt-4o-mini) |

**문서 단위 라벨 분포 (9,117건)**
- Topic: other 28.7%, opsec 27.6%, drugs 24.1%, finance 11.5%, 나머지 각 3% 이하
- Role: sharer 71.2%, other 9.0%, seeker 8.5%, reviewer 5.6%, vendor 4.4%
- Style: casual 55.1%, cautious 28.0%, professional 8.1%, aggressive 7.4%

**사용자 단위 (6명)**: 6명 모두 대표 역할이 sharer였고, 2명은 opsec 중심의 "보안 전문가/정보 공유자", 4명은 "다방면 정보 공유자"로 분류됐습니다. 평균 엔트로피는 Topic 2.07, Role 1.19, Style 1.41입니다.

> 샘플링을 "문서가 가장 많은 사용자 순"으로 했기 때문에, 이 결과는 포럼에서 가장 활발한 소수 사용자의 성향입니다. 전체 사용자 분포를 대표하지는 않습니다.

---

## 폴더 구조

```
.
├── README.md
├── requirements.txt          # pip 설치용
├── env.yml                   # conda 환경 (darkweb-profiling)
├── 실험설계_가이드.md         # 실험 설계 상세 문서 (프롬프트 원문, 출력 포맷, 해석 기준)
├── api_test.py               # OPENAI_API_KEY 환경변수 설정 여부 확인용
├── data/
│   └── raw/                  # 원본 jsonl (저장소에 포함하지 않음)
└── src/
    ├── common.py
    ├── 01_analyze_dataset.py
    ├── 02_preprocess.py
    ├── 03_sample_buckets.py
    ├── 04_label_docs.py
    ├── 05_aggregate_profiles.py
    └── results/              # 각 단계 결과 (로그 txt + CSV)
```

### 결과 파일

| 파일 | 단계 | 내용 | 저장소 포함 |
|---|---|---|---|
| `01_analysis_result.txt`, `02_preprocess_result.txt`, `04_labeling_result.txt` | 1, 2, 4 | 실행 로그 (통계만) | O |
| `03_sample_buckets_result.txt`, `05_aggregate_result.txt` | 3, 5 | 실행 로그 (작성자 ID 포함) | X |
| `profiling_docs.csv` | 2 | 문서 10개 이상 사용자의 전체 문서 (`bucket_id, user_id, text, split, doc_hash`) | X |
| `profiling_bucket_authors.csv` | 2 | bucket별 문서 수와 연결된 작성자 ID | X |
| `profiling_docs_sampled.csv` | 3 | 샘플링된 문서 (원문 포함) | X |
| `doc_labels.csv` | 4 | 문서별 라벨 (`bucket_id, doc_hash, topic, role, style, confidence, error`) | X |
| `user_profiles.csv` | 5 | 최종 사용자 프로파일 | X |

원문 텍스트나 작성자 ID가 들어 있는 결과 파일은 저장소에 포함하지 않습니다. 원본 데이터가 있으면 1~3단계와 5단계는 다시 실행해서 같은 파일을 만들 수 있고, 4단계(`doc_labels.csv`)는 API를 다시 호출해야 합니다. README의 예시 출력과 가이드 문서의 `user_A` 등은 실제 ID가 아닌 예시 값입니다.

---

## 실행 방법

### 1. 환경 준비

```bash
# conda
conda env create -f env.yml
conda activate darkweb-profiling

# 또는 pip
pip install -r requirements.txt
```

### 2. 데이터 배치
아래 세 파일을 `data/raw/`에 넣습니다.

```
data/raw/darknet_authorship_verification_train_nodupe_anon.jsonl
data/raw/darknet_authorship_verification_val_nodupe_anon.jsonl
data/raw/darknet_authorship_verification_test_nodupe_anon.jsonl
```

**데이터 출처:** VeriDark 벤치마크의 SilkRoad1 저자 검증 데이터셋
- 논문: Manolache et al., "VeriDark: A Large-Scale Benchmark for Authorship Verification on the Dark Web", NeurIPS 2022 Datasets and Benchmarks Track ([arXiv:2207.03477](https://arxiv.org/abs/2207.03477))
- 데이터: https://github.com/bit-ml/VeriDark/tree/master/datasets
- VeriDark 데이터는 오남용 우려 때문에 **이용 신청 후 승인을 받아야** 받을 수 있습니다. 이 저장소는 원본 데이터를 포함하지 않으며 재배포하지 않습니다. 사용 조건은 VeriDark 저장소의 안내를 따르세요.

### 3. API 키 설정 (4단계에만 필요)

```bash
# macOS / Linux
export OPENAI_API_KEY='your-api-key'

# Windows PowerShell
$env:OPENAI_API_KEY='your-api-key'
```

키를 코드나 IDE 설정 파일에 직접 넣지 마세요. `.idea/`는 `.gitignore`에 포함돼 있습니다.

### 4. 단계별 실행

> 모든 스크립트의 경로가 `src/` 기준이므로 **`src/` 폴더 안에서** 실행합니다.

```bash
cd src
python 01_analyze_dataset.py      # → src/results/01_analysis_result.txt
python 02_preprocess.py           # → src/results/profiling_docs.csv 등
python 03_sample_buckets.py       # → src/results/profiling_docs_sampled.csv
python 04_label_docs.py           # → src/results/doc_labels.csv  (장시간 소요)
python 05_aggregate_profiles.py   # → src/results/user_profiles.csv
```

각 단계의 설정(최소 문서 수, 목표 문서 수, 모델, 딜레이, 테스트 개수 등)은 스크립트 상단의 상수로 바꿀 수 있습니다.

### 4단계 소요 시간과 비용
- 비용: gpt-4o-mini 기준 문서당 약 $0.0002 (1만 문서 약 $2)
- 시간: 500개마다 30분씩 쉬는 구조라 1만 문서에 약 14시간입니다. 실제 실행에서는 Rate Limit 에러 때문에 하루 반 정도 걸렸습니다.
- 처음에는 `TEST_RUN = 100` 처럼 일부만 돌려 프롬프트와 결과를 확인한 뒤 전체를 실행하는 것을 권합니다.

---

## 연구 윤리 및 주의사항
- 원본 데이터의 작성자 ID는 `user` + 숫자 형태로 익명화돼 있습니다.
- 이 저장소에는 다크웹 게시글 원문과 문서별 라벨 파일을 포함하지 않습니다 (통계 로그만 포함).
- 현재 코드는 API 호출 전에 URL, IP, 비트코인 지갑 주소, PGP 블록을 마스킹합니다. 단, 위 실행 결과(2025-12)는 마스킹을 적용하기 전에 얻은 것입니다.
- 이 코드는 위협 인텔리전스 연구 목적으로 작성되었으며, 결과의 사용자 유형 해석은 LLM 라벨에 기반한 추정입니다. 개별 사용자에 대한 단정적 판단 근거로 사용해서는 안 됩니다.

## 참고 문헌

**데이터셋**
- Manolache, A., Brad, F., Barbalau, A., Ionescu, R. T., & Popescu, M. "VeriDark: A Large-Scale Benchmark for Authorship Verification on the Dark Web", NeurIPS 2022 Datasets and Benchmarks Track. [arXiv:2207.03477](https://arxiv.org/abs/2207.03477)

```bibtex
@inproceedings{manolache2022veridark,
  title     = {VeriDark: A Large-Scale Benchmark for Authorship Verification on the Dark Web},
  author    = {Manolache, Andrei and Brad, Florin and Barbalau, Antonio and Ionescu, Radu Tudor and Popescu, Marius},
  booktitle = {Advances in Neural Information Processing Systems 35 (NeurIPS 2022) Datasets and Benchmarks Track},
  year      = {2022},
  eprint    = {2207.03477},
  archivePrefix = {arXiv}
}
```

**성향 스키마 근거**

- Jin, Y., Jang, E., Lee, Y., Shin, S., & Chung, J.-W. "Shedding New Light on the Language of the Dark Web" (CoDA), NAACL 2022, pp. 5621–5637. https://aclanthology.org/2022.naacl-main.412/
- Al Nabki, M. W., Fidalgo, E., Alegre, E., & de Paz, I. "Classifying Illegal Activities on Tor Network Based on Web Textual Contents" (DUTA), EACL 2017, pp. 35–43. https://aclanthology.org/E17-1004
- Al-Nabki, M. W., Fidalgo, E., Alegre, E., & Fernández-Robles, L. "ToRank: Identifying the Most Influential Suspicious Domains in the Tor Network" (DUTA-10K), Expert Systems with Applications 123, pp. 212–226, 2019. https://doi.org/10.1016/j.eswa.2019.01.029

**관련 연구**

- Jin, Y., Jang, E., Cui, J., Chung, J.-W., Lee, Y., & Shin, S. "DarkBERT: A Language Model for the Dark Side of the Internet", ACL 2023, pp. 7515–7533. https://aclanthology.org/2023.acl-long.415/
- Samtani, S., Zhu, H., & Chen, H. "Proactively Identifying Emerging Hacker Threats from the Dark Web: A Diachronic Graph Embedding Framework (D-GEF)", ACM Transactions on Privacy and Security 23(4), Article 21, 2020. https://doi.org/10.1145/3409289

더 자세한 실험 설계(프롬프트 원문, 출력 포맷, 유형 분류 기준)는 [`실험설계_가이드.md`](실험설계_가이드.md)를 참고하세요.
