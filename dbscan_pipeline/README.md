# DBSCAN Pipeline

KMeans 파이프라인과 동일한 파생 변수/전처리 규칙을 사용해 DBSCAN 군집을 평가합니다.

## 구성

- main.py: 단일 파라미터(eps, min_samples) 실행
- eps_min_samples_evaluation.py: eps/min_samples 격자 탐색
- preprocessing.py: 결측 처리, 왜도 기반 log1p 판단, 파생 변수 생성
- modeling.py: DBSCAN 학습 및 지표 계산
- visualization.py: 히스토그램/군집 산점도

## 실행

프로젝트 루트에서 실행:

```bash
python dbscan_pipeline/main.py --csv mendeley_v5.csv --eps 0.12 --min-samples 10
```

격자 탐색:

```bash
python dbscan_pipeline/eps_min_samples_evaluation.py --csv mendeley_v5.csv
```

## 출력 지표

- silhouette: 높을수록 좋음
- davies_bouldin: 낮을수록 좋음
- noise_ratio: 낮을수록 해석이 쉬움(단, 데이터 특성에 따라 noise 허용 가능)

참고: DBSCAN은 noise 라벨(-1)을 만들 수 있어 silhouette/DBI는 non-noise 샘플 기준으로 계산됩니다.
