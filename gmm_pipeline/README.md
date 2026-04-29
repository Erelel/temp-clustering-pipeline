# GMM Pipeline

KMeans와 동일한 파생 변수/전처리 규칙으로 Gaussian Mixture Model 군집을 평가합니다.

## 구성

- main.py: 단일 파라미터(n_components, covariance_type) 실행
- component_evaluation.py: 컴포넌트 수와 covariance_type 탐색
- preprocessing.py: 결측 처리, 왜도 기반 log1p 판단, 파생 변수 생성
- modeling.py: GMM 학습 및 지표 계산
- visualization.py: 히스토그램/군집 산점도

## 실행

프로젝트 루트에서 실행:

```bash
python gmm_pipeline/main.py --csv mendeley_v5.csv --n-components 4 --covariance-type full
```

컴포넌트 범위 탐색:

```bash
python gmm_pipeline/component_evaluation.py --csv mendeley_v5.csv --k-min 2 --k-max 8
```

## 출력 지표

- silhouette: 높을수록 좋음
- davies_bouldin: 낮을수록 좋음
- BIC/AIC: 낮을수록 좋은 모델 복잡도 균형

실무에서는 silhouette/DBI와 함께 BIC를 같이 보고 최종 컴포넌트 수를 정하는 것이 안정적입니다.
