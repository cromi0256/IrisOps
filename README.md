# IrisOps
Iris 데이터셋을 기반으로 품종 분류, 이상치 탐지, 그리고 예측 결과에 대한 설명 가능성(XAI)을 제공하는 ML 웹 서비스입니다.

FastAPI 백엔드와 Streamlit 대시보드로 구성되어 있으며, 사용자는 웹 UI에서 4가지 피처 값을 입력해 실시간 예측 및 시각화된 설명 결과를 확인할 수 있습니다.

로컬 환경에서 테스팅 후 애플리케이션을 도커로 컨테이너화 하여 배포합니다.

하이퍼스케일러중 하나인 GCP의 서버리스 컴퓨팅을 사용하여, GitHub 저장소와 연동된 레포지트리로 배포(지속적 배포)합니다.

## Workflow
![image](https://github.com/cromi0256/IrisOps/blob/master/workflow.png)

### 아이리스(Iris) 품종별 대표 샘플 데이터 (단위: cm)

| 품종 (Target) | 꽃받침 길이 (`sepal length`) | 꽃받침 너비 (`sepal width`) | 꽃잎 길이 (`petal length`) | 꽃잎 너비 (`petal width`) | 비고 (데이터셋 인덱스) |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Setosa (0)** | **5.1** | **3.5** | **1.4** | **0.2** | 0번 샘플 (꽃잎이 매우 작음) |
| **Versicolor (1)** | **7.0** | **3.2** | **4.7** | **1.4** | 50번 샘플 (중간 크기 특성) |
| **Virginica (2)** | **6.3** | **3.3** | **6.0** | **2.5** | 100번 샘플 (꽃잎이 가장 크고 넓음) |

#### 특성 차이 요약
* **Setosa:** 꽃잎 길이(`1.4cm`)와 너비(`0.2cm`)가 다른 두 품종에 비해 압도적으로 작아 수치만으로도 쉽게 구별됩니다.
* **Versicolor & Virginica:** 꽃받침 크기는 비슷하지만, 일반적으로 **Virginica** 쪽이 꽃잎 길이(`5cm` 이상)와 너비(`2cm` 내외)가 더 큽니다.


---

## 주요 기능

1. **Iris 품종 분류 (Classification)**
   - 입력된 4개 피처(`sepal length`, `sepal width`, `petal length`, `petal width`)를 바탕으로 품종(`setosa`, `versicolor`, `virginica`)을 예측합니다.
2. **EBM Local Explanation 시각화**
   - 단일 예측 결과에 대해 각 피처가 예측에 기여한 정도를 `explain_local` 기반의 인터랙티브 Plotly 차트로 제공합니다.
3. **이상치 탐지 (Anomaly Detection)**
   - 입력 데이터가 학습 데이터 분포에서 벗어난 이상치(Outlier)인지 정상 범위(Inlier)인지 판별하고 이상치 점수(`score_samples`)를 제공합니다.
4. **SHAP Waterfall 플롯**
   - EBM 예측에 대한 SHAP 값을 계산하여 Waterfall 플롯 이미지로 제공합니다.

---

## 모델 카드 (Model Cards)

### 1. 분류 모델: Explainable Boosting Machine (EBM)
- **모델 유형**: `interpret.glassbox.ExplainableBoostingClassifier` (Glassbox GAM 기반 부스팅 모델)
- **학습 데이터**: `sklearn.datasets.load_iris` (Train/Test 8:2 분할, `stratify=iris.target`, `random_state=1000`)
- **주요 설정**: `interactions=0`, `random_state=1000`
- **입력 피처**: `sepal length (cm)`, `sepal width (cm)`, `petal length (cm)`, `petal width (cm)`
- **출력**: 예측 품종(`target`, `target_name`) 및 `explain_local` Plotly 시각화
- **성능 기준**: 테스트 세트 정확도(Accuracy) `0.85` 이상 검증 후 모델 저장

### 2. 이상치 탐지 모델: Isolation Forest
- **모델 유형**: `sklearn.ensemble.IsolationForest` (비지도 이상치 탐지 모델)
- **학습 데이터**: Iris 학습 세트 (`X_train`)
- **주요 설정**: `contamination=0.1`, `random_state=1000`
- **출력**:
  - `score`: `score_samples` 기반 이상치 점수
  - `is_anomaly`: 이상치 여부 (`-1`이면 이상치, `1`이면 정상)

### 3. 설명 모델: SHAP Explainer
- **모델 유형**: `shap.Explainer` (Model-agnostic / Permutation 기반 설명기)
- **대상 모델 및 배경 데이터**: `ebm.predict` 함수 및 `X_train`
- **출력**: 입력 샘플에 대한 `shap.plots.waterfall` 플롯 (PNG base64 인코딩)

---

## 코드 설명

### 1. 주요 패키지(pyproject.toml - dependencies):
1. `fastapi`: 파이썬 표준 타입 힌트(Type Hints)를 기반 웹 프레임워크
2. `interpret`: 머신러닝 모델의 해석 가능성(interpretability)과 설명 가능성(explainability)을 지원하는 오픈소스 파이썬 라이브러리
3. `scikit-learn`: 오픈소스 머신러닝 라이브러리
4. `shap`: 머신러닝 모델의 예측 결과에 각 특성(Feature)이 얼마나 기여했는지 계산하는 설명 가능한 인공지능(XAI) 기법
5. `streamlit`: 프론트엔드 지식 없이 파이썬 코드만으로 AI 웹 애플리케이션을 빠르게 구축할 수 있는 오픈소스 프레임워크
6. `uvicorn`: 파이썬 비동기 웹 애플리케이션을 실행하기 위한 초고속 ASGI(Asynchronous Server Gateway Interface) 웹 서버 구현체

### 2. 모델 설계
dev.ipynb 참조
```python
# 1. 데이터셋 로드
from sklearn.datasets import load_iris
iris = load_iris()

# 2. 데이터 분할
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(
    iris.data,
    iris.target,
    test_size=0.2,  # 전체 데이터 중 20%(30 samples)를 테스트 데이터 셋으로 나눔
    random_state=1000,  # 재현성을 위한 랜덤변수 고정
    stratify=iris.target,   # 타깃이 데이터셋에 고루 분배되게끔 분할
)

# 3. 모델 훈련
# 첫번째 모델 : 분류기
from interpret.glassbox import ExplainableBoostingClassifier
ebm = ExplainableBoostingClassifier(
    random_state=1000,
    interactions=0, # 다중 분류는 모델 해석에 있어 상호작용 변수는 계산하지 않음
    feature_names=iris.feature_names,   # iris 데이터는 numpy배열로 특성 이름이 없기에 수동으로 추가
)
ebm.fit(X_train, y_train)   # 모델 학습

# 두번째 모델 : 이상치 탐지
from sklearn.ensemble import IsolationForest
anomaly = IsolationForest(random_state=1000, contamination=0.1) # 정상치와 이상치를 구분짓는 임계치 설정
anomaly.fit(X_train)    # 모델 학습

# 세번째 모델 : SHAP해석
import shap
explainer = shap.Explainer(
    ebm.predict,    # 해석에 쓰일 모델
    X_train,    # 해석에 쓰일 데이터
    feature_names=iris.feature_names
)

# 모델 저장
import joblib
from pathlib import Path
models={
    "ebm":ebm,
    "anomaly":anomaly,
    "shap":explainer,
}   # 출력할 모델 정의

Path("models").mkdir(exist_ok=True)
for name, model in models.items():
    joblib.dump(model, f"models/{name}.joblib") # 학습된 모델을 파일로 저장해 재학습 없이 재사용
```

### 3. 웹 서비스 api 설계
app.py 참조
```python
# 1. FastAPI 애플리케이션의 핵심 인스턴스 생성 및 초기 설정 정의
def load_models(models_dir: Path = MODELS_DIR) -> dict[str, Any]:
    ...
    return loaded   # 모델 3종 로드

@asynccontextmanager
async def lifespan(_app: FastAPI):
    _models.clear() # 모델 초기화
    _models.update(load_models())   # 모델 불러오기
    yield
    _models.clear() # 리소스 정리

from fastapi import FastAPI
app = FastAPI(
    title="IrisOps API",
    description="Iris classification (EBM), anomaly detection (IsolationForest), and SHAP waterfall explanation API.",
    version="0.1.0",
    lifespan=lifespan,  # 앱이 시작될 때와 종료될 때 실행할 비동기 컨텍스트 매니저(lifespan)
)

# 2. API구현 
from pydantic import BaseModel
class IrisFeatures(BaseModel):  # 지정한 타입에 맞는 입력만을 받음
    sepal_length: float = Field(..., gt=0, le=20, description="sepal length (cm)")  # 0보다 크도 20보다 작아야 함
    sepal_width: float = Field(..., gt=0, le=20, description="sepal width (cm)")
    # ... 이하 생략
# waterfall 이미지는 전송 시 깨질 수 있으므로 인코딩과 디코딩을 거침

# 3. 서비스 구현
@app.post("/predict", response_model=PredictResponse)   # 입력을 받아 처리하는 predict 설계
def predict(features: IrisFeatures) -> PredictResponse:
    if not all(k in _models for k in ("ebm", "anomaly", "shap")):
        raise HTTPException(status_code=503, detail="Models are not loaded.")   # 모든 모델이 정상적으로 로드 되어야 함

    x = np.array(
        [
            [
                features.sepal_length,
                features.sepal_width,
                features.petal_length,
                features.petal_width,
            ]
        ],
        dtype=float,
    )   # 사용자의 입력을 받음

    ebm = _models["ebm"]
    anomaly = _models["anomaly"]
    explainer = _models["shap"]

    # 1. ebm 모델로 타깃을 예측 및 로컬 해석을 시각화
    target = int(ebm.predict(x)[0])
    local_explain_fig = ebm.explain_local(x).visualize(0)
    local_explain_plotly_json = local_explain_fig.to_json()

    # 2. 이상치 탐지 모델로 점수와 이상치 여부 출력
    score = float(anomaly.score_samples(x)[0])
    is_anomaly = bool(anomaly.predict(x)[0] == -1)

    # 3. shap 해석을 이미지로 출력
    shap_values = explainer(x)
    waterfall_b64 = _render_waterfall_base64(shap_values[0])

    return PredictResponse(
        ebm=EbmPrediction(
            target=target,
            target_name=IRIS_TARGET_NAMES[target],
            local_explain_plotly_json=local_explain_plotly_json,
        ),
        anomaly=AnomalyPrediction(
            score=score,
            is_anomaly=is_anomaly,
        ),
        shap=ShapPrediction(
            waterfall_plot_base64=waterfall_b64,
        ),
    )   # 최종적으로 predict는 이것을 리턴함
```

```bash
# 로컬 환경에서 서버 실행
uv run fastapi dev irisops/app.py
```

### 4. streamlit으로 프론트엔드 구현
web.py 참조
```python
# 1. API URL 정의
import os
API_URL = os.getenv("API_URL", "http://127.0.0.1:8000").rstrip("/") # 환경변수를 사용하되, 없으면 127.0.0.1:8000 사용

# 2. 입력값을 받는 UI
with st.sidebar:
    st.header("입력 피처 (iris.feature_names)")
    with st.form("iris_input_form"):
        sepal_length = st.slider(
            "sepal length (cm)", min_value=0.1, max_value=10.0, value=5.1, step=0.1
        )
        sepal_width = st.slider(
            "sepal width (cm)", min_value=0.1, max_value=10.0, value=3.5, step=0.1
        )
        petal_length = st.slider(
            "petal length (cm)", min_value=0.1, max_value=10.0, value=1.4, step=0.1
        )
        petal_width = st.slider(
            "petal width (cm)", min_value=0.1, max_value=10.0, value=0.2, step=0.1
        )
        submitted = st.form_submit_button("예측 실행", use_container_width=True)

# 3. 데이터 처리
if submitted:
    payload = {
        "sepal_length": sepal_length,
        "sepal_width": sepal_width,
        "petal_length": petal_length,
        "petal_width": petal_width,
    }
    try:
        with st.spinner("FastAPI 서버에서 예측을 수행하는 중..."):
            response = requests.post(f"{API_URL}/predict", json=payload, timeout=30)
            response.raise_for_status()
            result = response.json()
    except requests.RequestException as exc:
        st.error(f"API 요청에 실패했습니다 ({API_URL}/predict): {exc}")
        st.stop()   # try-except 구조로 예상치 못 한 코드 실패에 대처

# 4. 출력값 반환
col1, col2 = st.columns(2)

    with col1:  # 좌측에 EBM 로컬 해석(동적 그래픽)출력
        st.subheader("1. EBM 분류 결과")
        st.metric(
            label="예측 품종 (target)",
            value=f"{ebm['target_name']} ({ebm['target']})",
        )
        st.write("EBM Local Explanation")
        local_explain_fig = pio.from_json(ebm["local_explain_plotly_json"])
        st.plotly_chart(local_explain_fig, use_container_width=True)

    with col2:  # 우측에 이상치 모델과 SHAP 해석기의 결과 출력
        st.subheader("2. Anomaly 탐지 결과")
        st.metric(label="이상치 점수 (score_samples)", value=f"{anomaly['score']:.4f}")
        if anomaly["is_anomaly"]:
            st.warning("이상치(Outlier)로 탐지되었습니다. (예측값: -1)")
        else:
            st.success("정상 범위(Inlier) 데이터입니다. (예측값: 1)")

        st.subheader("3. SHAP Waterfall 플롯")
        image_bytes = base64.b64decode(shap_data["waterfall_plot_base64"])
        st.image(image_bytes, caption="SHAP Waterfall Plot", use_container_width=True)
```

```bash
# 터미널을 추가로 열어 웹 서비스를 구현
.venv\Scripts\streamlit.exe run src/irisops/web.py
```
이 단계에서 로컬 환경 배포 완성

### 5. 도커 컨테이너화
```Dockerfile
# 이미지 지정
FROM python:3.14-slim
# uv 설치
COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/
# 작업 디렉토리 설정
WORKDIR /app
# 환경변수 정의
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    MPLCONFIGDIR=/tmp/matplotlib \
    PATH="/app/.venv/bin:$PATH"
# 소스 복사 및 의존성 설치
COPY pyproject.toml uv.lock README.md ./
COPY src ./src

RUN uv sync --frozen --no-dev
# 네트워크 포트 개방(8000: api 구현; 8501: 웹 서비스 구현)
EXPOSE 8000 8501
# 최종적으로 아래의 코드를 실행
CMD ["sh", "-c", "uvicorn irisops.app:app --host 127.0.0.1 --port 8000 & exec streamlit run src/irisops/web.py --server.address 0.0.0.0 --server.port ${PORT:-8501}"]
# 단계 2,3 의 마지막 명령어로 컨테이너는 가상환경에서 서비스를 실행
```

docker-compose.yml
```yml
services:
  api:
    build: .
    container_name: irisops-api
    command: uvicorn irisops.app:app --host 0.0.0.0 --port 8000
    ports:
      - "8000:8000"
    healthcheck:
      test:
        [
          "CMD",
          "python",
          "-c",
          "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health')",
        ]
      interval: 10s
      timeout: 5s
      retries: 5
      start_period: 15s

  web:
    build: .
    container_name: irisops-web
    command: streamlit run src/irisops/web.py --server.address 0.0.0.0 --server.port 8501
    environment:
      - API_URL=http://api:8000
    ports:
      - "8501:8501"
    depends_on:
      api:
        condition: service_healthy
```
Dockerfile을 기반으로 API 백엔드(api)와 웹 프론트엔드(web)를 각각 독립된 컨테이너로 분리하여 의존성 순서로 실행하고 연결하는 구성

...유휴 상태에 cpu가 모두 꺼지는 서버리스에는 효과가 없다(콜드 스타팅)

### 6. 서버리스 컴퓨팅(Cloud Run)
하이퍼스케일러 중 하나인 GCP를 사용하여 원격 배포하는 과정:
1. 구글 클라우드 콘솔에 접속: https://console.cloud.google.com/
2. 프로젝트 정의 및 필요 api 활성화
3. `gcloud` 콘솔에 접근 / 또는 플랫폼 메인 메뉴의 Cloud Run에 접속
4. 배포 설정
```bash
gcloud run deploy irisops \
  --source . \
  --region asia-northeast3 \
  --memory 1Gi \
  --allow-unauthenticated
```
- 서비스 이름
- 소스 파일 저장소
- 리전(사용자와 가까울수록 유리하므로 서울로 설정)
- 메모리 할당
- public으로 공개하므로 모든 접근을 허용

5. 추가 사항
- CI/CD : 플랫폼 환경에서 gitHub와 연동하면 자동으로 CI/CD가 이루어짐
- 예산안과 상한을 설정하여 과도한 지출 방지
- 트래픽이 거의 없으므로 유휴 시 인스턴스를 모두 꺼 비용 절약
- [클라우드런 결제 정책](https://cloud.google.com/run/pricing?hl=ko)
