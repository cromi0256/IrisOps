import base64
import os

import requests
import streamlit as st

API_URL = os.getenv("API_URL", "http://127.0.0.1:8000").rstrip("/")

st.set_page_config(page_title="IrisOps", page_icon="🌸", layout="wide")
st.title("IrisOps ML Prediction Dashboard")
st.caption("Iris 품종 분류(EBM), 이상치 탐지(IsolationForest), SHAP Waterfall 설명")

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
        st.stop()

    ebm = result["ebm"]
    anomaly = result["anomaly"]
    shap_data = result["shap"]

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("1. EBM 분류 결과")
        st.metric(
            label="예측 품종 (target)",
            value=f"{ebm['target_name']} ({ebm['target']})",
        )
        st.write("클래스별 예측 확률 (`predict_proba`)")
        st.bar_chart(ebm["probabilities"])
        st.dataframe(
            [
                {"품종": name, "확률": round(prob, 4)}
                for name, prob in ebm["probabilities"].items()
            ],
            use_container_width=True,
            hide_index=True,
        )

    with col2:
        st.subheader("2. Anomaly 탐지 결과")
        st.metric(label="이상치 점수 (score_samples)", value=f"{anomaly['score']:.4f}")
        if anomaly["is_anomaly"]:
            st.warning("이상치(Outlier)로 탐지되었습니다. (예측값: -1)")
        else:
            st.success("정상 범위(Inlier) 데이터입니다. (예측값: 1)")

        st.subheader("3. SHAP Waterfall 플롯")
        image_bytes = base64.b64decode(shap_data["waterfall_plot_base64"])
        st.image(image_bytes, caption="SHAP Waterfall Plot", use_container_width=True)
else:
    st.info("왼쪽 사이드바에서 피처 값을 입력한 뒤 **예측 실행**을 클릭하세요.")
