import os
import io
import csv

import requests
import streamlit as st
from requests.auth import HTTPBasicAuth

API_URL = os.getenv("API_URL", "http://localhost:8000").rstrip("/")
API_USER = os.getenv("API_USER", "student")
API_PASSWORD = os.getenv("API_PASSWORD", "change_me_before_use")
TIMEOUT = 120

st.set_page_config(page_title="RPSVision", page_icon="✊", layout="wide")
st.title("RPSVision")
st.caption("Классификация изображения: камень, ножницы или бумага")


def api_get(path):
    return requests.get(f"{API_URL}{path}", timeout=10)


def api_post(path, files, params=None):
    return requests.post(
        f"{API_URL}{path}",
        files=files,
        params=params or {},
        auth=HTTPBasicAuth(API_USER, API_PASSWORD),
        timeout=TIMEOUT,
    )


def show_api_error(response):
    try:
        body = response.json()
        message = body.get("error", {}).get("message", "Ошибка API")
        code = body.get("error", {}).get("code", "API_ERROR")
    except ValueError:
        message, code = "API вернул некорректный ответ.", "API_ERROR"
    st.error(f"{code}: {message} (HTTP {response.status_code})")


with st.sidebar:
    st.subheader("Состояние API")
    try:
        health_response = api_get("/health")
        health = health_response.json()
        if health_response.status_code == 503:
            st.warning("API доступен, но модель не загружена")
        elif health_response.ok and health.get("model_loaded"):
            st.success("API работает, модель загружена")
        else:
            st.error("API вернул неожиданный статус")
    except requests.RequestException as exc:
        st.error("Нет соединения с API")
        st.caption(str(exc))
    st.caption(f"Адрес API: {API_URL}")
    st.link_button("Открыть Swagger", f"{API_URL}/docs")

try:
    info_response = api_get("/info")
    info_response.raise_for_status()
    info = info_response.json()
    st.write("**Классы:**", ", ".join(info.get("classes", [])))
    st.write("**Размер входа:**", " × ".join(map(str, info.get("input_size", []))))
except requests.RequestException:
    st.warning("Информация о модели пока недоступна. Проверьте запуск API.")

st.divider()
mode = st.radio("Режим", ["Одно изображение", "Пакет изображений"], horizontal=True)

if mode == "Одно изображение":
    uploaded = st.file_uploader("Выберите изображение JPEG или PNG", type=["jpg", "jpeg", "png"])
    top_k = st.slider("Количество вариантов", min_value=1, max_value=3, value=3)

    if uploaded is None:
        st.info("Загрузите изображение, чтобы начать классификацию.")
    else:
        left, right = st.columns([1, 1])
        with left:
            st.image(uploaded, caption=uploaded.name, use_container_width=True)
        with right:
            if st.button("Распознать", type="primary"):
                with st.spinner("Модель анализирует изображение..."):
                    try:
                        uploaded.seek(0)
                        response = api_post(
                            "/predict",
                            files={"file": (uploaded.name, uploaded.getvalue(), uploaded.type or "application/octet-stream")},
                            params={"top_k": top_k},
                        )
                        if response.ok:
                            result = response.json()
                            st.success(f"Результат: {result['predicted_class']}")
                            st.metric("Уверенность модели", f"{result['confidence']:.1%}")
                            st.subheader("Альтернативные варианты")
                            st.dataframe(
                                [{"Класс": item["class"], "Уверенность": f"{item['confidence']:.1%}"}
                                 for item in result["top_k"]],
                                hide_index=True,
                                use_container_width=True,
                            )
                        else:
                            show_api_error(response)
                    except requests.RequestException as exc:
                        st.error(f"Ошибка соединения с API: {exc}")
else:
    uploaded_files = st.file_uploader(
        "Выберите до 20 изображений JPEG или PNG",
        type=["jpg", "jpeg", "png"],
        accept_multiple_files=True,
    )
    top_k = st.slider("Количество вариантов для каждого изображения", 1, 3, 3, key="batch_top_k")

    if not uploaded_files:
        st.info("Добавьте одно или несколько изображений. Максимум — 20 файлов.")
    elif len(uploaded_files) > 20:
        st.error("Можно загрузить не более 20 изображений за один раз.")
    else:
        st.write(f"Выбрано файлов: **{len(uploaded_files)}**")
        if st.button("Распознать все", type="primary"):
            files_payload = [
                ("files", (item.name, item.getvalue(), item.type or "application/octet-stream"))
                for item in uploaded_files
            ]
            with st.spinner("Обрабатываем пакет изображений..."):
                try:
                    response = api_post("/predict/batch", files=files_payload, params={"top_k": top_k})
                    if response.ok:
                        results = response.json()["predictions"]
                        rows = []
                        for result in results:
                            rows.append({
                                "filename": result["filename"],
                                "predicted_class": result["predicted_class"],
                                "confidence": result["confidence"],
                                "top_k": "; ".join(
                                    f"{item['class']} ({item['confidence']:.3f})"
                                    for item in result["top_k"]
                                ),
                            })
                        st.success(f"Обработано изображений: {len(rows)}")
                        st.dataframe(rows, use_container_width=True, hide_index=True)
                        output = io.StringIO()
                        writer = csv.DictWriter(output, fieldnames=list(rows[0].keys()))
                        writer.writeheader()
                        writer.writerows(rows)
                        st.download_button(
                            "Скачать результаты CSV",
                            data=output.getvalue().encode("utf-8-sig"),
                            file_name="rps_predictions.csv",
                            mime="text/csv",
                        )
                    else:
                        show_api_error(response)
                except requests.RequestException as exc:
                    st.error(f"Ошибка соединения с API: {exc}")
