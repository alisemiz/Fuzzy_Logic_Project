"""FuzzyLab educational interface for the frozen paper-aligned models."""

from __future__ import annotations

import hashlib
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

from src.app_results import load_experiment_results
from src.features import _build_logits_model
from src.inference_bundle import DATASETS, MODELS, file_sha256, load_model_bundle, verify_model_bundle
from src.live_inference import ImageInputError, predict_uploaded_image

PROJECT_DIR = Path(__file__).resolve().parent
BUNDLE_PATH = PROJECT_DIR / "models" / "FuzzyLab_models_seed0.zip"
RESULTS_PATH = PROJECT_DIR / "assets" / "Fuzzy_Pro_results_paper_aligned_offspring_mutation.zip"
DATASET_LABELS = {
    "DB1": "Göğüs röntgeni · 3 sınıf",
    "DB2": "Beyin MR görüntüsü · 2 sınıf",
}


st.set_page_config(
    page_title="FuzzyLab | Görüntü sınıflandırma demosu",
    page_icon="🧬",
    layout="wide",
    initial_sidebar_state="expanded",
)


st.markdown(
    """
    <style>
      :root { --ink:#172b4d; --muted:#62748a; --teal:#0f8b8d; --blue:#3267d6; --line:#dce6f0; }
      .stApp { background: radial-gradient(ellipse at 8% 0%, #e8f5f5 0%, transparent 33%), #f5f8fc; }
      [data-testid="stHeader"] { background: transparent; }
      .block-container { padding-top: 2rem; padding-bottom: 3.5rem; max-width: 1320px; }
      html, body, [class*="css"] { font-family: 'Aptos', 'Segoe UI', sans-serif; color: var(--ink); }
      h1, h2, h3 { font-family: 'Aptos Display', 'Segoe UI', sans-serif !important; color: var(--ink); }
      .hero { position:relative; overflow:hidden; padding:30px 34px; border-radius:24px;
        background:linear-gradient(115deg,#102d4e 0%,#14566d 62%,#168c89 100%); color:#fff;
        box-shadow:0 18px 42px rgba(20,57,82,.17); margin-bottom:22px; }
      .hero:after { content:'🧬'; position:absolute; right:5%; top:-48px; font-size:190px; opacity:.09; transform:rotate(-15deg); }
      .hero-kicker { text-transform:uppercase; letter-spacing:.15em; font-size:11px; font-weight:700; color:#a7e8e3; }
      .hero h1 { color:#fff !important; font-size:clamp(28px,4vw,42px); margin:8px 0 6px; }
      .hero p { color:#d7e7ef; max-width:780px; margin:0; font-size:15px; line-height:1.6; }
      .pill { display:inline-block; margin-top:16px; margin-right:8px; padding:6px 11px; border-radius:999px;
        border:1px solid rgba(255,255,255,.27); background:rgba(255,255,255,.11); color:#effafa; font-size:12px; }
      .section-label { color:#72859a; text-transform:uppercase; letter-spacing:.13em; font-size:11px; font-weight:700; margin:4px 0 7px; }
      .section-title { font:700 22px 'Aptos Display','Segoe UI',sans-serif; color:var(--ink); margin:0 0 12px; }
      .surface { background:#fff; border:1px solid var(--line); border-radius:18px; padding:18px 20px; box-shadow:0 7px 22px rgba(21,50,77,.045); }
      .result-card { background:#fff; border:1px solid var(--line); border-radius:18px; padding:20px; height:100%; box-shadow:0 8px 24px rgba(21,50,77,.055); }
      .result-top { display:flex; align-items:center; justify-content:space-between; border-bottom:1px solid #edf1f6; padding-bottom:13px; margin-bottom:14px; }
      .result-name { color:var(--ink); font:700 18px 'Aptos Display','Segoe UI',sans-serif; }
      .result-tag { color:#527081; background:#edf7f7; border:1px solid #d6eeee; border-radius:999px; padding:5px 9px; font-size:11px; font-weight:700; }
      .class-name { color:var(--teal); font:800 22px 'Aptos Display','Segoe UI',sans-serif; margin:3px 0 12px; }
      .score-label { color:var(--muted); font-size:12px; margin-top:9px; }
      .score { color:var(--ink); font:700 20px 'Aptos Display','Segoe UI',sans-serif; }
      .fine { font-size:12px; color:var(--muted); line-height:1.55; }
      .step-number { color:#0f8b8d; font:800 12px 'Aptos Display','Segoe UI',sans-serif; letter-spacing:.08em; }
      div[data-testid="stFileUploader"] section { border:1px dashed #9cb7c8; background:#fbfdff; border-radius:16px; }
      div.stButton > button[kind="primary"] { border:0; background:linear-gradient(100deg,#0f8b8d,#3267d6); border-radius:12px; font-weight:700; min-height:48px; }
      div.stButton > button[kind="primary"]:hover { border:0; filter:brightness(1.05); }
      [data-testid="stSidebar"] { background:#f0f5fa; border-right:1px solid #e1eaf2; }
      [data-testid="stMetric"] { background:#f8fafc; padding:12px 14px; border-radius:12px; border:1px solid #edf1f5; }
      .footer-note { border-top:1px solid var(--line); padding-top:16px; margin-top:28px; color:#718398; font-size:12px; }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner=False)
def get_densenet_model():
    """Load ImageNet weights once per Streamlit process."""
    return _build_logits_model(weights="imagenet")


@st.cache_resource(show_spinner=False)
def get_application_models(bundle_path: str, bundle_digest: str):
    """Check the package fixtures, then keep both dataset bundles in memory."""
    del bundle_digest  # Included in the cache key so replacing the ZIP invalidates this cache.
    bundle = Path(bundle_path)
    fixture_report = verify_model_bundle(bundle)
    models = {dataset: load_model_bundle(bundle, dataset) for dataset in DATASETS}
    return models, fixture_report


@st.cache_data(show_spinner=False)
def get_experiment_results(results_path: str, bundle_path: str, results_digest: str, bundle_digest: str):
    """Reload the measured tables if either ZIP changes."""
    del results_digest, bundle_digest
    return load_experiment_results(Path(results_path), Path(bundle_path))


def show_footer() -> None:
    st.markdown(
        '<div class="footer-note">Yüklenen görüntü bu yerel uygulamada işlenir. Eğitim amaçlı araştırma demosudur; klinik tanı, tedavi kararı veya sağlık profesyoneli değerlendirmesinin yerine geçmez. Ham skorlar olasılık ya da güven yüzdesi değildir.</div>',
        unsafe_allow_html=True,
    )


def show_results_page() -> None:
    st.markdown('<div class="section-label">GERÇEK VERİ · BEŞ SEED</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-title">Deney sonuçları</div>', unsafe_allow_html=True)
    st.caption("Sayılar son Kaggle koşusunun test bölümünden gelir. Tek bir yüklenen görüntünün güven puanı değildir.")
    if not RESULTS_PATH.is_file() or not BUNDLE_PATH.is_file():
        st.warning("Son deney arşivi veya model paketi bulunamadı.")
        return
    try:
        data = get_experiment_results(
            str(RESULTS_PATH), str(BUNDLE_PATH), file_sha256(RESULTS_PATH), file_sha256(BUNDLE_PATH)
        )
    except (OSError, ValueError, KeyError) as exc:
        st.error(f"Deney tablosu doğrulanamadı: {exc}")
        return

    dataset = st.selectbox("Veri kümesi", list(DATASETS), format_func=lambda key: DATASET_LABELS[key])
    summary = {row["model"]: row for row in data["summary"] if row["dataset"] == dataset}
    columns = st.columns(2, gap="large")
    for column, model_name in zip(columns, MODELS, strict=True):
        row = summary[model_name]
        with column, st.container(border=True):
            st.markdown(f"### {model_name}")
            st.metric("Ortalama test doğruluğu", f"{float(row['accuracy_mean']) * 100:.2f}%")
            st.caption(f"5 seed arası standart sapma: {float(row['accuracy_std']) * 100:.2f} yüzde puan")
            left, right = st.columns(2)
            left.metric("Ortalama RMSE", f"{float(row['RMSE_mean']):.4f}")
            right.metric("Makro F1", f"{float(row['f1_macro_mean']) * 100:.2f}%")

    anfis_accuracy = float(summary["ANFIS"]["accuracy_mean"])
    ga_accuracy = float(summary["ANFIS-GA"]["accuracy_mean"])
    mean_delta = (ga_accuracy - anfis_accuracy) * 100
    st.markdown(f"**GA − ANFIS ortalama test doğruluğu farkı:** {mean_delta:+.2f} yüzde puan")
    if ga_accuracy < anfis_accuracy:
        st.info("Bu koşuda ANFIS-GA, ANFIS'e göre daha düşük ortalama test doğruluğu verdi. GA kazanımı varsayılmamalı.")

    raw_rows = [row for row in data["per_seed"] if row["dataset"] == dataset]
    frame = pd.DataFrame({
        "Seed": [int(row["seed"]) for row in raw_rows],
        "Model": [row["model"] for row in raw_rows],
        "Doğruluk (%)": [float(row["accuracy"]) * 100 for row in raw_rows],
        "RMSE": [float(row["RMSE"]) for row in raw_rows],
        "Makro F1 (%)": [float(row["f1_macro"]) * 100 for row in raw_rows],
    })
    chart = frame.pivot(index="Seed", columns="Model", values="Doğruluk (%)").sort_index()
    delta_chart = (chart["ANFIS-GA"] - chart["ANFIS"]).rename("delta_pp")
    delta_frame = pd.DataFrame({"seed": delta_chart.index.astype(str), "delta_pp": delta_chart.to_numpy()})
    st.markdown("#### Seed bazında doğruluk farkı")
    st.caption("Sıfır çizgisinin altındaki değerler, o seed'de GA'nın daha düşük test doğruluğu verdiğini gösterir.")
    difference_plot = alt.Chart(delta_frame).mark_bar(size=64, cornerRadiusEnd=4).encode(
        x=alt.X("seed:O", axis=alt.Axis(title="Seed", labelAngle=0)),
        y=alt.Y("delta_pp:Q", axis=alt.Axis(title="GA − ANFIS (yüzde puan)"), scale=alt.Scale(zero=True)),
        color=alt.condition(alt.datum.delta_pp < 0, alt.value("#d35e64"), alt.value("#0f8b8d")),
        tooltip=[
            alt.Tooltip("seed:O", title="Seed"),
            alt.Tooltip("delta_pp:Q", title="Doğruluk farkı", format="+.2f"),
        ],
    ).properties(height=260)
    st.altair_chart(difference_plot, width="stretch")
    st.markdown("#### Tekil koşular")
    st.dataframe(
        frame.sort_values(["Seed", "Model"]).round({"Doğruluk (%)": 2, "RMSE": 4, "Makro F1 (%)": 2}),
        hide_index=True, width="stretch",
    )
    st.caption("Karşılaştırma, aynı beş sabit seed'in test sonuçlarını gösterir; grafikteki her nokta ayrı bir koşudur.")


def show_method_page() -> None:
    st.markdown('<div class="section-label">PROJE AKIŞI</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-title">Görüntüden tahmine</div>', unsafe_allow_html=True)
    stages = [
        ("01", "Görüntü", "RGB dönüşümü, doğrudan 224×224 yeniden boyutlandırma ve /255 ölçekleme."),
        ("02", "DenseNet-201", "ImageNet ağırlıklarıyla 1000 sınıflı katmandan softmax öncesi logit çıkarımı."),
        ("03", "WOA + FCM", "Eğitim verisinde seçilmiş öznitelikler ve bulanık kural başlangıçları."),
        ("04", "ANFIS / GA", "Dondurulmuş seed 0 parametreleriyle iki ayrı ham skor ve sınıf tahmini."),
    ]
    for start in (0, 2):
        columns = st.columns(2, gap="large")
        for column, (number, title, description) in zip(columns, stages[start:start + 2], strict=True):
            with column, st.container(border=True):
                st.markdown(f"### {number} · {title}")
                st.caption(description)
    st.markdown("#### Doğrulama kapsamı")
    st.markdown(
        "Özgün test verisinden seçilen 5 görüntüdeki 10 yerel sınıf tahmininin tamamı Colab kayıtlarıyla eşleşti. "
        "Bu küçük kontrol genel doğruluk ölçümü değildir. Bir Normal görüntü, özgün deneyde ve uygulamada COVID-19 olarak yanlış sınıflandırıldı."
    )
    st.caption("Model paketi: DB1 için 143 öznitelik / 3 kural; DB2 için 96 öznitelik / 2 kural. Canlı arayüz seed 0 modellerini kullanır.")


def show_model_card(model_name: str, raw_value: float, label_value: int, class_name: str) -> None:
    tag = "ANFIS" if model_name == "ANFIS" else "GENETİK ALGORİTMA"
    st.markdown(
        f"""
        <div class="result-card">
          <div class="result-top"><span class="result-name">{model_name}</span><span class="result-tag">{tag}</span></div>
          <div class="score-label">Tahmin edilen sınıf</div>
          <div class="class-name">{class_name}</div>
          <div class="score-label">Sınıf kodu</div>
          <div class="score">{label_value}</div>
          <div class="score-label">Ham model skoru</div>
          <div class="score">{raw_value:.6f}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def main() -> None:
    st.markdown(
        """
        <div class="hero">
          <div class="hero-kicker">Bulanık Mantık · Uygulamalı proje</div>
          <h1>FuzzyLab</h1>
          <p>DenseNet-201 öznitelik çıkarımı ve hibrit ANFIS modellerini tek bir görüntü üzerinde deneyimleyin. Aynı giriş için ANFIS ve ANFIS-GA çıktıları yan yana gösterilir.</p>
          <span class="pill">DenseNet-201 · ImageNet</span><span class="pill">ANFIS</span><span class="pill">ANFIS-GA</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.sidebar:
        st.markdown("### 🧭 Uygulama akışı")
        st.markdown("1. Veri kümesini seçin\n2. PNG veya JPEG görüntüsü yükleyin\n3. İki modelin çıktısını karşılaştırın")
        st.divider()
        st.markdown("### 📦 Model paketi")
        if BUNDLE_PATH.is_file():
            st.success("Seed 0 model paketi bulundu")
            st.caption(f"`{BUNDLE_PATH.relative_to(PROJECT_DIR)}`")
        else:
            st.error("Model paketi bulunamadı")
            st.caption("`models/FuzzyLab_models_seed0.zip` dosyasını proje klasörüne ekleyin.")
        st.markdown("### ⚙️ Çıkarım bilgisi")
        st.caption("224×224 RGB · doğrudan yeniden boyutlandırma · piksel değerleri /255 · 1000 DenseNet logiti")
        st.caption("DenseNet ağırlıkları ilk tahminde internetten indirilebilir. Yerel Windows çalışması CPU kullanır.")

    page = st.radio(
        "Uygulama bölümü",
        ["Canlı tahmin", "Deney sonuçları", "Yöntem"],
        horizontal=True,
        label_visibility="collapsed",
    )
    if page == "Deney sonuçları":
        show_results_page()
        show_footer()
        return
    if page == "Yöntem":
        show_method_page()
        show_footer()
        return

    st.markdown('<div class="section-label">01 · Veri kümesi</div>', unsafe_allow_html=True)
    dataset = st.radio(
        "Tahmin yapılacak veri kümesini seçin",
        options=list(DATASETS),
        format_func=lambda key: DATASET_LABELS[key],
        horizontal=True,
        label_visibility="collapsed",
    )
    _, _, class_names = DATASETS[dataset]
    st.caption(
        f"{dataset}: sınıflar — "
        + " · ".join(f"{label}: {name}" for label, name in class_names.items())
    )

    st.markdown('<div class="section-label">02 · Görüntü</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-title">Bir tıbbi görüntü yükleyin</div>', unsafe_allow_html=True)
    uploaded = st.file_uploader(
        "PNG veya JPEG dosyası seçin",
        type=["png", "jpg", "jpeg"],
        accept_multiple_files=False,
        help="En fazla 20 MB. Görüntü, eğitim hattındaki gibi RGB biçimine çevrilip 224×224 boyutuna getirilir.",
    )

    image_bytes = uploaded.getvalue() if uploaded is not None else None
    run_key = None
    decoded = None
    if image_bytes:
        run_key = f"{dataset}:{hashlib.sha256(image_bytes).hexdigest()}"
        try:
            from src.live_inference import decode_uploaded_image

            decoded = decode_uploaded_image(image_bytes)
        except ImageInputError as exc:
            st.error(str(exc))

    if decoded is not None:
        original, resized, _ = decoded
        left, right = st.columns(2, gap="large")
        with left:
            st.image(original, caption="Yüklenen görüntü (RGB)", width="stretch")
        with right:
            st.image(resized, caption="Model girdisi · 224×224", width="stretch")
    else:
        st.info("Başlamak için bir PNG veya JPEG dosyası seçin.")

    st.markdown('<div class="section-label">03 · Tahmin</div>', unsafe_allow_html=True)
    can_predict = bool(decoded is not None and BUNDLE_PATH.is_file())
    predict_clicked = st.button("🧠  Görüntüyü analiz et", type="primary", width="stretch", disabled=not can_predict)

    if predict_clicked and image_bytes is not None and run_key is not None:
        st.session_state.pop("last_prediction", None)
        try:
            with st.spinner("DenseNet-201 özellikleri çıkarılıyor ve iki model çalıştırılıyor… İlk çalıştırmada ImageNet ağırlıkları indirilebilir."):
                feature_model = get_densenet_model()
                bundle_digest = file_sha256(BUNDLE_PATH)
                models, fixture_report = get_application_models(str(BUNDLE_PATH), bundle_digest)
                _, _, outputs = predict_uploaded_image(image_bytes, dataset, feature_model, models[dataset])
            st.session_state["last_prediction"] = {
                "run_key": run_key,
                "dataset": dataset,
                "outputs": outputs,
                "fixture_rows": fixture_report[dataset]["fixture_rows"],
            }
        except (RuntimeError, ValueError, OSError, KeyError) as exc:
            st.error(f"Tahmin sırasında bir sorun oluştu: {exc}")
        except Exception as exc:  # Model downloads and TensorFlow backends use varied exception types.
            st.error(f"Model başlatılamadı veya tahmin tamamlanamadı: {type(exc).__name__}: {exc}")

    result = st.session_state.get("last_prediction")
    if result and result["run_key"] == run_key and run_key is not None:
        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown('<div class="section-title">Model çıktıları</div>', unsafe_allow_html=True)
        cols = st.columns(2, gap="large")
        predictions = result["outputs"]
        for column, model_name in zip(cols, MODELS, strict=True):
            prediction = predictions[model_name]
            label = int(prediction["label"][0])
            raw_value = float(prediction["raw"][0])
            with column:
                show_model_card(model_name, raw_value, label, class_names[label])

        labels = [int(predictions[name]["label"][0]) for name in MODELS]
        if labels[0] == labels[1]:
            st.success(f"İki yöntem aynı sınıfı öngördü: **{class_names[labels[0]]}** (sınıf {labels[0]}).")
        else:
            st.warning("ANFIS ve ANFIS-GA farklı sınıflar öngördü. Sonuçları iki ayrı model çıktısı olarak değerlendirin.")

        with st.expander("Bu sonuç nasıl üretildi?", expanded=False):
            st.markdown(
                "Görüntü RGB’ye çevrilir, eğitim ön işlemesiyle aynı şekilde 224×224 boyutuna getirilir ve `/255` ölçeklemesi uygulanır. "
                "ImageNet ağırlıklı DenseNet-201’den 1000 logit çıkarılır; paketteki train-only normalizasyonu ve WOA öznitelik seçimi "
                "uygulanır; ardından ANFIS ve ANFIS-GA ham skorları hesaplanır. Gösterilen sınıf, ham skorun en yakın sınıf koduna "
                "yuvarlanıp veri kümesinin sınıf aralığında tutulmasıyla elde edilir."
            )
            st.caption(f"Paketin kayıtlı örnekleri bu oturumda yeniden oynatıldı: {result['fixture_rows']} doğrulama örneği.")

    show_footer()


if __name__ == "__main__":
    main()
