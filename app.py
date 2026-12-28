from __future__ import annotations

import json
import tempfile
from pathlib import Path
from typing import Any

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

# Contrats d'integration convenus avec les membres A et B :
# A : document_pipeline.py -> extract_and_chunk(file_path) -> list[str]
# B : risk_engine.py       -> extract_risks(chunks, criteria) -> RiskList
# B : schemas.py           -> Risk, RiskList
from document_pipeline import extract_and_chunk
from risk_engine import extract_risks
from schemas import Risk, RiskList


st.set_page_config(
    page_title="RiskBot | Risk Intelligence",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ------------------------------ STYLE ---------------------------------
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@500;600;700;800&display=swap');

    html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }
    .stApp { background: #f4f7fb; }
    [data-testid="stHeader"] { background: rgba(244,247,251,.92); }
    [data-testid="stSidebar"] { background: #101d35; }
    [data-testid="stSidebar"] * { color: #e8eef8 !important; }
    .block-container { padding-top: 1.7rem; padding-bottom: 3rem; max-width: 1500px; }
    .hero {
        background: linear-gradient(115deg, #10213e 0%, #173b68 58%, #176b83 100%);
        padding: 1.7rem 2rem; border-radius: 18px; color: white;
        margin-bottom: 1.35rem; box-shadow: 0 10px 28px rgba(16,33,62,.12);
    }
    .hero h1 { font-family: 'Manrope', sans-serif; font-size: 2rem; margin: 0; color: white; }
    .hero p { color: #d6e4f5; margin: .35rem 0 0 0; font-size: .96rem; }
    .eyebrow { text-transform: uppercase; letter-spacing: .13em; font-size: .72rem;
               color: #9fc7e8; font-weight: 700; margin-bottom: .45rem; }
    .section-title { font-family: 'Manrope', sans-serif; color: #14243d;
                     font-size: 1.18rem; font-weight: 800; margin: .4rem 0 .8rem; }
    .muted { color: #63738a; font-size: .88rem; }
    div[data-testid="stMetric"] {
        background: white; border: 1px solid #e4eaf2; padding: 1rem 1.1rem;
        border-radius: 14px; box-shadow: 0 3px 12px rgba(20,36,61,.035);
    }
    div[data-testid="stMetricLabel"] { color: #64748b; }
    div[data-testid="stMetricValue"] { color: #14243d; }
    div[data-testid="stFileUploader"] {
        background: white; border: 1px dashed #9aacc2; border-radius: 14px; padding: .7rem;
    }
    .stButton > button[kind="primary"] {
        background: #176b83; border: 0; border-radius: 10px; font-weight: 700;
        padding: .62rem 1.2rem;
    }
    .stButton > button[kind="primary"]:hover { background: #12566b; }
    </style>
    """,
    unsafe_allow_html=True,
)


# ------------------------- DATA ADAPTERS --------------------------------
def to_plain_data(value: Any) -> Any:
    """Convertit les objets Pydantic ou structures Python en donnees simples."""
    if hasattr(value, "model_dump"):
        return value.model_dump(mode="json")
    if hasattr(value, "dict") and callable(value.dict):
        return value.dict()
    if isinstance(value, list):
        return [to_plain_data(item) for item in value]
    if isinstance(value, tuple):
        return [to_plain_data(item) for item in value]
    if isinstance(value, dict):
        return {key: to_plain_data(val) for key, val in value.items()}
    return value


def extract_risk_rows(result: Any) -> list[dict]:
    """Accepte RiskList contenant 'risks', une liste ou un objet Pydantic."""
    plain = to_plain_data(result)

    if isinstance(plain, list):
        rows = plain
    elif isinstance(plain, dict):
        rows = None
        for key in ("risks", "items", "results", "data"):
            if isinstance(plain.get(key), list):
                rows = plain[key]
                break
        if rows is None:
            # Un objet unique n'est pas traite comme une liste de risques.
            raise ValueError(
                "RiskList doit contenir une liste sous le champ 'risks' "
                "(ou 'items', 'results', 'data'). Verifiez schemas.py avec le membre B."
            )
    else:
        raise TypeError("Le moteur B doit retourner un RiskList ou une liste de risques.")

    normalized = []
    for index, row in enumerate(rows, start=1):
        if hasattr(row, "model_dump"):
            row = row.model_dump(mode="json")
        if not isinstance(row, dict):
            raise TypeError(f"Le risque n°{index} n'est pas un objet/dictionnaire.")
        normalized.append(row)
    return normalized


def get_value(row: dict, *names: str, default="—"):
    for name in names:
        if name in row and row[name] is not None:
            value = row[name]
            if isinstance(value, (dict, list)):
                return json.dumps(value, ensure_ascii=False)
            return value
    return default


def category_to_number(value: Any) -> float | None:
    """Convertit les niveaux usuels en coordonnees; conserve les valeurs numeriques."""
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    text = str(value).strip().lower()
    aliases = {
        "very low": 1, "très faible": 1, "tres faible": 1, "low": 1,
        "faible": 1, "rare": 1,
        "medium": 2, "moderate": 2, "moyen": 2, "moyenne": 2,
        "modéré": 2, "modere": 2, "possible": 2,
        "high": 3, "élevé": 3, "eleve": 3, "élevée": 3,
        "elevee": 3, "probable": 3,
        "very high": 4, "critique": 4, "très élevé": 4, "tres eleve": 4,
        "almost certain": 4, "quasi certain": 4,
    }
    if text in aliases:
        return float(aliases[text])
    try:
        return float(text.replace(",", "."))
    except ValueError:
        return None


def score_value(value: Any) -> int:
    text = str(value).strip().lower()
    return {"high": 3, "élevé": 3, "eleve": 3,
            "medium": 2, "moyen": 2, "moderate": 2,
            "low": 1, "faible": 1}.get(text, 0)


def build_dataframe(rows: list[dict]) -> pd.DataFrame:
    records = []
    for row in rows:
        records.append({
            "Description": get_value(row, "description"),
            "Probabilité": get_value(row, "likelihood", "probability"),
            "Impact": get_value(row, "impact"),
            "Niveau": get_value(row, "severity", "risk_level", "level", "score"),
            "Preuve documentaire": get_value(row, "evidence"),
            "Critère correspondant": get_value(row, "criteria_matched", "matched_criteria"),
        })
    df = pd.DataFrame(records)
    if not df.empty:
        df["_ordre"] = df["Niveau"].map(score_value)
        df = df.sort_values("_ordre", ascending=False, kind="stable").drop(columns="_ordre")
    return df


def build_risk_matrix(rows: list[dict]) -> go.Figure | None:
    points = []
    for row in rows:
        likelihood = get_value(row, "likelihood", "probability", default=None)
        impact = get_value(row, "impact", default=None)
        x, y = category_to_number(likelihood), category_to_number(impact)
        if x is None or y is None:
            continue
        points.append({
            "x": x,
            "y": y,
            "description": str(get_value(row, "description")),
            "likelihood": str(likelihood),
            "impact": str(impact),
            "evidence": str(get_value(row, "evidence")),
        })

    if not points:
        return None

    fig = go.Figure()
    # Zones de fond indicatives de la matrice; les points sont uniquement les risques
    # effectivement retournes par le moteur d'analyse.
    fig.add_shape(type="rect", x0=.5, y0=.5, x1=2.5, y1=2.5,
                  fillcolor="rgba(34,197,94,.10)", line_width=0, layer="below")
    fig.add_shape(type="rect", x0=2.5, y0=.5, x1=4.5, y1=2.5,
                  fillcolor="rgba(234,179,8,.10)", line_width=0, layer="below")
    fig.add_shape(type="rect", x0=.5, y0=2.5, x1=2.5, y1=4.5,
                  fillcolor="rgba(234,179,8,.10)", line_width=0, layer="below")
    fig.add_shape(type="rect", x0=2.5, y0=2.5, x1=4.5, y1=4.5,
                  fillcolor="rgba(239,68,68,.10)", line_width=0, layer="below")
    fig.add_trace(go.Scatter(
        x=[p["x"] for p in points],
        y=[p["y"] for p in points],
        mode="markers",
        text=[p["description"] for p in points],
        customdata=[[p["likelihood"], p["impact"], p["evidence"]] for p in points],
        marker=dict(size=15, color="#176b83", line=dict(width=2, color="white"), opacity=.92),
        hovertemplate=(
            "<b>%{text}</b><br>Probabilité : %{customdata[0]}"
            "<br>Impact : %{customdata[1]}<br>Preuve : %{customdata[2]}<extra></extra>"
        ),
    ))
    fig.update_layout(
        height=440, margin=dict(l=20, r=20, t=25, b=20),
        paper_bgcolor="white", plot_bgcolor="white",
        xaxis=dict(title="Probabilité", tickmode="array", tickvals=[1,2,3,4],
                   ticktext=["Faible", "Moyenne", "Élevée", "Très élevée"],
                   range=[.5,4.5], gridcolor="#e7edf4", zeroline=False),
        yaxis=dict(title="Impact", tickmode="array", tickvals=[1,2,3,4],
                   ticktext=["Faible", "Moyen", "Élevé", "Très élevé"],
                   range=[.5,4.5], gridcolor="#e7edf4", zeroline=False),
        showlegend=False,
    )
    return fig


# ------------------------------ SIDEBAR --------------------------------
with st.sidebar:
    st.markdown("## 🛡️ RiskBot")
    st.caption("Risk Intelligence Platform")
    st.divider()
    st.markdown("**Analyse documentaire**")
    st.markdown(
        "Importez un document, définissez votre critère et lancez "
        "l'analyse des risques."
    )
    st.divider()
    st.caption("Pipeline : extraction → analyse IA → visualisation")
    st.caption("Les résultats affichés proviennent du document analysé.")


# -------------------------------- HEADER -------------------------------
st.markdown(
    """
    <div class="hero">
      <div class="eyebrow">Risk intelligence platform</div>
      <h1>Analyse intelligente des risques</h1>
      <p>Transformez vos documents en une analyse structurée, vérifiable et exploitable.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# ---------------------------- INPUT PANEL ------------------------------
st.markdown('<div class="section-title">Nouvelle analyse</div>', unsafe_allow_html=True)
left, right = st.columns([1.15, 1], gap="large")

with left:
    uploaded_file = st.file_uploader(
        "Document à analyser",
        type=["pdf", "docx"],
        help="Formats acceptés : PDF et DOCX. Les PDF scannés sont traités par le module OCR du membre A.",
    )
    if uploaded_file:
        st.success(f"Document prêt : {uploaded_file.name} ({uploaded_file.size / 1024:.1f} Ko)")

with right:
    criteria = st.text_area(
        "Critère d'analyse",
        placeholder="Ex. : Identifier les risques de sécurité informatique, opérationnels ou juridiques...",
        height=112,
        help="Décrivez précisément le type de risques que vous souhaitez rechercher.",
    )

analyze = st.button(
    "🔎  Analyser le document",
    type="primary",
    disabled=(uploaded_file is None or not criteria.strip()),
    use_container_width=True,
)

if analyze:
    st.session_state.pop("analysis_result", None)
    suffix = Path(uploaded_file.name).suffix.lower()
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as temp_file:
            temp_file.write(uploaded_file.getbuffer())
            temp_path = temp_file.name

        with st.status("Analyse du document en cours...", expanded=True) as status:
            st.write("1/3 — Extraction du contenu et découpage en segments…")
            chunks = extract_and_chunk(temp_path)
            if not isinstance(chunks, list) or not chunks:
                raise ValueError("Le module A n'a retourné aucun chunk exploitable.")
            if not all(isinstance(chunk, str) for chunk in chunks):
                raise TypeError("extract_and_chunk doit retourner une list[str].")

            st.write(f"Extraction terminée : {len(chunks)} segment(s) transmis.")
            st.write("2/3 — Identification des risques avec le moteur IA…")
            result = extract_risks(chunks, criteria.strip())

            st.write("3/3 — Structuration et préparation des visualisations…")
            rows = extract_risk_rows(result)
            st.session_state["analysis_result"] = {
                "filename": uploaded_file.name,
                "criteria": criteria.strip(),
                "chunks_count": len(chunks),
                "rows": rows,
            }
            status.update(label="Analyse terminée", state="complete", expanded=False)

    except Exception as exc:
        st.error(f"Échec de l'analyse : {exc}")
        st.info(
            "Vérifiez que les modules A et B sont présents, que leurs fonctions "
            "respectent les contrats d'intégration et que leurs dépendances sont installées."
        )
    finally:
        try:
            Path(temp_path).unlink(missing_ok=True)
        except (NameError, OSError):
            pass


# ----------------------------- RESULTS ---------------------------------
result = st.session_state.get("analysis_result")

if result:
    rows = result["rows"]
    df = build_dataframe(rows)

    st.divider()
    st.markdown('<div class="section-title">Résultats de l’analyse</div>', unsafe_allow_html=True)
    st.markdown(
        f'<p class="muted">Document : <b>{result["filename"]}</b> '
        f'&nbsp;·&nbsp; Critère : {result["criteria"]} '
        f'&nbsp;·&nbsp; Segments analysés : {result["chunks_count"]}</p>',
        unsafe_allow_html=True,
    )

    high_count = sum(
        1 for row in rows
        if score_value(get_value(row, "severity", "risk_level", "level", "score", default="")) == 3
    )
    medium_count = sum(
        1 for row in rows
        if score_value(get_value(row, "severity", "risk_level", "level", "score", default="")) == 2
    )
    low_count = sum(
        1 for row in rows
        if score_value(get_value(row, "severity", "risk_level", "level", "score", default="")) == 1
    )

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Risques identifiés", len(rows))
    m2.metric("Niveau élevé", high_count)
    m3.metric("Niveau moyen", medium_count)
    m4.metric("Niveau faible", low_count)

    if not rows:
        st.warning(
            "Le moteur n'a retourné aucun risque pour ce critère et ce document. "
            "Cela ne signifie pas nécessairement que le document ne contient aucun risque."
        )
    else:
        table_col, chart_col = st.columns([1.12, 1], gap="large")
        with table_col:
            st.markdown("#### Registre des risques")
            st.dataframe(
                df,
                use_container_width=True,
                hide_index=True,
                height=440,
                column_config={
                    "Description": st.column_config.TextColumn(width="large"),
                    "Preuve documentaire": st.column_config.TextColumn(width="large"),
                    "Critère correspondant": st.column_config.TextColumn(width="medium"),
                },
            )
            st.download_button(
                "Télécharger les résultats (CSV)",
                data=df.to_csv(index=False).encode("utf-8-sig"),
                file_name="riskbot_risk_analysis.csv",
                mime="text/csv",
                use_container_width=True,
            )

        with chart_col:
            st.markdown("#### Matrice probabilité / impact")
            fig = build_risk_matrix(rows)
            if fig is not None:
                st.plotly_chart(fig, use_container_width=True)
                st.caption(
                    "Chaque point correspond à un risque réellement retourné par le moteur. "
                    "Les zones colorées servent de repères visuels."
                )
            else:
                st.warning(
                    "La matrice ne peut pas être tracée : les valeurs de probabilité "
                    "et/ou d'impact retournées par B ne sont pas reconnues. "
                    "Vérifiez les valeurs prévues dans schemas.py."
                )

        with st.expander("Consulter les preuves documentaires"):
            for index, row in enumerate(rows, start=1):
                description = get_value(row, "description", default=f"Risque {index}")
                evidence = get_value(row, "evidence", default="Aucune preuve fournie")
                st.markdown(f"**{index}. {description}**")
                st.write(evidence)
                st.divider()

    st.caption(
        "Les résultats sont issus du traitement du document importé. "
        "Ils doivent être vérifiés par un responsable avant toute décision."
    )
else:
    st.info(
        "Importez un document PDF ou DOCX, saisissez un critère puis cliquez sur "
        "« Analyser le document ». Les tableaux et graphiques apparaîtront après "
        "l'exécution réelle des modules A et B."
    )
