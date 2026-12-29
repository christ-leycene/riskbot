
import os
import tempfile

import streamlit as st
import pandas as pd
import plotly.graph_objects as go

from document_pipeline import extract_and_chunk
from extraction_engine import (
    extract_risks,
    deduplicate_risks,
    check_hallucination,
)


# ============================================================
# CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="RiskBot | Risk Management Assistant",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ============================================================
# STYLE
# ============================================================

st.markdown(
    """
    <style>
        .main {
            background-color: #f7f9fc;
        }

        .block-container {
            padding-top: 2rem;
            padding-bottom: 2rem;
        }

        .risk-card {
            background-color: white;
            padding: 18px;
            border-radius: 12px;
            border: 1px solid #e5e7eb;
            margin-bottom: 12px;
        }

        .metric-label {
            font-size: 14px;
            color: #6b7280;
        }

        .metric-value {
            font-size: 30px;
            font-weight: bold;
        }

        div[data-testid="stMetric"] {
            background-color: white;
            border: 1px solid #e5e7eb;
            padding: 16px;
            border-radius: 10px;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# CONSTANTS
# ============================================================

LEVELS = {
    "Low": 1,
    "Medium": 2,
    "High": 3,
}

LEVEL_COLORS = {
    "Low": "#16a34a",
    "Medium": "#eab308",
    "High": "#dc2626",
}


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def get_risk_severity(risk):
    """
    Détermine le niveau global du risque à partir
    de la probabilité et de l'impact.

    Règle : le niveau le plus élevé des deux est retenu.
    """

    likelihood = LEVELS.get(risk.get("likelihood"), 0)
    impact = LEVELS.get(risk.get("impact"), 0)

    return max(likelihood, impact)


def get_severity_label(risk):
    """
    Retourne High, Medium ou Low.
    """

    severity = get_risk_severity(risk)

    for label, value in LEVELS.items():
        if value == severity:
            return label

    return "Unknown"


def convert_risks_to_dataframe(risk_list):
    """
    Convertit les objets Pydantic Risk en DataFrame Pandas.
    """

    rows = []

    for risk in risk_list.risks:
        if hasattr(risk, "model_dump"):
            row = risk.model_dump()
        else:
            row = risk.dict()

        row["severity"] = get_severity_label(row)
        rows.append(row)

    columns = [
        "description",
        "likelihood",
        "impact",
        "severity",
        "evidence",
        "criteria_matched",
    ]

    return pd.DataFrame(rows, columns=columns)


def display_risk_matrix(df):
    """
    Affiche une matrice de risques :
    Probabilité x Impact.
    """

    levels = ["Low", "Medium", "High"]

    matrix = []

    for likelihood in levels:
        row = []

        for impact in levels:
            count = len(
                df[
                    (df["likelihood"] == likelihood)
                    & (df["impact"] == impact)
                ]
            )

            row.append(count)

        matrix.append(row)

    fig = go.Figure(
        data=go.Heatmap(
            z=matrix,
            x=levels,
            y=levels,
            colorscale=[
                [0.0, "#dcfce7"],
                [0.5, "#fef08a"],
                [1.0, "#fecaca"],
            ],
            showscale=False,
            text=matrix,
            texttemplate="%{text}",
            textfont={"size": 18},
            hovertemplate=(
                "Probabilité : %{y}<br>"
                "Impact : %{x}<br>"
                "Nombre de risques : %{z}"
                "<extra></extra>"
            ),
        )
    )

    fig.update_layout(
        title="Matrice de risques",
        xaxis_title="Impact",
        yaxis_title="Probabilité",
        height=420,
        template="plotly_white",
        xaxis=dict(side="bottom"),
        yaxis=dict(autorange="reversed"),
        margin=dict(l=50, r=30, t=70, b=50),
    )

    st.plotly_chart(fig, use_container_width=True)


def analyze_uploaded_document(uploaded_file, criteria):
    """
    Exécute le pipeline complet :
    1. Sauvegarde temporaire du document.
    2. Extraction et découpage en chunks.
    3. Analyse par Ollama.
    4. Déduplication des risques.
    5. Vérification des preuves.
    """

    suffix = os.path.splitext(uploaded_file.name)[1].lower()

    temp_path = None

    try:
        with tempfile.NamedTemporaryFile(
            delete=False,
            suffix=suffix,
        ) as temp_file:

            temp_file.write(uploaded_file.getvalue())
            temp_path = temp_file.name

        # Étape 1 : extraction et chunking
        chunks = extract_and_chunk(temp_path)

        if not chunks:
            raise ValueError(
                "Aucun texte exploitable n'a été extrait du document."
            )

        # Étape 2 : extraction des risques
        risks = extract_risks(chunks, criteria)

        # Étape 3 : suppression des doublons
        risks = deduplicate_risks(risks)

        # Étape 4 : vérification des preuves
        full_text = " ".join(chunks)

        risks = check_hallucination(
            risks,
            full_text,
            exclude=False,
        )

        return risks, len(chunks)

    finally:
        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)


# ============================================================
# SIDEBAR
# ============================================================

with st.sidebar:

    st.title("🛡️ RiskBot")

    st.caption("Intelligent Risk Management Assistant")

    st.divider()

    st.subheader("À propos")

    st.write(
        """
        RiskBot est un assistant intelligent permettant
        d'identifier les risques présents dans des documents
        d'entreprise à partir d'un critère d'analyse.
        """
    )

    st.divider()

    st.subheader("Technologies")

    st.markdown(
        """
        - Python
        - Streamlit
        - Ollama
        - Llama 3.2
        - Pydantic
        - Pandas
        - Plotly
        """
    )

    st.divider()

    st.caption("RiskBot — Academic Project")


# ============================================================
# HEADER
# ============================================================

st.title("🛡️ Risk Management Dashboard")

st.write(
    "Analysez vos documents et identifiez automatiquement "
    "les risques associés à vos critères."
)

st.divider()


# ============================================================
# DOCUMENT UPLOAD
# ============================================================

st.subheader("📄 Document à analyser")

uploaded_file = st.file_uploader(
    "Importer un document PDF ou DOCX",
    type=["pdf", "docx"],
    help="Formats acceptés : PDF et DOCX.",
)

if uploaded_file:

    file_size = uploaded_file.size / 1024

    col_file1, col_file2 = st.columns(2)

    with col_file1:
        st.success(f"Document chargé : {uploaded_file.name}")

    with col_file2:
        st.info(f"Taille : {file_size:.2f} KB")


# ============================================================
# ANALYSIS CRITERIA
# ============================================================

st.subheader("🎯 Critère d'analyse")

criteria = st.text_input(
    "Quel type de risque souhaitez-vous identifier ?",
    placeholder="Exemple : risques de sécurité",
    help=(
        "Précisez la catégorie de risques recherchée : "
        "juridiques, financiers, opérationnels, sécurité, etc."
    ),
)


# ============================================================
# ANALYSIS BUTTON
# ============================================================

st.divider()

analyze_button = st.button(
    "🔍 Analyser le document",
    type="primary",
    use_container_width=True,
)


if analyze_button:

    if uploaded_file is None:
        st.warning("Veuillez importer un document avant de lancer l'analyse.")

    elif not criteria.strip():
        st.warning("Veuillez saisir un critère d'analyse.")

    else:

        try:
            with st.spinner(
                "Analyse en cours... Le traitement peut prendre quelques instants."
            ):

                risks, chunk_count = analyze_uploaded_document(
                    uploaded_file,
                    criteria.strip(),
                )

                df = convert_risks_to_dataframe(risks)

                # Sauvegarde des résultats dans la session
                st.session_state["risk_results"] = df
                st.session_state["risk_chunks"] = chunk_count
                st.session_state["risk_filename"] = uploaded_file.name
                st.session_state["risk_criteria"] = criteria.strip()

            st.success("Analyse terminée avec succès.")

        except Exception as error:

            st.error("Une erreur est survenue pendant l'analyse.")

            st.exception(error)


# ============================================================
# RESULTS
# ============================================================

if "risk_results" in st.session_state:

    df = st.session_state["risk_results"]

    st.divider()

    st.header("📊 Résultats de l'analyse")

    st.caption(
        f"Document : {st.session_state['risk_filename']} | "
        f"Critère : {st.session_state['risk_criteria']} | "
        f"Chunks traités : {st.session_state['risk_chunks']}"
    )

    # --------------------------------------------------------
    # METRICS
    # --------------------------------------------------------

    total_risks = len(df)

    high_count = sum(
        1 for _, row in df.iterrows()
        if get_risk_severity(row.to_dict()) == 3
    )

    medium_count = sum(
        1 for _, row in df.iterrows()
        if get_risk_severity(row.to_dict()) == 2
    )

    low_count = sum(
        1 for _, row in df.iterrows()
        if get_risk_severity(row.to_dict()) == 1
    )

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Risques identifiés",
        total_risks,
    )

    col2.metric(
        "High",
        high_count,
    )

    col3.metric(
        "Medium",
        medium_count,
    )

    col4.metric(
        "Low",
        low_count,
    )

    # --------------------------------------------------------
    # EMPTY RESULTS
    # --------------------------------------------------------

    if df.empty:

        st.info(
            "Aucun risque correspondant au critère "
            "sélectionné n'a été identifié."
        )

    else:

        # ----------------------------------------------------
        # RISK MATRIX
        # ----------------------------------------------------

        st.divider()

        st.subheader("📈 Visualisation des risques")

        display_risk_matrix(df)

        # ----------------------------------------------------
        # RISK TABLE
        # ----------------------------------------------------

        st.divider()

        st.subheader("📋 Liste des risques identifiés")

        display_columns = [
            "description",
            "likelihood",
            "impact",
            "severity",
        ]

        display_df = df[display_columns].copy()

        display_df.columns = [
            "Description",
            "Probabilité",
            "Impact",
            "Niveau global",
        ]

        st.dataframe(
            display_df,
            use_container_width=True,
            hide_index=True,
        )

        # ----------------------------------------------------
        # RISK DETAILS
        # ----------------------------------------------------

        st.divider()

        st.subheader("🔎 Détails des risques")

        for index, row in df.iterrows():

            severity = row["severity"]

            with st.expander(
                f"Risque {index + 1} — {severity}"
            ):

                st.markdown("**Description**")
                st.write(row["description"])

                col_a, col_b, col_c = st.columns(3)

                col_a.write("**Probabilité**")
                col_a.write(row["likelihood"])

                col_b.write("**Impact**")
                col_b.write(row["impact"])

                col_c.write("**Niveau global**")
                col_c.write(severity)

                st.markdown("**Preuve extraite du document**")

                st.info(row["evidence"])

                st.markdown("**Critère correspondant**")
                st.write(row["criteria_matched"])

                if "[À VÉRIFIER]" in row["description"]:
                    st.warning(
                        "La preuve exacte n'a pas été retrouvée "
                        "dans le texte extrait. Ce risque doit être vérifié."
                    )

        # ----------------------------------------------------
        # EXPORT
        # ----------------------------------------------------

        st.divider()

        st.subheader("📥 Exporter les résultats")

        csv_data = df.to_csv(
            index=False,
            encoding="utf-8-sig",
        )

        st.download_button(
            label="Télécharger les résultats (CSV)",
            data=csv_data,
            file_name="riskbot_results.csv",
            mime="text/csv",
            use_container_width=True,
        )

        # ----------------------------------------------------
        # SUMMARY
        # ----------------------------------------------------

        st.divider()

        st.subheader("📝 Synthèse")

        st.write(
            f"""
            L'analyse du document **{st.session_state['risk_filename']}**
            a permis d'identifier **{total_risks} risque(s)** correspondant
            au critère **{st.session_state['risk_criteria']}**.

            - Risques High : {high_count}
            - Risques Medium : {medium_count}
            - Risques Low : {low_count}
            """
        )


# ============================================================
# FOOTER
# ============================================================

st.divider()

st.caption(
    "RiskBot | Intelligent Risk Management Assistant"
)
