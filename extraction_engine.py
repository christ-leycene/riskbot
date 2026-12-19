import ollama
from schemas import RiskList


def extract_risks_single(chunk: str, criteria: str) -> RiskList:
    prompt = f"""Tu es un analyste de risques. Le critère d'analyse est : "{criteria}".

Lis le texte ci-dessous et identifie SEULEMENT les risques qui appartiennent clairement
à la catégorie "{criteria}". Si un risque n'a rien à voir avec "{criteria}", NE L'INCLUS PAS,
même s'il est présent dans le texte.

Exemples de catégories :
- "risques juridiques" = contrats, conformité légale, responsabilité, litiges, réglementation
- "risques de sécurité" = vulnérabilités techniques, accès non autorisé, failles informatiques

Texte :
{chunk}

Retourne uniquement les risques qui correspondent au critère "{criteria}". S'il n'y en a aucun,
retourne une liste vide. Pour chaque risque : description, likelihood, impact, evidence
(citation exacte du texte), criteria_matched (toujours "{criteria}").
"""
    response = ollama.chat(
        model="llama3.2",
        messages=[{"role": "user", "content": prompt}],
        format=RiskList.model_json_schema(),
        options={"temperature": 0},
    )
    return RiskList.model_validate_json(response["message"]["content"])


def extract_risks(chunks: list[str], criteria: str) -> RiskList:
    all_risks = []
    for i, chunk in enumerate(chunks):
        for attempt in range(2):
            try:
                result = extract_risks_single(chunk, criteria)
                all_risks.extend(result.risks)
                break
            except Exception as e:
                if attempt == 1:
                    print(f"Chunk {i} ignoré après échec : {e}")
                else:
                    print(f"Chunk {i} : nouvel essai après erreur ({e})")
    return RiskList(risks=all_risks)


def jaccard_similarity(a: str, b: str) -> float:
    set_a = set(a.lower().split())
    set_b = set(b.lower().split())
    if not set_a or not set_b:
        return 0.0
    intersection = set_a & set_b
    union = set_a | set_b
    return len(intersection) / len(union)


def deduplicate_risks(risk_list: RiskList, threshold: float = 0.3) -> RiskList:
    deduped = []
    for risk in risk_list.risks:
        match_index = None
        for i, existing in enumerate(deduped):
            if jaccard_similarity(risk.description, existing.description) >= threshold:
                match_index = i
                break

        if match_index is None:
            deduped.append(risk)
        else:
            if len(risk.evidence) > len(deduped[match_index].evidence):
                deduped[match_index] = risk

    return RiskList(risks=deduped)


def check_hallucination(risk_list: RiskList, full_text: str, exclude: bool = False) -> RiskList:
    checked = []
    for risk in risk_list.risks:
        if risk.evidence in full_text:
            checked.append(risk)
        else:
            if exclude:
                print(f"Exclu (evidence introuvable) : {risk.description}")
            else:
                risk.description = f"[À VÉRIFIER] {risk.description}"
                checked.append(risk)
                print(f"Marqué à vérifier (evidence introuvable) : {risk.evidence!r}")
    return RiskList(risks=checked)


if __name__ == "__main__":
    chunks = [
        "Le serveur de production utilise une version obsolète d'OpenSSL (1.0.2) qui contient plusieurs vulnérabilités connues.",
        "Les mots de passe des administrateurs ne sont jamais renouvelés et sont partagés entre plusieurs employés via un fichier Excel non chiffré.",
        "L'entreprise n'a pas signé de contrat de confidentialité avec son prestataire externe, ce qui l'expose à des poursuites en cas de fuite de données.",
    ]

    result = extract_risks(chunks, "risques de sécurité")
    print(f"Avant dédup : {len(result.risks)}")

    deduped = deduplicate_risks(result, threshold=0.3)
    print(f"Après dédup : {len(deduped.risks)}")

    full_text = " ".join(chunks)
    verified = check_hallucination(deduped, full_text)
    print(f"\nAprès vérification anti-hallucination : {len(verified.risks)}")
    for r in verified.risks:
        print(f"- {r.description}")
        print(f"  evidence: {r.evidence!r}")