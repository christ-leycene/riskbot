from pydantic import BaseModel, Field
from typing import Literal


class Risk(BaseModel):
    description: str = Field(..., description="Description claire et concise du risque identifié")
    likelihood: Literal["Low", "Medium", "High"] = Field(..., description="Probabilité que le risque se produise")
    impact: Literal["Low", "Medium", "High"] = Field(..., description="Gravité des conséquences si le risque se produit")
    evidence: str = Field(..., description="Extrait exact du texte source justifiant ce risque")
    criteria_matched: str = Field(..., description="Le critère utilisateur auquel ce risque correspond")


class RiskList(BaseModel):
    risks: list[Risk] = Field(default_factory=list, description="Liste des risques identifiés dans le document")