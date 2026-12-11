from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Optional


@dataclass
class Keyword:
    id: int
    adgroup_id: int
    phrase: str
    lemma: str = ""
    clusterGroupId: int = 0
    isMinusCandidate: bool = False
    is_minus: bool = False
    is_exact_match: bool = False
    clean_phrase: str = ""

    def setClusterGroupId(self, id: int) -> None:
        self.clusterGroupId = int(id)

    def markAsMinusCandidate(self) -> None:
        self.isMinusCandidate = True


@dataclass
class Ad:
    id: int
    adgroup_id: int
    region: str
    title: str
    bodyText: str
    promoEndDate: Optional[date] = None


@dataclass
class AuditWarning:
    id: int
    ad_id: int
    warningType: str
    adElement: str
    description: str
    isResolved: bool = False


@dataclass
class MLRecommendation:
    id: int
    adgroup_id: int
    recType: str
    proposedAction: str
    status: str = "Ожидает"