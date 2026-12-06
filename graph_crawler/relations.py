from __future__ import annotations

from dataclasses import dataclass

from .schema import RelationRef
from .schema import normalize_relation_surface


# This is one global schema for every case. It is never selected from a case's
# questions, answers, or labeled evaluation path.
MQUAKE_RELATION_LABELS: dict[str, str] = {
    "P6": "head of government",
    "P19": "place of birth",
    "P20": "place of death",
    "P26": "spouse",
    "P27": "country of citizenship",
    "P30": "continent",
    "P35": "head of state",
    "P36": "capital",
    "P37": "official language",
    "P40": "child",
    "P50": "author",
    "P69": "educated at",
    "P106": "occupation",
    "P108": "employer",
    "P112": "founded by",
    "P136": "genre",
    "P140": "religion or worldview",
    "P159": "headquarters location",
    "P169": "chief executive officer",
    "P170": "creator",
    "P175": "performer",
    "P176": "manufacturer",
    "P178": "developer",
    "P286": "head coach",
    "P364": "original language of film or TV show",
    "P407": "language of work or name",
    "P413": "position played on team / speciality",
    "P449": "original broadcaster",
    "P488": "chairperson",
    "P495": "country of origin",
    "P641": "sport",
    "P740": "location of formation",
    "P800": "notable work",
    "P937": "work location",
    "P1037": "director / manager",
    "P1308": "officeholder",
    "P1412": "languages spoken, written or signed",
}


MQUAKE_CANONICAL_RELATION_VERSION = "ske-mquake-canonical-relation-v1"


@dataclass(frozen=True)
class CanonicalDetailedRelation:
    detailed_relation: str
    inverse_detailed_relation: str


CANONICAL_MQUAKE_RELATIONS: dict[str, CanonicalDetailedRelation] = {
    "author": CanonicalDetailedRelation("has author", "is author of"),
    "capital": CanonicalDetailedRelation("has capital", "is capital of"),
    "chairperson": CanonicalDetailedRelation("has chairperson", "is chairperson of"),
    "chief executive officer": CanonicalDetailedRelation("has chief executive officer", "is chief executive officer of"),
    "child": CanonicalDetailedRelation("has child", "is child of"),
    "continent": CanonicalDetailedRelation("is located on continent", "contains place"),
    "country of citizenship": CanonicalDetailedRelation("is citizen of", "has citizen"),
    "country of origin": CanonicalDetailedRelation("has country of origin", "is country of origin of"),
    "creator": CanonicalDetailedRelation("has creator", "created"),
    "developer": CanonicalDetailedRelation("has developer", "is developer of"),
    "director / manager": CanonicalDetailedRelation("has director or manager", "is director or manager of"),
    "educated at": CanonicalDetailedRelation("was educated at", "educated"),
    "employer": CanonicalDetailedRelation("has employer", "is employer of"),
    "founded by": CanonicalDetailedRelation("was founded by", "founded"),
    "genre": CanonicalDetailedRelation("has genre", "is genre of"),
    "head coach": CanonicalDetailedRelation("has head coach", "is head coach of"),
    "head of government": CanonicalDetailedRelation("has head of government", "is head of government of"),
    "head of state": CanonicalDetailedRelation("has head of state", "is head of state of"),
    "headquarters location": CanonicalDetailedRelation("has headquarters in", "is headquarters location of"),
    "language of work or name": CanonicalDetailedRelation("has language", "is language of work or name"),
    "languages spoken, written or signed": CanonicalDetailedRelation(
        "speaks, writes, or signs",
        "is spoken, written, or signed by",
    ),
    "location of formation": CanonicalDetailedRelation("was formed in", "is formation location of"),
    "manufacturer": CanonicalDetailedRelation("has manufacturer", "manufactures"),
    "notable work": CanonicalDetailedRelation("has notable work", "is notable work of"),
    "occupation": CanonicalDetailedRelation("has occupation", "is occupation of"),
    "officeholder": CanonicalDetailedRelation("has officeholder", "is officeholder of"),
    "official language": CanonicalDetailedRelation("has official language", "is official language of"),
    "original broadcaster": CanonicalDetailedRelation("has original broadcaster", "is original broadcaster of"),
    "original language of film or TV show": CanonicalDetailedRelation("has original language", "is original language of"),
    "performer": CanonicalDetailedRelation("has performer", "performs"),
    "place of birth": CanonicalDetailedRelation("was born in", "is birthplace of"),
    "place of death": CanonicalDetailedRelation("died in", "is place of death of"),
    "position played on team / speciality": CanonicalDetailedRelation("plays position", "is position played by"),
    "religion or worldview": CanonicalDetailedRelation("has religion or worldview", "is religion or worldview of"),
    "spouse": CanonicalDetailedRelation("has spouse", "is spouse of"),
    "sport": CanonicalDetailedRelation("has sport", "is sport of"),
    "work location": CanonicalDetailedRelation("has work location", "is work location of"),
}
_CANONICAL_MQUAKE_RELATIONS_BY_KEY = {
    normalize_relation_surface(label): canonical
    for label, canonical in CANONICAL_MQUAKE_RELATIONS.items()
}


def mquake_relation_catalog() -> tuple[RelationRef, ...]:
    return tuple(
        RelationRef(label=label, external_id=relation_id)
        for relation_id, label in MQUAKE_RELATION_LABELS.items()
    )


def canonical_mquake_relation(label: str) -> CanonicalDetailedRelation | None:
    return _CANONICAL_MQUAKE_RELATIONS_BY_KEY.get(normalize_relation_surface(label))
