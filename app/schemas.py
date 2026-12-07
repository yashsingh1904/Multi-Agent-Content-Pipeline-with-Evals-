from typing import Literal

from pydantic import BaseModel, Field


class Entity(BaseModel):
    name: str
    role: str


class Facts(BaseModel):
    summary: str
    key_points: list[str]
    entities: list[Entity]
    tone: str
    notable_quotes: list[str]


class OutlineSection(BaseModel):
    heading: str
    purpose: str
    points_used: list[int]  # indices into Facts.key_points


class Outline(BaseModel):
    sections: list[OutlineSection]


class Draft(BaseModel):
    title: str
    body: str


class Issue(BaseModel):
    type: str  # "faithfulness" | "coverage" | "tone" | "clarity"
    description: str
    quote: str  # the exact problem text from the draft


class CriticReport(BaseModel):
    score: int  # 1-10
    issues: list[Issue]


class StageLog(BaseModel):
    name: str
    latency_ms: float
    retries_used: int
    tokens: int
    cache_hit: bool
    round: int | None = None
    score: int | None = None


class PipelineState(BaseModel):
    source: str
    facts: Facts | None = None
    outline: Outline | None = None
    drafts: list[Draft] = []
    reports: list[CriticReport] = []
    stage_logs: list[StageLog] = []
    round: int = 0
    stop_reason: str | None = None  # "passed" | "max_rounds"
    best_index: int | None = None


class JudgeScore(BaseModel):
    faithfulness: int = Field(ge=1, le=5)
    coverage: int = Field(ge=1, le=5)
    tone: int = Field(ge=1, le=5)
    clarity: int = Field(ge=1, le=5)
    reason: str


class PairwiseResult(BaseModel):
    winner: Literal["A", "B", "tie"]
    reason: str
