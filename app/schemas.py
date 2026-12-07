from pydantic import BaseModel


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
