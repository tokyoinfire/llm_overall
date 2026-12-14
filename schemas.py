"""Контракты промежуточных шагов и итогового JSON."""

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

Category = Literal["support", "feedback", "complaint", "sales", "general_question"]
Sentiment = Literal["positive", "neutral", "negative"]
Point = Annotated[str, Field(min_length=1, max_length=160)]


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, str_strip_whitespace=True)


class Meaning(StrictModel):
    summary: str = Field(min_length=1, max_length=240)
    key_points: list[Point] = Field(min_length=3, max_length=3)

    @field_validator("key_points")
    @classmethod
    def distinct_points(cls, points: list[str]) -> list[str]:
        if len({point.casefold() for point in points}) != 3:
            raise ValueError("Ключевые мысли должны различаться")
        return points


class Classification(StrictModel):
    category: Category
    intent: str = Field(min_length=1, max_length=160)
    sentiment: Sentiment


class Analysis(Meaning, Classification):
    pass


class Answer(StrictModel):
    final_answer: str = Field(min_length=1, max_length=500)


class Result(Analysis, Answer):
    pass


class Review(StrictModel):
    contradiction: bool
    missing_details: bool
    comment: str = Field(min_length=1, max_length=300)

    @property
    def passed(self) -> bool:
        return not self.contradiction and not self.missing_details
