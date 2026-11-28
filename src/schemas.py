from typing import Literal
from pydantic import BaseModel, Field, model_validator


class LineCommentItem(BaseModel):
    path: str = Field(description="Repository-relative file path")
    line: int = Field(ge=1, description="Target line number on the RIGHT (new) side of the diff")
    severity: Literal["CRITICAL", "MAJOR", "NIT"]
    body: str = Field(min_length=1)


class ReviewResult(BaseModel):
    summary: str
    approve: bool = False
    comments: list[LineCommentItem] = Field(default_factory=list)


class FilePatch(BaseModel):
    path: str
    new_content: str | None = None
    diff: str | None = None

    @model_validator(mode="after")
    def require_content_or_diff(self) -> "FilePatch":
        has_new = bool(self.new_content and self.new_content.strip())
        has_diff = bool(self.diff and self.diff.strip())
        if not has_new and not has_diff:
            raise ValueError("FilePatch requires either non-empty 'new_content' or 'diff'")
        return self


class FixResult(BaseModel):
    commit_message: str
    reply_summary: str
    file_patches: list[FilePatch] = Field(default_factory=list)