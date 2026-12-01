from dataclasses import dataclass


@dataclass
class Result:
    answer: str
    sources: list[str]
    from_cache: bool
