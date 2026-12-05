"""Errors that can be shown in Japanese or English."""


class SumikoeError(Exception):
    """A failure the CLI and UI know how to translate."""

    def __init__(self, ja: str, en: str) -> None:
        self.ja = ja
        self.en = en
        super().__init__(en)

    def text(self, lang: str) -> str:
        if lang == "ja":
            return self.ja
        return self.en
