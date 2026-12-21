from __future__ import annotations


class Outer:
    class Inner:
        @staticmethod
        def normalize(value: str) -> str:
            """Strip whitespace and lowercase a string.

            Args:
                value: Raw input text.

            Returns:
                Normalized lowercase text.
            """
            return value.strip().lower()

        @classmethod
        def from_pair(cls, left: int, right: int) -> str:
            """Build a colon-separated label from two integers.

            Args:
                left: First integer component.
                right: Second integer component.

            Returns:
                Formatted label string.
            """
            return f"{left}:{right}"

        @property
        def tag(self) -> str:
            """Return the constant inner tag name.

            Returns:
                Static tag string.
            """
            return "inner"

        def record_event(self, name: str) -> None:
            """Record an event without returning a value.

            Args:
                name: Event identifier to record.
            """

            def _helper() -> int:
                return 42

            _ = (name, _helper())
