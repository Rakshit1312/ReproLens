"""Settings loader. tomllib is in the standard library only from Python 3.11."""
import tomllib


def load(path: str) -> dict:
    with open(path, "rb") as handle:
        return tomllib.load(handle)


def describe(status: int) -> str:
    match status:  # structural pattern matching needs Python 3.10+
        case 200:
            return "ok"
        case 404:
            return "not found"
        case _:
            return "error"
