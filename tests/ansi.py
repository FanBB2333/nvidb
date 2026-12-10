"""Compare terminal colours without depending on how they were written."""
import re

_STYLE = re.compile(r"\x1b\[([0-9]+(?:;[0-9]+)+)m")


def split_styles(text):
    """Give every style its own escape sequence.

    termcolor wrote one sequence per style up to 3.3 and joins them from 3.4
    on: `\\x1b[97m\\x1b[41m` became `\\x1b[97;41m`. Both look the same in a
    terminal, so a test that looks for one colour splits them first.
    """
    def split(match):
        codes = match.group(1).split(";")
        if "38" in codes or "48" in codes:
            return match.group(0)  # an extended colour is one style in several numbers
        return "".join(f"\x1b[{code}m" for code in codes)

    return _STYLE.sub(split, text)
