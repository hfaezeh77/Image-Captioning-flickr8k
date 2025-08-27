import re
from typing import List

_punc_re = re.compile(r"[\,\.;:!?\(\)\[\]\{\}\"\'\-_/`~@#$%^&*=+<>|]")

def clean_caption(s: str) -> str:
    s = s.strip().lower()
    s = _punc_re.sub(" ", s)
    s = re.sub(r"\s+", " ", s)
    return s

def tokenize(s: str) -> List[str]:
    # very simple whitespace tokenizer (fits project requirement)
    return s.split()
