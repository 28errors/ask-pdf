import re, unicodedata

STOP = set("""a about above after again all also am an and any are as at be because been before being below
between both but by can could did do does doing down during each few for from further had has have having he
her here hers him his how i if in into is it its just me more most my no nor not now of off on once only or
other our out over own same she should so some such than that the their them then there these they this those
through to too under until up very was we were what when where which while who whom why will with would you
your tell please explain describe give much many""".split())

_MAP = {0x2018: "'", 0x2019: "'", 0x201a: "'", 0x201b: "'", 0x201c: '"', 0x201d: '"', 0x2013: "-", 0x2014: "-", 0x2212: "-"}


def fold(t: str) -> str:
    t = "".join(_MAP.get(ord(c), c) for c in t)
    t = unicodedata.normalize("NFKD", t)
    return "".join(c for c in t if ord(c) < 128).lower()


def stem(w: str) -> str:
    if len(w) > 4 and w.endswith("ies"):
        w = w[:-3] + "y"
    elif len(w) > 5 and w.endswith("ing"):
        w = w[:-3]
    elif len(w) > 4 and w.endswith("ed"):
        w = w[:-2]
    elif len(w) > 3 and w.endswith("s") and not w.endswith("ss"):
        w = w[:-1]
    if len(w) > 3 and w.endswith("e"):
        w = w[:-1]
    return w


def words(text: str):
    return re.findall(r"[a-z0-9]+", fold(text))


def stems(text: str):
    """Stemmed tokens with stop words removed (what the index and the query both use)."""
    return [stem(w) for w in words(text) if w not in STOP]


ABBR = {"mr", "mrs", "ms", "dr", "prof", "sr", "jr", "st", "vs", "etc", "inc", "ltd", "co", "no", "fig", "eg", "ie", "al", "approx", "dept"}


def split_sentences(par: str):
    out, start = [], 0
    for m in re.finditer(r"([.!?]+[\"')\]]*)\s+(?=[A-Z0-9\"'(\[])", par):
        head = par[start:m.end()].strip()
        last = re.findall(r"([A-Za-z]+)\.?$", par[start:m.start() + 1])
        if last and (last[-1].lower() in ABBR or len(last[-1]) == 1) and m.group(1) == ".":
            continue
        out.append(head); start = m.end()
    tail = par[start:].strip()
    if tail:
        out.append(tail)
    return out
