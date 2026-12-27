"""Turn the official text of Ley 769 de 2002 into clean, citable chunks.

The source page mixes three things that must not reach the model as if they
were current law: superseded wording ("Texto anterior"), reform notes, and
passages the Constitutional Court struck down. This module removes the first,
separates the second and flags the third.

Run:  python -m transito.ingest
"""
import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path

DATA = Path(__file__).resolve().parent.parent / "data"
SOURCE_URL = "https://www.funcionpublica.gov.co/eva/gestornormativo/norma.php?i=5557"
MAX_CHARS = 1200

ARTICLE = re.compile(
    r"^ART[IÍ]CULO\s*(\d+(?:-\d+)?(?:\s?[A-Z](?=\.))?|TRANSITOR[IÍ]O)\s*[°º]?\s*\.?\s*(.*)$"
)
HEADING = re.compile(r"^(T[IÍ]TULO|CAP[IÍ]TULO)\s+[IVXLC]+\.?$", re.I)
OLD_TEXT = re.compile(r"^Texto (anterior|original)", re.I)
NOTE_LINE = re.compile(
    r"^\(?\s*(Modificad|Adicionad|Mod Art|Par[aá]grafo, adicionad|Art[ií]culo Transitorio, Adicionad"
    r"|Norma Anterior|NOTA:|Ver (art|Res|Dec|Ley|Fallo))", re.I)
REFORM = r"(?:Modificado(?: parcialmente)?|Reglamentado|Sustituido|Adicionado|Derogado) por"
NORM = r"(?:Ley|Decreto(?: Nacional)?|Resolución del Min\. Transporte)\s+\d+\s+de\s+\d{4}"
INLINE_NOTE = re.compile(
    rf"{REFORM}\s+(?:el\s+|la\s+)?(?:art\.?\s*\d+\s*,?\s*(?:de\s+la\s+|del\s+)?)?{NORM}\s?[.,]?\s*"
    r"|\((?:Numeral\s+)?adicionado por[^)]*\)\.?\s*", re.I)
INFRACTION = re.compile(r"^([A-E]\.\d+)\.?(\s?A\.)?\s+(.*)$")
GROUP = re.compile(r"^([A-D])\. Será sancionado con multa equivalente a (.+?\)) salarios.*?"
                   r"\b(?:el|al) (conductor.+?) que incurra")
NO_TITLE = {"20", "141", "146", "transitorio", "transitorio-1"}

# Checked by hand against the source page: the page announces a reform but
# still prints older or incomplete wording.
MANUAL_WARNINGS = {
    "152": "La fuente indica que la Ley 1696 de 2013 modificó este artículo, pero el texto que muestra "
           "parece ser el anterior. Consulta la Ley 1696 de 2013 para las sanciones por alcohol.",
    "136": "La fuente conserva un primer párrafo con plazos distintos a los de los numerales 1 y 2, que "
           "llevan la reforma más reciente (Decreto 2106 de 2019).",
}
# 93-1 has no text in the source and 128 was replaced by Ley 1730 de 2014.
SKIPPED = {"93-1", "128"}
GROUP_E_NOTE = ("La fuente no muestra el encabezado del grupo E, por lo que no indica el valor "
                "de la multa.")


@dataclass
class Chunk:
    id: str
    article: str
    title: str
    paragraphs: list[str]
    notes: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def text(self) -> str:
        return "\n".join(self.paragraphs)


def split_articles(raw: str) -> list[tuple[str, list[str]]]:
    articles, current = [], None
    lines = [re.sub(r"[\u00a0\s]+", " ", ln).strip(" ¿") for ln in raw.splitlines()]
    for line in filter(None, lines):
        match = ARTICLE.match(line)
        if match:
            number = match[1].replace(" ", "")
            if number.startswith("TRANS"):
                number = "transitorio" if number == "TRANSITORIO" else "transitorio-1"
            current = (number, [match[2]] if match[2] else [])
            articles.append(current)
        elif current:
            current[1].append(line)
    return articles


def split_title(number: str, line: str) -> tuple[str, str]:
    """'CINTURÓN DE SEGURIDAD. En el asiento…' -> ('Cinturón de seguridad', 'En el asiento…')"""
    if number in NO_TITLE:
        return "", line
    head, _, rest = line.partition(".")
    return head.strip().capitalize(), rest.strip()


def clean(lines: list[str]) -> tuple[list[str], list[str], str]:
    """Return (current paragraphs, reform notes, full original text)."""
    body, notes = [], []
    for line in lines:
        if OLD_TEXT.match(line):
            break  # everything after this marker is superseded wording
        if HEADING.match(line):
            break  # heading of the next chapter, not part of this article
        # A note can share its line with current text, so remove notes first and
        # only drop the line when nothing but a note is left.
        notes += [n.strip(" .,()") for n in INLINE_NOTE.findall(line)]
        line = INLINE_NOTE.sub("", line).replace("El nuevo texto es el siguiente: ", "").strip(" ,")
        if re.fullmatch(r"\W*", line):
            continue
        if NOTE_LINE.match(line) and len(line) < 200:
            if not line.lower().startswith("norma anterior"):
                notes.append(line.strip("() ."))
            continue
        if line:
            body.append(line)
    return body, list(dict.fromkeys(notes)), " ".join(lines)


def warnings_for(number: str, original: str) -> list[str]:
    found = []
    if number in MANUAL_WARNINGS:
        found.append(MANUAL_WARNINGS[number])
    if re.search(r"declar(?:ado|ada|ó)\s+INEXEQUIBLE", original):
        found.append("La Corte Constitucional declaró inexequible una parte de este artículo. "
                     "El texto plano no permite ver cuál: consulta la fuente.")
    return found


def pack(paragraphs: list[str]) -> list[list[str]]:
    groups, size = [[]], 0
    for p in paragraphs:
        if groups[-1] and size + len(p) > MAX_CHARS:
            groups.append([])
            size = 0
        groups[-1].append(p)
        size += len(p)
    return [g for g in groups if g]


def chunk_fines(body: list[str]) -> list[tuple[str, str, list[str]]]:
    """Article 131: one chunk per infraction, each carrying its fine."""
    out, fine, letter = [], "", ""
    for line in body[1:]:
        group = GROUP.match(line)
        if group:
            letter, fine = group[1], (f"Multa: {group[2]} salarios mínimos legales diarios vigentes (SMLDV). "
                                      f"Aplica al {group[3]}.")
            continue
        item = INFRACTION.match(line)
        if item:
            if item[3].startswith("Eliminado"):
                continue
            code = item[1] + ("-A" if item[2] else "")
            if code[0] != letter:  # group E has no header in the source
                letter, fine = code[0], GROUP_E_NOTE
            out.append((code, fine, [f"Infracción {code}. {item[3]}"]))
        elif out and not line.startswith("F."):
            out[-1][2].append(line)
    return out


def build_chunks(raw: str) -> list[Chunk]:
    chunks = []
    for number, lines in split_articles(raw):
        if not lines or number in SKIPPED:
            continue
        title, first = split_title(number, lines[0])
        body, notes, original = clean(([first] if first else []) + lines[1:])
        label = f"Artículo {number}" + (f". {title}" if title else "")
        warns = warnings_for(number, original)
        if number == "131":
            for code, fine, text in chunk_fines(body):
                chunks.append(Chunk(f"art-131-{code}", number, f"{label}, infracción {code}",
                                    text + [fine], notes, warns))
            continue
        if number == "2":  # definitions: one chunk per term
            for i, p in enumerate((p for p in body[1:] if ":" in p[:80]), 1):
                chunks.append(Chunk(f"art-2-{i}", number, f"{label}: {p.split(':')[0]}", [p], notes, warns))
            continue
        groups = pack(body)
        for i, group in enumerate(groups, 1):
            suffix = f"-{i}" if len(groups) > 1 else ""
            chunks.append(Chunk(f"art-{number}{suffix}", number, label, group, notes, warns))
    return chunks


def load_chunks(path: Path = DATA / "chunks.jsonl") -> list[Chunk]:
    return [Chunk(**json.loads(line)) for line in path.read_text(encoding="utf-8").splitlines()]


if __name__ == "__main__":
    result = build_chunks((DATA / "ley_769_2002.txt").read_text(encoding="utf-8"))
    with open(DATA / "chunks.jsonl", "w", encoding="utf-8") as f:
        for c in result:
            f.write(json.dumps(asdict(c), ensure_ascii=False) + "\n")
    print(f"{len(result)} chunks from {len({c.article for c in result})} articles")
