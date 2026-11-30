"""PubMed abstracts labelled with MeSH descriptors, for the DAG-gated LDA example.

The label DAG is one branch of the MeSH tree, C14 "Cardiovascular Diseases" (about
470 descriptors). The documents are a fixed list of PubMed abstracts in that branch;
their labels are their MeSH descriptors that lie in it.

Everything comes from public NLM / NCBI services and is downloaded on first use into
the examples' cache (``_data.cache_dir``):

- the MeSH tree-number file of a pinned year (``mtrees2025.bin``: one
  ``name;tree-number`` line per position of a descriptor in the tree);
- the abstracts, fetched with the E-utilities ``efetch`` (PubMed XML) in batches of
  200, at most 3 requests a second.

The PMID list is committed (``data/pubmed_mesh_c14_pmids.txt``), so the corpus is
fixed even as PubMed changes. It was drawn once by ``select_pmids`` (run this file
with ``--refresh-pmids`` to redraw it): the PMIDs matching ``QUERY`` in ascending
order, thinned to ``N_PMIDS`` evenly spaced ones. PubMed abstracts are published
literature; the list holds nothing about any person.

The DAG. A descriptor is a node, named by its descriptor name. Its parents come from
its tree numbers: ``C14.280.647``'s parent is the descriptor at ``C14.280``. A
descriptor at several places in the branch has several parents (the multi-parent case
of a DAG; 92 of the 470 do): "Coronary Artery Disease", for one, sits under both
"Coronary Disease" and "Arteriosclerosis". Tree numbers outside the branch are
ignored.

Labels are matched by descriptor name. PubMed re-indexes its records to the current
MeSH each year while the tree file is pinned, so a descriptor renamed since the
pinned year goes unmatched (dropped; the loader counts them).
"""
from __future__ import annotations

import re
import sys
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

from _data import cache_dir, download    # examples/ is on the path (run from there)

MESH_YEAR = 2025
MESH_TREES_URL = (f"https://nlmpubs.nlm.nih.gov/projects/mesh/{MESH_YEAR}/meshtrees/"
                  f"mtrees{MESH_YEAR}.bin")
BRANCH = "C14"                          # Cardiovascular Diseases
EUTILS = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
TOOL = "spark-vi-examples"              # NCBI asks callers to name their tool
QUERY = ('"Cardiovascular Diseases"[Majr] AND hasabstract[text] AND english[la] '
         'AND "journal article"[pt] AND 2019/03/01:2019/03/31[dp]')
N_PMIDS = 4000
BATCH = 200
PMID_FILE = Path(__file__).resolve().parent / "data" / "pubmed_mesh_c14_pmids.txt"

_MIN_INTERVAL = 0.34                    # NCBI: at most 3 requests / s without a key
_last_request = [0.0]

# A short English stopword list, plus words every abstract uses.
STOPWORDS = frozenset("""
a about above after again against all also am an and any are as at be because been
before being below between both but by can could did do does doing down during each
few for from further had has have having he her here hers herself him himself his how
however i if in into is it its itself just may me might more most must my myself no
nor not now of off on once only or other our ours ourselves out over own same she
should so some such than that the their theirs them themselves then there these they
this those through thus to too under until up upon very was we were what when where
whether which while who whom why will with within without would you your yours
yourself yourselves via among across per versus vs whereas although though yet either
neither one two three four five six seven eight nine ten first second third et al
background objective objectives aim aims purpose method methods results result
conclusion conclusions study studies patients patient using used use based compared
total showed found significant significantly associated association analysis group
groups included including respectively mean median ci hr or rr years year months
""".split())

_TOKEN = re.compile(r"[a-z]+")


def tokenize(text: str) -> list:
    """Lowercase alphabetic tokens of three letters or more, stopwords removed."""
    return [t for t in _TOKEN.findall(text.lower())
            if len(t) >= 3 and t not in STOPWORDS]


# ---- the DAG ------------------------------------------------------------------------

def mesh_tree_file() -> Path:
    """The pinned MeSH tree-number file, downloaded once."""
    return download(MESH_TREES_URL, cache_dir("pubmed-mesh") / f"mtrees{MESH_YEAR}.bin")


def mesh_names() -> set:
    """Every descriptor name in the pinned tree file (all branches)."""
    lines = mesh_tree_file().read_text(encoding="utf-8").splitlines()
    return {l.strip().rpartition(";")[0] for l in lines if ";" in l}


def load_mesh_dag(branch: str = BRANCH) -> dict:
    """The descriptor DAG of one MeSH branch: ``{descriptor: [parent descriptors]}``,
    ``[]`` for the branch's top descriptor. Parents come from the tree numbers (the
    parent of ``C14.280.647`` is the descriptor at ``C14.280``); a descriptor at
    several places in the branch gets every such parent."""
    by_number = {}
    for line in mesh_tree_file().read_text(encoding="utf-8").splitlines():
        name, _, number = line.strip().rpartition(";")
        if name and (number == branch or number.startswith(branch + ".")):
            by_number[number] = name
    dag: dict = {}
    for number, name in by_number.items():
        parents = dag.setdefault(name, [])
        if "." in number:
            parent = by_number[number.rsplit(".", 1)[0]]
            if parent not in parents:
                parents.append(parent)
    return dag


# ---- the PMID list ------------------------------------------------------------------

def _eutils(endpoint: str, params: dict, dest: Path | None = None):
    """One E-utilities request, spaced to NCBI's rate limit. With `dest`, the response
    is downloaded there (and reused if already present); without, it is returned."""
    if dest is not None and dest.exists():
        return dest
    wait = _last_request[0] + _MIN_INTERVAL - time.monotonic()
    if wait > 0:
        time.sleep(wait)
    url = f"{EUTILS}/{endpoint}?" + urllib.parse.urlencode(dict(params, tool=TOOL))
    try:
        if dest is not None:
            return download(url, dest)
        req = urllib.request.Request(url, headers={"User-Agent": TOOL})
        with urllib.request.urlopen(req, timeout=120) as r:
            return r.read()
    finally:
        _last_request[0] = time.monotonic()


def select_pmids(query: str = QUERY, n: int = N_PMIDS) -> list:
    """Draw the PMID list: every PMID matching `query` (at most 10,000), ascending,
    thinned to `n` evenly spaced ones. Run once; the result is committed."""
    import json
    raw = _eutils("esearch.fcgi", dict(db="pubmed", term=query, retmax=10000,
                                       retmode="json"))
    ids = sorted(int(i) for i in json.loads(raw)["esearchresult"]["idlist"])
    if len(ids) > n:
        ids = [ids[(i * len(ids)) // n] for i in range(n)]
    return ids


def write_pmids(pmids, path: Path = PMID_FILE) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    head = [f"# PubMed IDs for the DAG-gated LDA example (MeSH branch {BRANCH}).",
            f"# Drawn by data_pubmed_mesh.select_pmids: query {QUERY}",
            f"# ascending, thinned to {len(pmids)} evenly spaced. Public literature."]
    path.write_text("\n".join(head + [str(p) for p in pmids]) + "\n")


def read_pmids(path: Path = PMID_FILE) -> list:
    return [int(s) for s in (l.strip() for l in path.read_text().splitlines())
            if s and not s.startswith("#")]


# ---- the documents ------------------------------------------------------------------

def fetch_batches(pmids) -> list:
    """efetch the PubMed XML of `pmids` in batches of 200; each batch is cached under
    a name that records its PMID range, so a changed list fetches anew."""
    out = []
    d = cache_dir("pubmed-mesh", "efetch")
    for i in range(0, len(pmids), BATCH):
        chunk = pmids[i:i + BATCH]
        dest = d / f"{chunk[0]}-{chunk[-1]}-{len(chunk)}.xml"
        out.append(_eutils("efetch.fcgi", dict(db="pubmed", retmode="xml",
                                               id=",".join(map(str, chunk))), dest))
    return out


def parse_articles(path: Path):
    """Yield ``(pmid, title + abstract text, [MeSH descriptor names])`` per article."""
    for art in ET.parse(path).getroot().iter("PubmedArticle"):
        cit = art.find("MedlineCitation")
        pmid = int(cit.findtext("PMID"))
        a = cit.find("Article")
        parts = ["".join(a.find("ArticleTitle").itertext())
                 if a.find("ArticleTitle") is not None else ""]
        parts += ["".join(t.itertext()) for t in a.iterfind("Abstract/AbstractText")]
        mesh = [h.findtext("DescriptorName")
                for h in cit.iterfind("MeshHeadingList/MeshHeading")]
        yield pmid, " ".join(parts), [m for m in mesh if m]


def load(n_docs: int | None = None, *, verbose: bool = True):
    """The corpus and its DAG: ``(docs, dag)``.

    ``docs`` is a pandas DataFrame, one row per abstract: ``doc_id`` (the PMID, a
    string), ``tokens`` (list of str) and ``labels`` (the document's MeSH descriptors
    in the branch: list of str, possibly empty). ``dag`` is ``{descriptor:
    [parents]}`` (``dag_edges(dag)`` gives the ``(child, parent)`` edge table).
    `n_docs` takes the first that many PMIDs of the list (fetching only those)."""
    import pandas as pd
    dag = load_mesh_dag()
    pmids = read_pmids()[:n_docs]
    known = mesh_names()
    rows, unmatched = [], set()
    for path in fetch_batches(pmids):
        for pmid, text, mesh in parse_articles(path):
            labels = sorted({m for m in mesh if m in dag})
            unmatched.update(m for m in mesh if m not in known)
            rows.append((str(pmid), tokenize(text), labels))
    docs = pd.DataFrame(rows, columns=["doc_id", "tokens", "labels"])
    if verbose:
        n_lab = int((docs["labels"].str.len() > 0).sum())
        print(f"PubMed / MeSH {BRANCH}: {len(dag)} descriptors, {len(docs)} abstracts "
              f"({n_lab} with a label in the branch); {len(unmatched)} descriptor "
              f"names not in the {MESH_YEAR} tree file (renamed or new) ignored")
    return docs, dag


def dag_edges(dag: dict):
    """``{child: [parents]}`` -> a pandas ``(child, parent)`` edge table (a missing
    parent marks the top descriptor)."""
    import pandas as pd
    rows = [(c, p) for c, ps in dag.items() for p in (ps or [None])]
    return pd.DataFrame(rows, columns=["child", "parent"])


if __name__ == "__main__":
    if "--refresh-pmids" in sys.argv:
        ids = select_pmids()
        write_pmids(ids)
        print(f"wrote {len(ids)} PMIDs to {PMID_FILE}")
    else:
        docs, dag = load()
        multi = sum(1 for ps in dag.values() if len(ps) > 1)
        print(f"{multi} descriptors have several parents in the branch")
        print(docs.head())
