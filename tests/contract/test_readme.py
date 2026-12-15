import re
from pathlib import Path


README = Path(__file__).resolve().parents[2] / "README.md"


def test_readme_sections_follow_us5_order():
    readme = README.read_text(encoding="utf-8")
    headings = re.findall(r"^## (.+)$", readme, re.MULTILINE)
    expected = [
        "O problema",
        "A ideia",
        "Como funciona",
        "Resultados",
        "Como usar e reproduzir",
        "Limites",
        "Como citar",
        "Licença",
    ]
    assert [heading for heading in headings if heading in expected] == expected

    results = readme.split("## Resultados\n", 1)[1].split("\n## ", 1)[0]
    assert re.findall(r"<!-- results:\w+ -->", readme) == [
        "<!-- results:start -->",
        "<!-- results:end -->",
    ]
    assert "<!-- results:start -->" in results and "<!-- results:end -->" in results


def test_how_it_works_contains_two_mermaid_diagrams():
    readme = README.read_text(encoding="utf-8")
    section = readme.partition("\n## Como funciona\n")[2].partition("\n## ")[0]
    diagrams = re.findall(r"^```mermaid\n(.*?)^```$", section, re.MULTILINE | re.DOTALL)

    assert len(diagrams) >= 2, "Expected at least two Mermaid diagrams in Como funciona"
    for diagram in diagrams:
        assert re.search(r"^ *accDescr: +\S", diagram, re.MULTILINE)
