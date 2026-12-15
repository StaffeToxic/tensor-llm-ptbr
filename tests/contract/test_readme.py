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
