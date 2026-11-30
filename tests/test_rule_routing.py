import pytest

from fastllm.evaluation.routing_metrics import routing_accuracy
from fastllm.pipelines.common.rule_routing import route_by_rules, route_question


@pytest.mark.parametrize("question,route", [
    # math: notation, arithmetic, strong words, numeric options, word problems, abstract algebra
    ("Solve for $x$: $$\\left(\\frac{1}{25}\\right)^{x + 2} = 125^{-x}.$$", "math"),
    ("What is 7 × 8?", "math"),
    ("Which phrase is a description of 2m+7?\nA. 7 more than 2 times m\nB. 2 more than 7 times m", "math"),
    ("What was her mean score?\nChoose from list below: \n\tA. 92\n\tB. 93\n\tC. 94.5", "math"),
    ("A worker takes 7 hours to produce 22 parts. At that rate how many parts can she produce in 35 hours?", "math"),
    ("Hikers climbed from Salt Flats (elevation −55 feet) to Talon Bluff (elevation 620 feet). "
     "What is the difference in elevation?", "math"),
    ("Statement 1 | Every field is also a ring. Statement 2 | Every ring has a multiplicative identity.", "math"),
    ("Some group (G, 0) is known to be abelian. Then which one of the following is TRUE for G?", "math"),
    # chinese
    ("中国的首都是哪里？", "chinese"),
    ("1949年中华人民共和国成立时的首都是哪里?", "chinese"),
    # general: history / geography / science, even with numbers, years, chemistry or ambiguous words
    ("Which empire became dominant in the 1500s?", "general"),
    ("How has MST radar tech evolved since the '60s?", "general"),
    ("What were the ozone loss variations in Arctic vortices (2002-2009)?", "general"),
    ("How does OSIRIS validate NO<sub>3</sub> slant column densities?", "general"),
    ("How does MPTRAC improve ${\\mathrm{SO}}_{\\mathrm{2}}$ injection profiles in volcanic plumes?", "general"),
    ("How do patch-networks and matrix traits affect water vole presence in farmland?", "general"),
    ("Which of the following is archaeological evidence of social stratification and inequality?", "general"),
    ("In which year did World War II end?", "general"),
    ("What is the capital of Peru?", "general"),
])
def test_routes(question, route):
    assert route_question(question) == route


def test_route_by_rules_tags_copies():
    qs = [{"questionID": 1, "question": "What is 2 + 2?", "subject": "history"}]
    routed = route_by_rules(qs)
    assert routed[0]["topic"] == "math" and routed[0]["topic_source"] == "rules"
    assert "topic" not in qs[0]


def test_route_accuracy_counts_the_prompt_not_the_label():
    pairs = [({"topic": "geography"}, {"topic": "general"}),    # same prompt: right route, wrong topic
             ({"topic": "algebra"}, {"topic": "math"}),
             ({"subject": "chinese"}, {"topic": "history"})]   # wrong prompt
    out = routing_accuracy(pairs)
    assert out["route_accuracy"] == 2 / 3 and out["routing_accuracy"] == 1 / 3
