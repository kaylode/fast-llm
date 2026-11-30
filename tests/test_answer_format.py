import pytest

from fastllm.tools.answer_format import match_choice, numbers_in, parse_options

HIKE = ("Members of the Hiking Club hiked for 2.4 hours covering 2.5 miles each hour. How far did the members hike\n"
        "Choose from list below: \n\tA. 4.9 miles\n\tB. 5.8 miles\n\tC. 6.0 miles\n\tD. 6.3 miles")
MEAN = "What was her mean score?\nChoose from list below: \n\tA. 92\n\tB. 93\n\tC. 94.5\n\tD. 95"
PARTS = ("At that rate how many parts can she produce in 35 hours?\nChoose from list below: \n"
         "\tA. 220 parts\n\tB. 770 parts\n\tC. 4 parts\n\tD. 110 parts")
LUNCH = "How much money does Maria spend?\nChoose from list below: \n\tA. $40 \n\tB. $45 \n\tC. $50 \n\tD. $59 "
ROOT = ("Simplify: $$\\sqrt{\\sqrt[3]{\\sqrt{\\frac{1}{729}}}}$$\nChoose from list below: \n"
        "\tA. \\frac{3\\sqrt{3}}{3}\n\tB. \\frac{1}{3}\n\tC. \\sqrt{3}\n\tD. \\frac{\\sqrt{3}}{3}")
SEQ = ("Which number pattern follows the same rule?\nChoose from list below: \n\tA. 5, 20, 25, 30, 35...\n"
       "\tB. 13, 18, 23, 28, 33...\n\tC. 12, 27, 42, 57, 72...\n\tD. 15, 30, 40, 55, 65...")


@pytest.mark.parametrize("question,printed,expected", [
    (HIKE, "The distance hiked is 6.0 miles.", "C. 6.0 miles"),
    (MEAN, "Jane's mean score is: 93.0", "B. 93"),
    (PARTS, "The worker can produce 110.0 parts in 35 hours", "D. 110 parts"),   # 35 matches no option
    (LUNCH, "Total weekly lunch expense: 45", "B. $45"),
    (ROOT, "0.5773502691896258", "D. \\frac{\\sqrt{3}}{3}"),                    # LaTeX option
])
def test_maps_computed_value_to_the_option(question, printed, expected):
    assert match_choice(question, printed) == expected


def test_ambiguous_or_unmatched_returns_none():
    assert match_choice(MEAN, "between 92 and 95") is None          # two options match
    assert match_choice(MEAN, "no numbers here") is None
    assert match_choice(MEAN, "88") is None
    assert match_choice(SEQ, "12, 27, 42") is None                  # sequences are not matched on numbers
    assert match_choice("What is 2+2?", "4") is None                # not multiple choice


def test_option_parsing():
    assert parse_options(MEAN) == {"A": "92", "B": "93", "C": "94.5", "D": "95"}
    assert parse_options("Pick one.\nB. x\nC. y") == {}             # must start at A
    no_header = "Which came first?\nA. The founding of Rhode Island\nB. Yale College"
    assert list(parse_options(no_header)) == ["A", "B"]


def test_number_extraction():
    assert numbers_in("x = 13,382.26 and 3/4, also -2e3") == [0.75, 13382.26, 3.0, 4.0, -2000.0]
