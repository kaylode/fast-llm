import re


def check_if_chinese_exists(text: str) -> bool:
    """Check if the input text contains any Chinese characters."""
    chinese_characters = re.findall(r'[\u4e00-\u9fff]+', text)
    return len(chinese_characters) > 0




if __name__ == "__main__":
    test_strings = [
        "This is an English sentence.",
        "这是一个中文句子。",
        "This sentence contains 中文 characters.",
        "No Chinese here!"
    ]

    for s in test_strings:
        result = check_if_chinese_exists(s)
        print(f"Input: {s}\nContains Chinese: {result}\n")