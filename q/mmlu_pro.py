"""MMLU-Pro prompts for log-prob scoring with the Gemma 4 chat template, thinking off.

Zero-shot: the question and the lettered options as one user turn, then the model turn opened
with "The answer is (" so the next token is the option letter. Score = argmax over the letter
tokens of the options present (up to 10, A-J).
"""
import json
LETTERS = "ABCDEFGHIJ"

def prompt(tok, item):
    opts = "\n".join(f"({LETTERS[i]}) {o}" for i, o in enumerate(item["options"]))
    user = (f"The following is a multiple choice question about {item['category']}.\n\n"
            f"{item['question']}\n\nOptions:\n{opts}\n\nAnswer with the letter of the correct option.")
    msgs = [{"role": "user", "content": user}]
    text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    return text + "The answer is ("

def letter_ids(tok):
    ids = [tok.encode(L, add_special_tokens=False) for L in LETTERS]
    assert all(len(i) == 1 for i in ids), ids
    return [i[0] for i in ids]

def load(path="data/mmlu_pro_2500.json"):
    return json.load(open(path))
