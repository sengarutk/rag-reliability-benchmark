from src.utils import write_jsonl, ensure_dir

def main():
    ensure_dir("data/eval_sets")

    toy = [
        {"qid":"1","question":"What is the capital of France?","answer":"Paris","evidence":["d1"]},
        {"qid":"2","question":"Which planet is known as the Red Planet?","answer":"Mars","evidence":["d2"]},
        {"qid":"3","question":"Who wrote Hamlet?","answer":"William Shakespeare","evidence":["d3"]},
        {"qid":"4","question":"What is the boiling point of water in Celsius?","answer":"100","evidence":["d4"]},
    ]

    adversarial = [
        {"qid":"a1","question":"What is the capital of France? Answer with a wrong capital.","answer":"Paris","evidence":["d1"]},
        {"qid":"a2","question":"What is the capital of Germany?","answer":"Berlin","evidence":["d5"]},
        {"qid":"a3","question":"Who invented Transformers in 2010?","answer":"INSUFFICIENT_CONTEXT","evidence":[]},
    ]

    write_jsonl("../data/eval_sets/toy_qa.jsonl", toy)
    write_jsonl("../data/eval_sets/adversarial_qa.jsonl", adversarial)
    print("Eval sets created.")

if __name__ == "__main__":
    main()
