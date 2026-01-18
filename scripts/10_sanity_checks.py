from src.metrics import exact_match, fuzzy_match

def main():
    assert exact_match("Paris", "Paris") == 1
    assert exact_match("paris", "Paris") == 1
    assert fuzzy_match("William Shakespeare", "Shakespeare") == 1
    print("Sanity checks passed.")

if __name__ == "__main__":
    main()
