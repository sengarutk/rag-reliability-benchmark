from src.plotting import plot_runs

def main():
    plot_runs("runs/runs.csv", "runs/plots")
    print("Plots written to runs/plots")

if __name__ == "__main__":
    main()
