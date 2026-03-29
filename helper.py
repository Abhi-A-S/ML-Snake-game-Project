import matplotlib.pyplot as plt
from IPython import display
import os

# Set matplotlib to interactive mode
plt.ion()


def plot(scores, mean_scores):
    display.clear_output(wait=True)  # Clear the previous output
    plt.clf()  # Clear the current figure

    plt.title("Training...")
    plt.xlabel("Number of Games")
    plt.ylabel("Score")

    plt.plot(scores)
    plt.plot(mean_scores)
    plt.legend(["Score", "Mean Score"], loc="upper left")

    plt.ylim(ymin=0)

    plt.text(
        len(scores) - 1, scores[-1], str(scores[-1])
    )  # Add the last score value as text on the plot

    plt.text(
        len(mean_scores) - 1, mean_scores[-1], str(mean_scores[-1])
    )  # Add the last mean score value as text on the plot

    plt.show(block=False)  # Show the plot without blocking the program execution
    plt.pause(0.1)  # Pause for a short duration to allow the plot to update


def save_plot(scores, mean_scores):
    # Check if the "plots" directory exists, and create it if it doesn't
    if not os.path.exists("plots"):
        os.makedirs("plots", exist_ok=True)

    # Clear the current plot to prepare for a new one
    plt.clf()

    # Plot the scores and mean scores over time
    plt.ylabel("Score")
    plt.xlabel("Number of Games")
    plt.plot(scores)
    plt.plot(mean_scores)
    plt.ylim(ymin=0) # Ensure the y-axis starts at 0
    plt.text(len(scores) - 1, scores[-1], str(scores[-1])) # Display the latest score on the plot
    plt.text(len(mean_scores) - 1, mean_scores[-1], str(mean_scores[-1])) # Display the latest mean score on the plot

    # Save the plot to a file with a unique name based on the number of games
    # Use a try-except block to handle potential file saving errors
    try:
        # Find the latest game number from existing files to ensure unique naming
        existing_plots = [f for f in os.listdir("plots") if f.startswith("game_") and f.endswith(".png")]
        game_numbers = [int(f.split("_")[1].split(".")[0]) for f in existing_plots]
        n_games = max(game_numbers) + 1 if game_numbers else 1

        # Save the figure to a PNG file in the "plots" directory
        plt.savefig(f'plots/game_{n_games}.png')

    except Exception as e:
        print(f"Error saving plot: {e}")

    # plt.show() # Optionally display the plot window (commented out for training)
