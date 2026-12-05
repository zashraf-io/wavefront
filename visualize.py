# Member 3: .mat loader and matplotlib plotting utilities

import numpy as np
import scipy.io as sio
import matplotlib.pyplot as plt
from matplotlib.patches import Patch


def load_maze_mat(filepath):
    # Load 'map' key from .mat file and return as 2D list of Python ints
    mat = sio.loadmat(filepath)
    raw = mat["map"]
    return [[int(cell) for cell in row] for row in raw]


def plot_trajectory(map_grid, trajectory, title="Trajectory Map", save_path=None):
    # Convert map_grid to a NumPy array without modifying the original input
    grid = np.array(map_grid)
    rows, cols = grid.shape

    # Define RGB colors (values from 0.0 to 1.0) matching the project PDF
    dark_blue = [0.0, 0.0, 0.55]      # Obstacles / walls (1)
    light_green = [0.4, 0.9, 0.4]     # Goal cell (2)
    dark_red = [0.55, 0.0, 0.0]       # Trajectory path
    bright_blue = [0.0, 0.5, 1.0]     # Start cell

    # Start with an all-white RGB image for free space (0)
    img = np.ones((rows, cols, 3), dtype=float)
    img[grid == 1] = dark_blue
    img[grid == 2] = light_green

    # Paint the 1-indexed trajectory if a path was found
    plot_title = title
    if trajectory is None or len(trajectory) == 0:
        plot_title = title + " (No Path Found)"
    else:
        # Paint every cell along the path dark red
        for point in trajectory:
            r = int(point[0]) - 1
            c = int(point[1]) - 1
            if 0 <= r < rows and 0 <= c < cols:
                img[r, c] = dark_red

        # Paint the start cell bright blue
        start_r = int(trajectory[0][0]) - 1
        start_c = int(trajectory[0][1]) - 1
        if 0 <= start_r < rows and 0 <= start_c < cols:
            img[start_r, start_c] = bright_blue

        # Paint the goal cell light green
        goal_r = int(trajectory[-1][0]) - 1
        goal_c = int(trajectory[-1][1]) - 1
        if 0 <= goal_r < rows and 0 <= goal_c < cols:
            img[goal_r, goal_c] = light_green

    # Pick a larger figure size for big mazes so 1-pixel paths stay readable
    if rows > 50 or cols > 50:
        fig_size = (8, 8)
    else:
        fig_size = (7, 5)

    plt.figure(figsize=fig_size)
    plt.imshow(img, interpolation="nearest")
    plt.title(plot_title)
    plt.axis("off")

    # Add a simple legend placed below the map so it does not cover cells
    legend_items = [
        Patch(facecolor=dark_blue, label="Obstacle"),
        Patch(facecolor=bright_blue, label="Start"),
        Patch(facecolor=light_green, label="Goal"),
        Patch(facecolor=dark_red, label="Path"),
    ]
    plt.legend(
        handles=legend_items,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.02),
        ncol=4,
        frameon=False,
    )

    if save_path is not None:
        plt.savefig(save_path, dpi=200, bbox_inches="tight")
        plt.close()
    else:
        plt.show()
        plt.close()


def plot_value_map(value_map, title="Wavefront Value Map", save_path=None):
    # Copy value_map into a float NumPy array without mutating the input
    raw_grid = np.array(value_map)
    data = raw_grid.astype(float)
    rows, cols = data.shape

    # Mask walls (1) and unreachable cells (0) so they stand out from distances
    data[data <= 1] = np.nan

    # Use viridis colormap with a dark color for masked cells
    cmap = plt.get_cmap("viridis").copy()
    cmap.set_bad(color="#222222")

    # Pick a readable figure size depending on grid dimensions
    if rows > 50 or cols > 50:
        fig_size = (8, 8)
    else:
        fig_size = (9, 6)

    plt.figure(figsize=fig_size)
    plt.imshow(data, cmap=cmap, interpolation="nearest")
    plt.colorbar(label="Wavefront Distance Value")
    plt.title(title)
    plt.axis("off")

    # Show integer distance values inside each cell on small grids only
    if rows <= 25 and cols <= 25:
        valid_values = data[~np.isnan(data)]
        if len(valid_values) > 0:
            mid_val = (np.min(valid_values) + np.max(valid_values)) / 2.0
        else:
            mid_val = 0.0

        for r in range(rows):
            for c in range(cols):
                val = int(raw_grid[r, c])
                if val <= 1:
                    text_color = "#aaaaaa"
                elif val > mid_val:
                    text_color = "black"
                else:
                    text_color = "white"

                plt.text(
                    c,
                    r,
                    str(val),
                    ha="center",
                    va="center",
                    color=text_color,
                    fontsize=8,
                )

    if save_path is not None:
        plt.savefig(save_path, dpi=200, bbox_inches="tight")
        plt.close()
    else:
        plt.show()
        plt.close()
