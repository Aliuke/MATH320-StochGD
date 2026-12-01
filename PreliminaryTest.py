"""Compare plain gradient descent (GD) with noisy SGD on two 2D functions:
a convex bowl (f1) and a non-convex function with many minima (f2)."""

from dataclasses import dataclass
from typing import Callable, Optional

import matplotlib.pyplot as plt
import numpy as np

# Seed notes:
# - Seed 320 is a "bad" seed for SGD, since it veers into a false minimum.
# - Seed 321 results in GD and SGD ending up in the same trough, but SGD can't
#   reach as close to the exact minimum.
# - If we slightly move the starting point, the situation can flip, where GD
#   always goes to a false minimum, but SGD doesn't always.
SEED = 321

DECAY = 0.025  # SGD learning-rate decay: alpha_i = alpha_0 / (1 + DECAY * i)


# --------------------------------------------------------------------------
# Functions and gradients
# --------------------------------------------------------------------------

def f1(x, y):
    """Convex bowl with its minimum at (-2, -2), where f1 = -1."""
    return ((x**2 + y**2) / 2) + 2*x + 2*y + 3


def grad_f1(x, y):
    return np.array([x + 2, y + 2])


def f2(x, y):
    """Non-convex function with many minima."""
    return 0.5 * np.sin(x*y) + np.cos(0.25 * np.e**y)


def grad_f2(x, y):
    return np.array([
        0.5 * y * np.cos(x*y),
        0.25 * (2*x*np.cos(x*y) - np.e**y * np.sin(0.25 * np.e**y)),
    ])


@dataclass
class Problem:
    """A function to minimize, plus what we need to measure error against it."""
    name: str
    f: Callable
    grad: Callable
    min_value: float                              # f(x*) at the minimum we measure error against
    minimum_point: Optional[tuple] = None         # (x, y) to mark on the contour plot, if known

    def error(self, point):
        return self.f(*point) - self.min_value


# f2 has many minima, so min_value is only the lowest one near the starting
# point, and no single minimum is marked on the plot. If you change the
# function, you will need to update min_value to match.
CONVEX = Problem("Convex", f1, grad_f1, min_value=-1.0, minimum_point=(-2, -2))
CONCAVE = Problem("Non-convex", f2, grad_f2, min_value=-1.5)


# --------------------------------------------------------------------------
# Optimization
# --------------------------------------------------------------------------

def run_descent(problem, start, alpha, sigma, iterations, decay=DECAY):
    """Run GD and noisy SGD side by side from the same start.

    Returns (gd_path, sgd_path, gd_error, sgd_error) as numpy arrays.
    """
    gd = start.astype(float)   # astype returns a copy, so `start` is untouched
    sgd = gd.copy()

    gd_path, sgd_path = [gd.copy()], [sgd.copy()]
    gd_error, sgd_error = [problem.error(gd)], [problem.error(sgd)]

    for i in range(iterations):
        # Ordinary gradient descent with a fixed learning rate
        gd -= alpha * problem.grad(*gd)

        # SGD with a decaying learning rate and gradient noise
        step = alpha / (1 + decay * i)
        noise = np.random.normal(0, sigma, size=2)
        sgd -= step * (problem.grad(*sgd) + noise)

        gd_path.append(gd.copy())
        sgd_path.append(sgd.copy())
        gd_error.append(problem.error(gd))
        sgd_error.append(problem.error(sgd))

    return (np.array(gd_path), np.array(sgd_path),
            np.array(gd_error), np.array(sgd_error))


# --------------------------------------------------------------------------
# Plotting
# --------------------------------------------------------------------------

def plot_paths(problem, gd_path, sgd_path, plot_range=(-5, 5)):
    """Contour plot of the function with both descent paths overlaid."""
    axis = np.linspace(*plot_range, 100)
    X, Y = np.meshgrid(axis, axis)

    plt.figure(figsize=(9, 7))
    plt.contour(X, Y, problem.f(X, Y), levels=25)

    plt.plot(gd_path[:, 0], gd_path[:, 1],
             marker='o', markersize=3, label='Gradient Descent')
    plt.plot(sgd_path[:, 0], sgd_path[:, 1],
             marker='o', markersize=3, label='Noisy SGD')

    if problem.minimum_point is not None:
        plt.scatter(*problem.minimum_point, color='red', marker='*', s=150,
                    label='Minimum')

    plt.xlabel('x')
    plt.ylabel('y')
    plt.title(f'Gradient Descent vs. Noisy SGD ({problem.name})')
    plt.legend()
    plt.grid()
    plt.show()


def plot_errors(problem, gd_error, sgd_error):
    """Log-scale plot of error (f(x_i) - f(x*)) against iteration."""
    plt.figure(figsize=(9, 7))
    plt.yscale('log')

    plt.plot(gd_error, label='Gradient Descent')
    plt.plot(sgd_error, label='Noisy SGD')

    plt.xlabel('Iterations')
    plt.ylabel('Error')
    plt.title(f'Optimization Error vs. Iterations ({problem.name})')
    plt.legend()
    plt.grid()
    plt.show()


def compare_descent(problem, start, alpha, sigma, iterations):
    """Run both optimizers on `problem` and show the path and error plots."""
    gd_path, sgd_path, gd_error, sgd_error = run_descent(
        problem, start, alpha, sigma, iterations)
    plot_paths(problem, gd_path, sgd_path)
    plot_errors(problem, gd_error, sgd_error)


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------

def main():
    np.random.seed(SEED)

    alpha = 0.1
    sigma = 1.0
    iterations = 50

    compare_descent(CONVEX, np.array([4.0, 4.0]), alpha, sigma, iterations)

    # I chose this starting point because it has high variance for SGD
    # depending on the seed.
    compare_descent(CONCAVE, np.array([1.9, 0.73]), alpha, sigma, iterations)


if __name__ == "__main__":
    main()