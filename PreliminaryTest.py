import numpy as np
import matplotlib.pyplot as plt

# notice that seed 320 is a "bad" seed for SGD, since it veers into a false minimum.
# 321 results in GD and SGD ending up in the same trough, but SGD can't reach as close to the exact minimum.
# If we slightly move the starting point, the situation can flip, 
# where GD always goes to a false minimum, but SGD doesn't always.
np.random.seed(321)

def f1(x, y):
    return (((x**2)+(y**2)) / 2) + 2*x + 2*y + 3

def f2_concave(x, y):
    return (0.5*(np.sin(x*y)))+(np.cos(0.25*(np.e**y)))

def grad_f1(x, y):
    return np.array([x+2, y+2])

def grad_f2(x, y):
    return np.array([0.5*y*np.cos(x*y), 0.25*((2*x*np.cos(x*y))-(np.e**y*(np.sin(0.25*np.e**y))))])

def concave_descent(alpha, sigma, iterations, start):
    # Store paths
    gd_path = [start.copy()]
    sgd_path = [start.copy()]

    gd = start.copy()
    sgd = start.copy()

    gd_error = [f2_concave(*gd) + 1]
    sgd_error = [f2_concave(*sgd) + 1]

    alpha_0 = alpha
    decay = 0.025

    for i in range(iterations):

        # Ordinary gradient descent
        gd -= alpha_0 * grad_f2(*gd)
        gd_path.append(gd.copy())

        # SGD with decaying learning rate
        alpha = alpha_0 / (1 + decay * i)

        noise = np.random.normal(0, sigma, size=2)
        sgd -= alpha * (grad_f2(*sgd) + noise)
        sgd_path.append(sgd.copy())

        # This code is pretty terrible
        # If you want to change the function then you will need to modify \/this\/ to match the expected minimum.
        # Also for this function we have many minima but this is the lowest nearby to the starting point.

        gd_error.append(f2_concave(*gd) + 1.5) # we add 1.5 because the minimum f(x*) = -1.5 -> y_i - x_i = error
        sgd_error.append(f2_concave(*sgd) + 1.5)

    gd_path = np.array(gd_path)
    sgd_path = np.array(sgd_path)

    # Plot the function's contour
    x = np.linspace(-5, 5, 100)
    y = np.linspace(-5, 5, 100)
    X, Y = np.meshgrid(x, y)
    Z = f2_concave(X, Y)

    plt.figure(figsize=(9, 7))
    plt.contour(X, Y, Z, levels=25)

    plt.plot(gd_path[:, 0], gd_path[:, 1],
            marker='o', markersize=3, label='Gradient Descent')

    plt.plot(sgd_path[:, 0], sgd_path[:, 1],
            marker='o', markersize=3, label='Noisy SGD')

    plt.xlabel('x')
    plt.ylabel('y')
    plt.title('Gradient Descent vs. Noisy SGD')
    plt.legend()
    plt.grid()
    plt.show()


    plt.figure(figsize=(9, 7))
    plt.yscale('log')

    plt.plot(gd_error, label='Gradient Descent')
    plt.plot(sgd_error, label='Noisy SGD')

    plt.xlabel('Iterations')
    plt.ylabel('Error')
    plt.title('Optimization Error vs. Iterations')
    plt.legend()
    plt.grid()
    plt.show()

def convex_descent(alpha, sigma, iterations, start):
    # Store paths
        gd_path = [start.copy()]
        sgd_path = [start.copy()]
    
        gd = start.copy()
        sgd = start.copy()
    
        gd_error = [f1(*gd) + 1]
        sgd_error = [f1(*sgd) + 1]
    
        alpha_0 = alpha
        decay = 0.025
    
        for i in range(iterations):
    
            # Ordinary gradient descent
            gd -= alpha_0 * grad_f1(*gd)
            gd_path.append(gd.copy())
    
            # SGD with decaying learning rate
            alpha = alpha_0 / (1 + decay * i)
    
            noise = np.random.normal(0, sigma, size=2)
            sgd -= alpha * (grad_f1(*sgd) + noise)
            sgd_path.append(sgd.copy())
    
            gd_error.append(f1(*gd) + 1) # we add one because the minimum f(x*) = -1 -> y_i - x_i = error
            sgd_error.append(f1(*sgd) + 1)
    
        gd_path = np.array(gd_path)
        sgd_path = np.array(sgd_path)
    
        # Plot the function's contour
        x = np.linspace(-5, 5, 100)
        y = np.linspace(-5, 5, 100)
        X, Y = np.meshgrid(x, y)
        Z = f1(X, Y)
    
        plt.figure(figsize=(9, 7))
        plt.contour(X, Y, Z, levels=25)
    
        plt.plot(gd_path[:, 0], gd_path[:, 1],
                marker='o', markersize=3, label='Gradient Descent')
    
        plt.plot(sgd_path[:, 0], sgd_path[:, 1],
                marker='o', markersize=3, label='Noisy SGD')
    
        plt.scatter(-2, -2, color='red', marker='*', s=150,
                    label='Minimum')
    
        plt.xlabel('x')
        plt.ylabel('y')
        plt.title('Gradient Descent vs. Noisy SGD')
        plt.legend()
        plt.grid()
        plt.show()
    
    
        plt.figure(figsize=(9, 7))
        plt.yscale('log')
    
        plt.plot(gd_error, label='Gradient Descent')
        plt.plot(sgd_error, label='Noisy SGD')
    
        plt.xlabel('Iterations')
        plt.ylabel('Error')
        plt.title('Optimization Error vs. Iterations')
        plt.legend()
        plt.grid()
        plt.show()

# Parameters
alpha = 0.1
sigma = 1.0
iterations = 50

start = np.array([4.0, 4.0])

convex_descent(alpha, sigma, iterations, start)

# I chose this starting point because it has high variance for SGD depending on the seed.
concave_descent(alpha, sigma, iterations, np.array([1.9, 0.73]))

