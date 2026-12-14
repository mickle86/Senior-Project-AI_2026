from PCA import *
from sklearn.metrics import r2_score
from sklearn.metrics import mean_squared_error
from math import sqrt
# Question 1
#display the first 10 eigenfaces
fig, axes = plt.subplots(2, 5, figsize=(12, 6))

for i, ax in enumerate(axes.flat):
    eigenface = pca.components_[i].reshape(height1, width1)
    ax.imshow(eigenface, cmap='gray')
    ax.set_title(f"Eigenface {i+1}")
    ax.axis('off')

plt.tight_layout()
plt.show()

#Question 2
# Number of eigenface components
components = [5, 10, 20, 40, 60, 80, 100]
rmse_values = []

for n in components:
    rconface = (X_test_pca[:, :n] @ pca.components_[:n]) + pca.mean_
    r2 = r2_score(X_test, rconface)
    rmse = sqrt(mean_squared_error(X_test, rconface))
    nrmse = rmse / sqrt(np.mean(X_test**2))

    rmse_values.append(rmse)

# Graph
plt.figure(figsize=(10, 5))
plt.plot(components, rmse_values, marker='o')

plt.xlabel("Number of Eigenfaces")
plt.ylabel("RMSE")
plt.title("Reconstruction Error of Eigenfaces")

plt.xticks(components)
plt.grid()
plt.show()