from PCA import *
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

"""
Given a new face image,
identify and label it to the correct person in the training set.

"""


#Keep only test faces of people in the training set
known = y_test <= 35
X_test_known = X_test_pca[known]
y_test_known = y_test[known]

scaler = StandardScaler().fit(X_train_pca)
X_train_scaled = scaler.transform(X_train_pca)
X_test_scaled = scaler.transform(X_test_known)


#train logistic reg.
model = LogisticRegression(max_iter=5000)
model.fit(X_train_scaled, y_train)

predictions = model.predict(X_test_scaled)
correct = np.sum(predictions == y_test_known)
print(f"Logistic Regression correctly identified: {correct} out of {len(y_test_known)}")
print(f"Logistic Regression accuracy: {correct / len(y_test_known):.0%}")

#train SVM
svm_model = SVC(kernel="rbf", class_weight="balanced")
svm_model.fit(X_train_scaled, y_train)

svm_predictions = svm_model.predict(X_test_scaled)
svm_correct = np.sum(svm_predictions == y_test_known)
print(f"SVM correctly identified: {svm_correct} out of {len(y_test_known)}")
print(f"SVM accuracy: {svm_correct / len(y_test_known):.0%}")

#show labeled examples
test_images = X_test[known]
fig, axes = plt.subplots(2, 5, figsize=(12, 6))

for i, ax in enumerate(axes.flat):
    index = i * 7   # pick faces from different people
    ax.imshow(test_images[index].reshape(height1, width1), cmap="gray")

    real = y_test_known[index]
    guess = predictions[index]
    color = "green" if real == guess else "red"

    ax.set_title(f"Real: s{real}\nGuess: s{guess}", color=color)
    ax.axis("off")

plt.suptitle("Face identification with logistic regression")
plt.tight_layout()
plt.show()
