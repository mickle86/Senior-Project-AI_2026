from pathlib import Path
import os
import cv2
import matplotlib.pyplot as plt
from matplotlib.pyplot import imread
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.decomposition import PCA
from sklearn.preprocessing import normalize
from sklearn.svm import SVC
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay

#Reading in the data
X = []
y = []
base_dir = Path(__file__).resolve().parent / "att_faces"
filenames = sorted(base_dir.rglob("s*/*.pgm"))
if not filenames:
    raise FileNotFoundError(f"No .pgm files found inside {base_dir}")

for i in range(1, 41):
    folder_path = os.path.join(base_dir, f's{i}')

    for image in os.listdir(folder_path):
        img_path = os.path.join(folder_path, image)
        img = cv2.imread(img_path, 0)

        if img is None:
            continue

        height1, width1 = img.shape[:2]
        img_col = np.array(img, dtype='float64').flatten()
        X.append(img_col)
        y.append(i)

X = np.array(X)
y = np.array(y)
target_names = [f's{i}' for i in range(1, 41)]
#Training Split
X_train = []
X_test = []
y_train = []
y_test = []

for i in range(1, 41):
    indexes = np.where(y == i)[0]

    if i <= 35:
        X_train.extend(X[indexes[:8]])
        y_train.extend(y[indexes[:8]])
        X_test.extend(X[indexes[8:]])
        y_test.extend(y[indexes[8:]])

    else:
        X_test.extend(X[indexes])
        y_test.extend(y[indexes])

X_train = np.array(X_train)
X_test = np.array(X_test)
y_train = np.array(y_train)
y_test = np.array(y_test)

#PCA
pca = PCA(n_components=100).fit(X_train) #max 280
X_train_pca = pca.transform(X_train)
X_test_pca = pca.transform(X_test)



#Scoring the pca transformed data
#Show score
#Transformed
clf_pca = SVC(kernel='rbf', class_weight = 'balanced')
clf_pca.fit(X_train_pca, y_train)
print("Transformed accuracy:", clf_pca.score(X_test_pca, y_test))
#Non-transformed
clf_non = SVC(kernel='rbf', class_weight = 'balanced')
clf_non.fit(X_train, y_train)
print("Non-Transformed accuracy:",  clf_non.score(X_test, y_test))

y_pred_pca = clf_pca.predict(X_test_pca)
cm = confusion_matrix(y_test, y_pred_pca, labels=range(len(target_names)))

display = ConfusionMatrixDisplay(confusion_matrix = cm, display_labels=target_names)
display.plot(cmap = 'Blues', colorbar = False, xticks_rotation = "vertical")
plt.show()

print(classification_report(y_test, y_pred_pca, target_names=target_names))
