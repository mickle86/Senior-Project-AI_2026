from PCA import *
from sklearn.datasets import load_sample_images

"""
Given a new image, recognize whether it is a face image or not. 
Test it on the left-out 2 × 35 subjects,
the left-out 10 × 5 subjects, and some "non-face" images
"""

def reconstruction_error(pca_model, image):
    projected = pca_model.transform([image])          #image into eighenface weights
    rebuilt = pca_model.inverse_transform(projected)[0] #weights -> image 
    return np.sqrt(np.mean((image - rebuilt) ** 2))    #how different

practice_pca = PCA(n_components=100).fit(X_train[y_train <= 30])

practice_errors = []
for image in X_train[y_train > 30]:
    practice_errors.append(reconstruction_error(practice_pca, image))

threshold = max(practice_errors) * 1.1
non_faces = []

for photo in load_sample_images().images:
    grey = cv2.cvtColor(photo, cv2.COLOR_RGB2GRAY)
    for top in [0,200]:
        for left in [0, 184, 368]:
           piece = grey[top:top+224, left:left+184]
           piece = cv2.resize(piece, (width1, height1))
           non_faces.append(piece.flatten())

groups = {
    "Known people (2 x 35)": X_test[y_test <= 35],
    "Unknown people (10 x 5)": X_test[y_test > 35],
    "Non-face images": non_faces,
}

all_errors = {}
for name, images in groups.items():
    errors = []
    for image in images:
        errors.append(reconstruction_error(pca, image))
    called_face = sum(1 for e in errors if e <= threshold)
    print(f"{name}: {called_face} out of {len(images)} called a face")
    all_errors[name] = errors


for name, errors in all_errors.items():
    plt.hist(errors, bins=20, alpha=0.6, label=name)

plt.axvline(threshold, color="red", linestyle="--", label="Threshold")
plt.xlabel("Reconstruction error")
plt.ylabel("Number of images")
plt.title("Faces vs. Non-faces")
plt.legend()
plt.show()