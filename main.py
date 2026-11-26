from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, ConfusionMatrixDisplay

ROOT = Path(__file__).resolve().parent
df = pd.read_csv(ROOT / "iris.csv")
features = ["sepal_length", "sepal_width", "petal_length", "petal_width"]
X, y = df[features], df["species"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

models = {
    "K-Nearest Neighbors": make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5)),
    "Decision Tree": DecisionTreeClassifier(max_depth=4, random_state=42),
}
results = {}
for name, model in models.items():
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    accuracy = accuracy_score(y_test, predictions)
    results[name] = (model, accuracy, predictions)
    print(f"\n{name}")
    print(f"Accuracy: {accuracy:.3f}")
    print(classification_report(y_test, predictions, zero_division=0))

best_name = max(results, key=lambda name: results[name][1])
best_model, best_accuracy, best_predictions = results[best_name]
print(f"Best model: {best_name} ({best_accuracy:.3f} accuracy)")
print("\nConfusion matrix:")
print(confusion_matrix(y_test, best_predictions))

out = ROOT / "outputs"
out.mkdir(exist_ok=True)
disp = ConfusionMatrixDisplay.from_predictions(y_test, best_predictions, xticks_rotation=30)
disp.ax_.set_title(f"{best_name} — Confusion Matrix")
plt.tight_layout()
plt.savefig(out / "confusion_matrix.png", dpi=150)
print(f"Chart saved to: {out / 'confusion_matrix.png'}")
