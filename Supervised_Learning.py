import pandas as pd
import matplotlib.pyplot as plt
from ydata_profiling import ProfileReport

from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, auc, roc_curve
from sklearn.preprocessing import LabelEncoder, label_binarize

# Charger le dataset
data = pd.read_csv('Microsoft_malware_dataset_min.csv')
print(data.head(), data.info(), data.describe())

# Profiling (optionnel)
'''profile = ProfileReport(data)
profile.to_file('dataset_profile.html')'''

# Handle Missing and corrupted values
print(data.isnull().sum())
'''data.fillna(data.mean(), inplace=True)'''

# Identifier les doublons
duplicates = data[data.duplicated()]
print(duplicates)

# Remove duplicates, if they exist
data_cleaned = data.drop_duplicates()
print(f"Dataset après suppression des doublons :\n{data_cleaned}")

# Handle outliers uniquement sur les colonnes numériques
numeric_cols = data_cleaned.select_dtypes(include=['float64', 'int64']).columns
Q1 = data_cleaned[numeric_cols].quantile(0.25)
Q3 = data_cleaned[numeric_cols].quantile(0.75)
IQR = Q3 - Q1

lower_bound = Q1 - 1.5 * IQR
upper_bound = Q3 + 1.5 * IQR

data_no_outliers = data_cleaned[~((data_cleaned[numeric_cols] < lower_bound) |
                                  (data_cleaned[numeric_cols] > upper_bound)).any(axis=1)]
print(f"Dataset après suppression des outliers :\n{data_no_outliers}")

# Encode categorical features
data_encoded = pd.get_dummies(data_no_outliers, columns=['Census_OSEdition'])

# Encode target (OsPlatformSubRelease)
le = LabelEncoder()
Y = le.fit_transform(data_no_outliers['OsPlatformSubRelease'])

# Définir X (toutes les colonnes sauf la cible)
X = data_encoded.drop(['OsPlatformSubRelease'], axis=1, errors='ignore')

# Split train/test
X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=0.2, random_state=42)

# Appliquer Decision Tree
DT_model = DecisionTreeClassifier(random_state=42)
DT_model.fit(X_train, Y_train)
Y_Pred = DT_model.predict(X_test)
print('Accuracy Score : ', round(accuracy_score(Y_Pred, Y_test), 2))

# ROC multiclasse (One-vs-Rest)
classes = le.classes_
Y_test_bin = label_binarize(Y_test, classes=range(len(classes)))
Y_pred_proba = DT_model.predict_proba(X_test)

fpr = dict()
tpr = dict()
roc_auc = dict()

for i in range(len(classes)):
    fpr[i], tpr[i], _ = roc_curve(Y_test_bin[:, i], Y_pred_proba[:, i])
    roc_auc[i] = auc(fpr[i], tpr[i])

# Tracer la ROC pour chaque classe
plt.figure()
for i in range(len(classes)):
    plt.plot(fpr[i], tpr[i], label=f'ROC curve (class {classes[i]}) AUC = {roc_auc[i]:.2f}')

plt.plot([0, 1], [0, 1], 'r--')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Curve (One-vs-Rest)')
plt.legend()
plt.show()

# Améliorer la performance du modèle
DT_model = DecisionTreeClassifier(max_depth=5, criterion='entropy', min_samples_split=10, random_state=42)
DT_model.fit(X_train, Y_train)