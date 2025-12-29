import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score
from sklearn.impute import SimpleImputer
import numpy as np

# 1. Charger les données
data = pd.read_csv("Microsoft_malware_dataset_min.csv")

# 2. Supprimer la variable cible
X = data.drop("OsPlatformSubRelease", axis=1, errors="ignore")

# 3. Encodage des colonnes catégorielles
X = pd.get_dummies(X)

# 4. Imputer les valeurs manquantes
imputer = SimpleImputer(strategy="mean")
X_imputed = imputer.fit_transform(X)

# 5. Normaliser les données
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_imputed)

# 6. Trouver le nombre optimal de clusters
inertia = []
silhouette = []
K_range = range(2, 11)

for k in K_range:
    kmeans = KMeans(n_clusters=k, random_state=42)
    kmeans.fit(X_scaled)
    inertia.append(kmeans.inertia_)

    sample_size = min(10000, X_scaled.shape[0])
    idx = np.random.choice(X_scaled.shape[0], sample_size, replace=False)
    silhouette.append(silhouette_score(X_scaled[idx], kmeans.labels_[idx]))

plt.figure(figsize=(12, 5))
plt.subplot(1, 2, 1)
plt.plot(K_range, inertia, 'o-')
plt.title("Méthode du coude")
plt.xlabel("k")
plt.ylabel("Inertia")

plt.subplot(1, 2, 2)
plt.plot(K_range, silhouette, 'o-')
plt.title("Score de silhouette (échantillon)")
plt.xlabel("k")
plt.ylabel("Silhouette")
plt.show()

# 7. Appliquer KMeans avec k optimal
k_optimal = K_range[silhouette.index(max(silhouette))]
kmeans = KMeans(n_clusters=k_optimal, random_state=42)
clusters = kmeans.fit_predict(X_scaled)

# 8. Interprétation des résultats
print("Nombre de clusters choisi :", k_optimal)
print("Répartition des points par cluster :")
print(pd.Series(clusters).value_counts())