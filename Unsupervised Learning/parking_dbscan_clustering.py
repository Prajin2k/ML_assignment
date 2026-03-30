import pandas as pd
from sklearn.cluster import DBSCAN
from sklearn.preprocessing import StandardScaler
import numpy as np

# Correct path for Unsupervised Learning folder
file_path = r"c:\Users\GEETHARANI\Desktop\ml assignment_prajin\Unsupervised Learning\parkingStream.csv"

print("Loading dataset...")
df = pd.read_csv(file_path)

print("Preprocessing data...")
# Calculate 'Density' as Occupancy / Capacity (how full the parking area is)
df['Density'] = np.where(df['Capacity'] > 0, df['Occupancy'] / df['Capacity'], 0)

# We will group by location (SystemCodeNumber) to aggregate density across all timestamps, 
# acting as the " Transit Profiles " over different areas.
# We take mean density and coordinates.
location_stats = df.groupby(['SystemCodeNumber', 'Latitude', 'Longitude']).agg(
    Avg_Density=('Density', 'mean'),
    Avg_Queue=('QueueLength', 'mean')
).reset_index()

# Select features for DBSCAN: Latitude, Longitude, and Avg_Density
# This groups areas that are geographically close and have similar densities.
features = ['Latitude', 'Longitude', 'Avg_Density']
X = location_stats[features]

print("Standardizing features...")
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

print("Running DBSCAN Clustering...")
# Using DBSCAN
# eps: max distance between two samples to be in same neighborhood
# min_samples: The number of samples in a neighborhood for a point to be considered a core point.
dbscan = DBSCAN(eps=0.5, min_samples=2)
location_stats['Cluster'] = dbscan.fit_predict(X_scaled)

print("\n--- DBSCAN Clustering Output ---")
num_clusters = len(set(location_stats['Cluster'])) - (1 if -1 in location_stats['Cluster'] else 0)
num_noise = list(location_stats['Cluster']).count(-1)

print(f"Estimated number of clusters: {num_clusters}")
print(f"Estimated number of noise points: {num_noise}")

print("\nCluster Profiles (Transit Profiles):")
for cluster in set(location_stats['Cluster']):
    if cluster == -1:
        name = "Noise/Outliers"
    else:
        name = f"Cluster {cluster} (Profile)"
    
    cluster_data = location_stats[location_stats['Cluster'] == cluster]
    avg_density = cluster_data['Avg_Density'].mean()
    avg_queue = cluster_data['Avg_Queue'].mean()
    count = len(cluster_data)
    
    # Assigning an arbitrary label based on density for explanation purposes
    label = "Quiet Zone"
    if avg_density > 0.7:
         label = "High-Traffic Hub"
    elif avg_density > 0.4:
         label = "Moderate-Traffic Area"
    
    print(f"\n{name} - Automatically categorized as: {label}")
    print(f" - Number of Locations: {count}")
    print(f" - Average Density (Occupancy %): {avg_density:.2%}")
    print(f" - Average Queue Length: {avg_queue:.2f}")

