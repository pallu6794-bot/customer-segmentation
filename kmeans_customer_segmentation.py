#Task 2-Customer Segmentation using Kmeans
#Internship project
#Author-Pallavi

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

data=pd.read_csv("data.csv")
print(data.head())
print(data.columns)
X=data[['Annual Income (k$)','Spending Score (1-100)']].values

print(data.columns)
print("Shape of X:",X.shape)

from sklearn.cluster import KMeans

wcss=[] #this line must be before the loop

for i in range(1,11): #not (1,4)
    kmeans=KMeans(n_clusters=i,init='k-means++',random_state=42)
    kmeans.fit(X)
    wcss.append(kmeans.inertia_)
print("WCSS values:",wcss)
print("Length:",len(wcss))


plt.plot(range(1,len(wcss)+1),wcss,marker='o')  #correct plotting
plt.title("Elbow Method")
plt.xlabel("Number of Clusters")
plt.ylabel("WCSS")
plt.show()

kmeans=KMeans(n_clusters=5,init='k-means++',random_state=42)
y_kmeans=kmeans.fit_predict(X)

plt.scatter(X[y_kmeans==0,0],X[y_kmeans==0,1])
plt.scatter(X[y_kmeans==1,0],X[y_kmeans==1,1])
plt.scatter(X[y_kmeans==2,0],X[y_kmeans==2,1])
plt.scatter(X[y_kmeans==3,0],X[y_kmeans==3,1])
plt.scatter(X[y_kmeans==4,0],X[y_kmeans==4,1])

plt.scatter(kmeans.cluster_centers_[:,0],kmeans.cluster_centers_[:,1],s=200)
plt.title('Customer Clusters')
plt.xlabel('Annual Income')
plt.ylabel('Spending Score')
plt.show()
