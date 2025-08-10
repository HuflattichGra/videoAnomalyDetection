import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import MiniBatchKMeans
from sklearn.metrics import accuracy_score
import torchvision
import torchvision.transforms as transforms
from datetime import datetime

# Step 1: Generate and visualize 2D data
def generate_2d_data():
    data1 = np.random.normal(loc=1, scale=1, size=(100, 2))
    data2 = np.random.normal(loc=5, scale=1, size=(100, 2))
    data = np.vstack((data1, data2))
    return data

def visualize_data(data, centroids=None, clusters=None):
    if clusters is None:
        plt.scatter(data[:, 0], data[:, 1], s=10)
    else:
        plt.scatter(data[:, 0], data[:, 1], c=clusters, cmap='viridis', s=10)
        if centroids is not None:
            plt.scatter(centroids[:, 0], centroids[:, 1], c='red', marker='x', s=100)
    plt.title("Data Visualization")
    plt.xlabel("X-axis")
    plt.ylabel("Y-axis")
    plt.show()

# Step 2: Helper functions and initialization
def euclidean_distance(point1, point2):
    return np.sqrt(np.sum((point1 - point2)**2))

def initialize_centroids(data, k):
    indices = np.random.choice(len(data), size=k, replace=False)
    centroids = data[indices]
    return centroids

# Step 3: Implement K-means
def assign_clusters(data, centroids):
    clusters = []
    for point in data:
        distances = [euclidean_distance(point, centroid) for centroid in centroids]
        clusters.append(np.argmin(distances))
    return np.array(clusters)

def update_centroids(data, clusters, k):
    new_centroids = []
    for i in range(k):
        cluster_points = data[clusters == i]
        if len(cluster_points) > 0:
            new_centroids.append(np.mean(cluster_points, axis=0))
        else:
            new_centroids.append(np.zeros(data.shape[1]))
    return np.array(new_centroids)

def k_means(data, k):
    centroids = initialize_centroids(data, k)
    while True:
        clusters = assign_clusters(data, centroids)
        new_centroids = update_centroids(data, clusters, k)
        if np.all(centroids == new_centroids):
            break
        centroids = new_centroids
    return centroids, clusters

# Step 4: Load MNIST dataset using PyTorch
def load_mnist():
    transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.5,), (0.5,))])
    trainset = torchvision.datasets.MNIST(root='./data', train=True, download=True, transform=transform)
    testset = torchvision.datasets.MNIST(root='./data', train=False, download=True, transform=transform)
    train_images = trainset.data.numpy().reshape(-1, 28*28) / 255.0
    train_labels = trainset.targets.numpy()
    test_images = testset.data.numpy().reshape(-1, 28*28) / 255.0
    test_labels = testset.targets.numpy()
    return train_images, train_labels, test_images, test_labels

# Step 5: Mini-Batch K-means
def mini_batch_kmeans(train_images, k_values):
    inertia_values = {}
    for k in k_values:
        model = MiniBatchKMeans(n_clusters=k, batch_size=100, random_state=42)
        model.fit(train_images)
        inertia_values[k] = model.inertia_
        print(f"K={k}, Inertia={model.inertia_}")
    return inertia_values

# Step 6: Evaluate K-means
def assign_labels_to_clusters(clusters, true_labels, k):
    labels = np.zeros_like(clusters)
    for i in range(k):
        mask = (clusters == i)
        labels[mask] = np.bincount(true_labels[mask]).argmax()
    return labels

def evaluate_kmeans(clusters, true_labels, k):
    predicted_labels = assign_labels_to_clusters(clusters, true_labels, k)
    accuracy = accuracy_score(true_labels, predicted_labels)
    return accuracy

# Main Function
if __name__ == "__main__":
    # Step 1: 2D Data Example
    print("Generating 2D data...")
    data = generate_2d_data()
    visualize_data(data)

    k = 2
    centroids, clusters = k_means(data, k)
    visualize_data(data, centroids, clusters)

    # Step 2: MNIST Dataset Example
    print("Loading MNIST data...")
    train_images, train_labels, test_images, test_labels = load_mnist()

    print("Applying K-means on MNIST training data...")
    k = 10
    start_time = datetime.now()
    centroids, clusters = k_means(train_images, k)
    end_time = datetime.now()
    print("K-means Training Time:", end_time - start_time)

    print("Evaluating K-means...")
    accuracy = evaluate_kmeans(clusters, train_labels, k)
    print("Accuracy on MNIST training data:", accuracy)

    print("Applying Mini-Batch K-means...")
    k_values = [10, 16, 64, 256]
    inertia_values = mini_batch_kmeans(train_images, k_values)
