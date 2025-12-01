# this will generate random test instances for the electric vehicle routing problem

import numpy as np
import json

def generate_instance(n_customers=20, grid_size=100, seed=42):
    # for reproducibility
    np.random.seed(seed)
    
    n_nodes = 1 + n_customers
    
    # to generate coordinates randomly
    coords = np.random.rand(n_nodes, 2) * grid_size
    coords[0] = [grid_size/2, grid_size/2]  # depot in center
    
    # to compute distance matrix
    dist_matrix = np.zeros((n_nodes, n_nodes))
    for i in range(n_nodes):
        for j in range(n_nodes):
            dist_matrix[i,j] = np.linalg.norm(coords[i] - coords[j])
    
    time_matrix = dist_matrix * 0.5
    battery_consumption = dist_matrix * 0.3
    
    # customer demands
    demands = np.zeros(n_nodes)
    demands[1:] = np.random.randint(5, 25, size=n_customers)
    
    # time windows
    time_windows = np.zeros((n_nodes, 2))
    time_windows[0] = [0, 480]
    
    for i in range(1, n_nodes):
        early = np.random.randint(0, 360)
        late = early + np.random.randint(60, 120)
        time_windows[i] = [early, min(late, 480)]
    
    # service times
    service_times = np.zeros(n_nodes)
    service_times[1:] = np.random.randint(10, 20, size=n_customers)
    
    # problem params
    vehicle_capacity = 100
    battery_capacity = 120.0
    max_route_time = 480
    n_vehicles = max(3, n_customers // 7)
    
    instance = {
        'n_customers': n_customers,
        'n_nodes': n_nodes,
        'depot': 0,
        'customers': list(range(1, n_nodes)),
        'coords': coords.tolist(),
        'distance_matrix': dist_matrix.tolist(),
        'time_matrix': time_matrix.tolist(),
        'battery_consumption': battery_consumption.tolist(),
        'demands': demands.tolist(),
        'time_windows': time_windows.tolist(),
        'service_times': service_times.tolist(),
        'vehicle_capacity': vehicle_capacity,
        'battery_capacity': battery_capacity,
        'max_route_time': max_route_time,
        'n_vehicles': n_vehicles
    }
    
    return instance

def save_instance(instance, filename):
    with open(filename, 'w') as f:
        json.dump(instance, f, indent=2)
    print("Saved:", filename)

def load_instance(filename):
    with open(filename, 'r') as f:
        return json.load(f)

if __name__ == "__main__":
    
    print("generating instances...")
    
    instance_small = generate_instance(n_customers=10, seed=42)
    save_instance(instance_small, 'instance_small.json')
    
    instance_medium = generate_instance(n_customers=20, seed=42)
    save_instance(instance_medium, 'instance_medium.json')
    
    instance_large = generate_instance(n_customers=30, seed=42)
    save_instance(instance_large, 'instance_large.json')
    
    print("done")
