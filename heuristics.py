# using greedy construction + 2-opt improvement

import numpy as np
import random
import time

def greedy_construction(instance):
    # building initial solution using nearest neighbor
    
    depot = instance['depot']
    customers = instance['customers'][:]
    dist = np.array(instance['distance_matrix'])
    battery_use = np.array(instance['battery_consumption'])
    demand = np.array(instance['demands'])
    tw = np.array(instance['time_windows'])
    service = np.array(instance['service_times'])
    
    Q = instance['vehicle_capacity']
    B = instance['battery_capacity']
    
    routes = []
    unvisited = set(customers)
    
    print("building greedy solution...")
    
    while len(unvisited) > 0:
        # start new route
        route = []
        curr = depot
        curr_time = 0
        curr_battery = B
        curr_load = 0
        
        # debug
        # print("starting new route, remaining customers:", len(unvisited))
        
        while len(unvisited) > 0:
            # find nearest feasible customer
            best_cust = None
            best_dist = float('inf')
            
            for c in unvisited:
                new_load = curr_load + demand[c]
                batt_needed = battery_use[curr][c]
                arrival = curr_time + dist[curr][c] * 0.5
                
                if (new_load <= Q and 
                    curr_battery >= batt_needed and
                    arrival <= tw[c][1]):
                    
                    if dist[curr][c] < best_dist:
                        best_dist = dist[curr][c]
                        best_cust = c
            
            if best_cust is None:
                break
            
            # add customer
            arrival = curr_time + dist[curr][best_cust] * 0.5
            arrival = max(arrival, tw[best_cust][0])
            
            route.append(best_cust)
            curr = best_cust
            curr_time = arrival + service[best_cust]
            curr_battery -= battery_use[curr][best_cust]
            curr_load += demand[best_cust]
            
            unvisited.remove(best_cust)
        
        if len(route) > 0:
            routes.append(route)
    
    # compute total distance
    total_dist = 0
    for route in routes:
        total_dist += dist[depot][route[0]]
        for i in range(len(route)-1):
            total_dist += dist[route[i]][route[i+1]]
        total_dist += dist[route[-1]][depot]
    
    sol = {
        'routes': routes,
        'total_distance': total_dist,
        'vehicles_used': len(routes)
    }
    
    print("initial solution:", len(routes), "vehicles, dist=", round(total_dist, 2))
    
    return sol

def two_opt_improvement(sol, instance):
    # apply 2-opt to improve routes
    
    depot = instance['depot']
    dist = np.array(instance['distance_matrix'])
    
    improved_routes = []
    total_dist = 0
    
    print("running 2-opt improvement...")
    
    for route in sol['routes']:
        curr_route = route[:]
        
        # local search
        improved = True
        iters = 0
        
        while improved and iters < 100:
            improved = False
            iters += 1
            
            # current distance
            curr_dist = dist[depot][curr_route[0]]
            for i in range(len(curr_route)-1):
                curr_dist += dist[curr_route[i]][curr_route[i+1]]
            curr_dist += dist[curr_route[-1]][depot]
            
            # try 2-opt swaps
            for i in range(len(curr_route)-1):
                for j in range(i+2, len(curr_route)):
                    # reverse segment
                    new_route = curr_route[:i+1] + curr_route[i+1:j+1][::-1] + curr_route[j+1:]
                    
                    # compute new distance
                    new_dist = dist[depot][new_route[0]]
                    for k in range(len(new_route)-1):
                        new_dist += dist[new_route[k]][new_route[k+1]]
                    new_dist += dist[new_route[-1]][depot]
                    
                    if new_dist < curr_dist:
                        curr_route = new_route
                        curr_dist = new_dist
                        improved = True
                        # print("found improvement")
                        break
                
                if improved:
                    break
        
        improved_routes.append(curr_route)
        total_dist += curr_dist
    
    improved_sol = {
        'routes': improved_routes,
        'total_distance': total_dist,
        'vehicles_used': len(improved_routes)
    }
    
    improvement = ((sol['total_distance'] - total_dist) / sol['total_distance'] * 100)
    print("improvement:", round(improvement, 2), "%")
    
    return improved_sol

def solve_heuristic(instance, improve=True):
    
    print("============================================================")
    print("heuristic solver")
    print("============================================================")
    
    start = time.time()
    
    sol = greedy_construction(instance)
    
    if improve:
        sol = two_opt_improvement(sol, instance)
    
    elapsed = time.time() - start
    sol['solve_time'] = elapsed
    sol['method'] = 'heuristic'
    
    print("completed in", round(elapsed, 2), "seconds")
    
    return sol

def print_heuristic_solution(sol, instance):
    
    print("======================================================================")
    print("HEURISTIC SOLUTION")
    print("======================================================================")
    print("Total distance:", round(sol['total_distance'], 2))
    print("Vehicles used:", sol['vehicles_used'])
    print("Time:", round(sol['solve_time'], 2), "seconds")
    print("----------------------------------------------------------------------")
    print("Routes:")
    print("----------------------------------------------------------------------")
    
    for i, route in enumerate(sol['routes']):
        print("\nVehicle", i, ": Depot -> ", end="")
        for c in route:
            print("C" + str(c), "-> ", end="")
        print("Depot")
    
    print()
    print("======================================================================")

if __name__ == "__main__":
    import json
    
    with open('instance_medium.json', 'r') as f:
        instance = json.load(f)
    
    sol = solve_heuristic(instance, improve=True)
    print_heuristic_solution(sol, instance)
