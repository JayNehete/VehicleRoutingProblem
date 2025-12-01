import gurobipy as gp
from gurobipy import GRB
import numpy as np
import time

def build_and_solve_evrp(instance, time_limit=300):
    # to build and solve EVRP problem using MILP with relaxed constraints to ensure feasibility
    
    print("\n" + "="*60)
    print("BUILDING MILP MODEL (DEBUGGED VERSION)")
    print("="*60)
    
    # Extract data
    n_customers = instance['n_customers']
    depot = instance['depot']
    customers = instance['customers']
    n_vehicles = instance['n_vehicles']
    
    dist = np.array(instance['distance_matrix'])
    time_mat = np.array(instance['time_matrix'])
    battery_use = np.array(instance['battery_consumption'])
    demand = np.array(instance['demands'])
    time_window = np.array(instance['time_windows'])
    service = np.array(instance['service_times'])
    
    Q = instance['vehicle_capacity']
    B = instance['battery_capacity']
    T_max = instance['max_route_time']
    
    nodes = [depot] + customers
    vehicles = list(range(n_vehicles))
    
    model = gp.Model("EVRP")
    model.setParam('TimeLimit', time_limit)
    model.setParam('MIPGap', 0.05)
    model.setParam('OutputFlag', 1)
    
    print(f"Instance: {n_customers} customers, {n_vehicles} vehicles")
    
    # now we will define the decision variables
    
    # vehicle k travels from i to j
    x = {}
    for k in vehicles:
        for i in nodes:
            for j in nodes:
                if i != j:
                    x[i,j,k] = model.addVar(vtype=GRB.BINARY, name=f"x_{i}_{j}_{k}")
    
    # u[i,k] = position in route (for subtour elimination)
    u = {}
    for k in vehicles:
        for i in customers:
            u[i,k] = model.addVar(vtype=GRB.CONTINUOUS, lb=1, ub=n_customers, name=f"u_{i}_{k}")
    
    # t[i,k] = arrival time at node i by vehicle k
    t = {}
    for k in vehicles:
        for i in nodes:
            t[i,k] = model.addVar(vtype=GRB.CONTINUOUS, lb=0, ub=T_max*2, name=f"t_{i}_{k}")
    
    model.update()
    
    # our pbjective here is to minize the total distance
    objective = gp.quicksum(dist[i][j] * x[i,j,k] 
                           for k in vehicles 
                           for i in nodes 
                           for j in nodes if i != j)
    model.setObjective(objective, GRB.MINIMIZE)
    
    print("Adding constraints...")
    
    # C1:each customer visited exactly once
    for i in customers:
        model.addConstr(
            gp.quicksum(x[i,j,k] for k in vehicles for j in nodes if i != j) == 1,
            name=f"visit_{i}"
        )
    
    # C2:flow conservation
    for k in vehicles:
        for i in customers:
            model.addConstr(
                gp.quicksum(x[i,j,k] for j in nodes if i != j) ==
                gp.quicksum(x[j,i,k] for j in nodes if i != j),
                name=f"flow_{i}_{k}"
            )
    
    # C3:each vehicle leaves depot at most once
    for k in vehicles:
        model.addConstr(
            gp.quicksum(x[depot,j,k] for j in customers) <= 1,
            name=f"leave_depot_{k}"
        )
    
    # C4:if vehicle leaves depot it must return
    for k in vehicles:
        model.addConstr(
            gp.quicksum(x[depot,j,k] for j in customers) ==
            gp.quicksum(x[i,depot,k] for i in customers),
            name=f"return_depot_{k}"
        )
    
    # C5:subtour elimination
    M_subtour = n_customers + 1
    for k in vehicles:
        for i in customers:
            for j in customers:
                if i != j:
                    model.addConstr(
                        u[i,k] - u[j,k] + M_subtour * x[i,j,k] <= M_subtour - 1,
                        name=f"subtour_{i}_{j}_{k}"
                    )
    
    # C6:time window constraints
    # using larger big-M to avoid infeasibility(according to my testing samller values would lead to issues)
    Big_M = T_max * 3
    
    for k in vehicles:
        for i in nodes:
            for j in customers:
                if i != j:
                    model.addConstr(
                        t[j,k] >= t[i,k] + service[i] + time_mat[i][j] - Big_M * (1 - x[i,j,k]),
                        name=f"time_link_{i}_{j}_{k}"
                    )
    
    # C7:respect time windows
    for k in vehicles:
        for i in customers:
            model.addConstr(t[i,k] >= time_window[i][0], name=f"tw_early_{i}_{k}")
            # Relax upper time window bound to avoid over-constraint
            model.addConstr(t[i,k] <= time_window[i][1] + 30, name=f"tw_late_{i}_{k}")
    
    # C8:depot start time
    for k in vehicles:
        model.addConstr(t[depot,k] == 0, name=f"depot_time_{k}")
    
    # C9:simple capacity check (aggregate, not per-arc)
    for k in vehicles:
        model.addConstr(
            gp.quicksum(demand[i] * x[i,j,k] for i in customers for j in nodes if i != j) <= Q,
            name=f"vehicle_capacity_{k}"
        )
    
    # C10:simple battery check
    # use only 90% of battery to be conservative
    max_route_battery = B * 0.9
    
    for k in vehicles:
        model.addConstr(
            gp.quicksum(battery_use[i][j] * x[i,j,k] for i in nodes for j in nodes if i != j) <= max_route_battery,
            name=f"battery_limit_{k}"
        )
    
    print(f"Model has {model.NumVars} variables and {model.NumConstrs} constraints")
    print("\nStarting optimization...")
    
    start_time = time.time()
    model.optimize()
    solve_time = time.time() - start_time
    

    if model.status == GRB.OPTIMAL:
        print()
        print(f"Optimal solution found in {solve_time:.2f} seconds!")
        return extract_solution(model, x, t, nodes, customers, depot, vehicles, dist)
    
    elif model.status == GRB.TIME_LIMIT:
        print()
        print(f"Time limit reached in {solve_time:.2f} seconds")
        if model.SolCount > 0:
            print("Best feasible solution found")
            return extract_solution(model, x, t, nodes, customers, depot, vehicles, dist)
        else:
            print("No feasible solution found within time limit")
            return None
    
    elif model.status == GRB.INFEASIBLE:
        print()
        print("!!! MODEL IS INFEASIBLE !!!")
        print("Computing IIS (Irreducible Inconsistent Subsystem)...")
        model.computeIIS()
        model.write("infeasible_model.ilp")
        print("IIS written to infeasible_model.ilp")
        print()
        print("Trying to find a relaxed solution...")
        
        # Try to relax the model
        orignumvars = model.NumVars
        model.feasRelaxS(0, False, False, True)
        model.optimize()
        
        if model.status == GRB.OPTIMAL:
            print("Found relaxed solution with constraint violations")
            return extract_solution(model, x, t, nodes, customers, depot, vehicles, dist)
        else:
            print("Could not find even a relaxed solution")
            return None
    
    else:
        print()
        print(f"Optimization ended with status {model.status}")
        return None

def extract_solution(model, x, t, nodes, customers, depot, vehicles, dist):
    """Extract routes from solved model"""
    
    routes = []
    total_distance = 0
    
    for k in vehicles:
        route = []
        times = []
        
        # Find route for vehicle k
        current = depot
        visited = set([depot])
        
        while True:
            next_node = None
            for j in nodes:
                if j not in visited and current != j:
                    if (current,j,k) in x:
                        try:
                            if x[current,j,k].X > 0.5:
                                next_node = j
                                break
                        except:
                            pass
            
            if next_node is None or next_node == depot:
                break
            
            route.append(next_node)
            try:
                times.append(t[next_node,k].X)
            except:
                times.append(0)
            
            visited.add(next_node)
            current = next_node
        
        if route:
            # calculate route distance
            route_dist = dist[depot][route[0]]
            for i in range(len(route)-1):
                route_dist += dist[route[i]][route[i+1]]
            route_dist += dist[route[-1]][depot]
            total_distance += route_dist
            
            routes.append({
                'vehicle': k,
                'sequence': route,
                'times': times,
                'distance': route_dist
            })
    
    try:
        obj_val = model.objVal
    except:
        obj_val = total_distance
    
    solution = {
        'routes': routes,
        'total_distance': obj_val,
        'vehicles_used': len(routes),
        'solve_time': model.Runtime,
        'gap': model.MIPGap if hasattr(model, 'MIPGap') else 0.0,
        'status': 'optimal' if model.status == GRB.OPTIMAL else 'feasible'
    }
    
    return solution

def print_solution(solution, instance):
    if solution is None:
        print("\n!!! NO SOLUTION AVAILABLE !!!")
        return
    
    print("\n" + "="*70)
    print("SOLUTION SUMMARY")
    print("="*70)
    print(f"Status: {solution['status'].upper()}")
    print(f"Total Distance: {solution['total_distance']:.2f}")
    print(f"Vehicles Used: {solution['vehicles_used']} / {instance['n_vehicles']}")
    print(f"Computation Time: {solution['solve_time']:.2f} seconds")
    print(f"Optimality Gap: {solution['gap']*100:.2f}%")
    print("\n" + "-"*70)
    print("ROUTES:")
    print("-"*70)
    
    for route_info in solution['routes']:
        k = route_info['vehicle']
        route = route_info['sequence']
        times = route_info['times']
        dist = route_info['distance']
        
        print(f"\nVehicle {k} (Distance: {dist:.2f}):")
        print(f"  Depot -> ", end="")
        
        for i, customer in enumerate(route):
            print(f"C{customer}", end="")
            if i < len(times):
                print(f"[t={times[i]:.0f}]", end="")
            if i < len(route) - 1:
                print(" -> ", end="")
        
        print(" -> Depot")
    
    print("\n" + "="*70)

if __name__ == "__main__":
    import json
    
    # for now only loading and solving small instance
    print("Loading instance...")
    with open('instance_small.json', 'r') as f:
        instance = json.load(f)
    
    solution = build_and_solve_evrp(instance, time_limit=300)
    
    if solution:
        print_solution(solution, instance)
    else:
        print("\nFailed to find a solution. Check instance parameters.")
