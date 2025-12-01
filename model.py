import gurobipy as gp
from gurobipy import GRB
import numpy as np
import time

def build_and_solve_evrp(instance, time_limit=300):
    
    print("============================================================")
    print("Building MILP model")
    print("============================================================")
    
    # extract data from instance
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
    
    # create gurobi model
    m = gp.Model("EVRP")
    m.setParam('TimeLimit', time_limit)
    m.setParam('MIPGap', 0.05)
    m.setParam('OutputFlag', 1)
    
    print("Instance size:", n_customers, "customers,", n_vehicles, "vehicles")
    
    # decision variables
    x = {}  # routing variables
    for k in vehicles:
        for i in nodes:
            for j in nodes:
                if i != j:
                    x[i,j,k] = m.addVar(vtype=GRB.BINARY, name="x_"+str(i)+"_"+str(j)+"_"+str(k))
    
    u = {}  # subtour elimination
    for k in vehicles:
        for i in customers:
            u[i,k] = m.addVar(vtype=GRB.CONTINUOUS, lb=1, ub=n_customers, name="u_"+str(i)+"_"+str(k))
    
    t = {}  # time variables
    for k in vehicles:
        for i in nodes:
            t[i,k] = m.addVar(vtype=GRB.CONTINUOUS, lb=0, ub=T_max*2, name="t_"+str(i)+"_"+str(k))
    
    m.update()
    
    # objective: minimize total distance
    obj = gp.quicksum(dist[i][j] * x[i,j,k] 
                     for k in vehicles 
                     for i in nodes 
                     for j in nodes if i != j)
    m.setObjective(obj, GRB.MINIMIZE)
    
    print("adding constraints...")
    
    # each customer visited once
    for i in customers:
        m.addConstr(
            gp.quicksum(x[i,j,k] for k in vehicles for j in nodes if i != j) == 1,
            name="visit_"+str(i)
        )
    
    # flow conservation
    for k in vehicles:
        for i in customers:
            m.addConstr(
                gp.quicksum(x[i,j,k] for j in nodes if i != j) ==
                gp.quicksum(x[j,i,k] for j in nodes if i != j),
                name="flow_"+str(i)+"_"+str(k)
            )
    
    # depot constraints
    for k in vehicles:
        m.addConstr(
            gp.quicksum(x[depot,j,k] for j in customers) <= 1,
            name="leave_"+str(k)
        )
        m.addConstr(
            gp.quicksum(x[depot,j,k] for j in customers) ==
            gp.quicksum(x[i,depot,k] for i in customers),
            name="return_"+str(k)
        )
    
    # subtour elimination
    M_sub = n_customers + 1
    for k in vehicles:
        for i in customers:
            for j in customers:
                if i != j:
                    m.addConstr(
                        u[i,k] - u[j,k] + M_sub * x[i,j,k] <= M_sub - 1,
                        name="mtz_"+str(i)+"_"+str(j)+"_"+str(k)
                    )
    
    # time window constraints
    BigM = T_max * 3
    
    for k in vehicles:
        for i in nodes:
            for j in customers:
                if i != j:
                    m.addConstr(
                        t[j,k] >= t[i,k] + service[i] + time_mat[i][j] - BigM * (1 - x[i,j,k]),
                        name="time_"+str(i)+"_"+str(j)+"_"+str(k)
                    )
    
    # time window bounds
    for k in vehicles:
        for i in customers:
            m.addConstr(t[i,k] >= time_window[i][0])
            m.addConstr(t[i,k] <= time_window[i][1] + 30)  # added slack
    
    for k in vehicles:
        m.addConstr(t[depot,k] == 0)
    
    # capacity constraint
    for k in vehicles:
        m.addConstr(
            gp.quicksum(demand[i] * x[i,j,k] for i in customers for j in nodes if i != j) <= Q
        )
    
    # battery constraint
    max_battery = B * 0.9
    for k in vehicles:
        m.addConstr(
            gp.quicksum(battery_use[i][j] * x[i,j,k] for i in nodes for j in nodes if i != j) <= max_battery
        )
    
    print("Model has", m.NumVars, "vars and", m.NumConstrs, "constraints")
    print("starting optimization...")
    
    start = time.time()
    m.optimize()
    solve_time = time.time() - start
    
    # check status
    if m.status == GRB.OPTIMAL:
        print("optimal solution found!")
        print("time:", solve_time)
        return extract_solution(m, x, t, nodes, customers, depot, vehicles, dist)
    
    elif m.status == GRB.TIME_LIMIT:
        print("\ntime limit reached")
        if m.SolCount > 0:
            print("best solution found")
            return extract_solution(m, x, t, nodes, customers, depot, vehicles, dist)
        else:
            print("no feasible solution")
            return None
    
    elif m.status == GRB.INFEASIBLE:
        print("\nmodel infeasible!")
        print("computing IIS...")
        m.computeIIS()
        m.write("infeasible_model.ilp")
        print("wrote IIS to file")
        
        # try relaxation
        print("trying relaxation...")
        m.feasRelaxS(0, False, False, True)
        m.optimize()
        
        if m.status == GRB.OPTIMAL:
            print("found relaxed solution")
            return extract_solution(m, x, t, nodes, customers, depot, vehicles, dist)
        else:
            return None
    
    else:
        print("solver status:", m.status)
        return None

def extract_solution(m, x, t, nodes, customers, depot, vehicles, dist):
    # extract routes from solution
    
    routes = []
    total_dist = 0
    
    for k in vehicles:
        route = []
        times = []
        
        current = depot
        visited = set([depot])
        
        # follow the route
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
        
        if len(route) > 0:
            # calc route distance
            route_dist = dist[depot][route[0]]
            for i in range(len(route)-1):
                route_dist += dist[route[i]][route[i+1]]
            route_dist += dist[route[-1]][depot]
            total_dist += route_dist
            
            routes.append({
                'vehicle': k,
                'sequence': route,
                'times': times,
                'distance': route_dist
            })
    
    try:
        obj_val = m.objVal
    except:
        obj_val = total_dist
    
    solution = {
        'routes': routes,
        'total_distance': obj_val,
        'vehicles_used': len(routes),
        'solve_time': m.Runtime,
        'gap': m.MIPGap if hasattr(m, 'MIPGap') else 0.0,
        'status': 'optimal' if m.status == GRB.OPTIMAL else 'feasible'
    }
    
    return solution

def print_solution(sol, instance):
    
    if sol is None:
        print("no solution")
        return
    print()
    print("======================================================================")
    print("SOLUTION")
    print("======================================================================")
    print("Status:", sol['status'])
    print("Total distance:", round(sol['total_distance'], 2))
    print("Vehicles used:", sol['vehicles_used'], "/", instance['n_vehicles'])
    print("Time:", round(sol['solve_time'], 2), "seconds")
    print("Gap:", round(sol['gap']*100, 2), "%")
    print()
    print("----------------------------------------------------------------------")
    print("Routes:")
    print("----------------------------------------------------------------------")
    
    for r in sol['routes']:
        k = r['vehicle']
        route = r['sequence']
        times = r['times']
        d = r['distance']
        
        print()
        print("Vehicle", k, "(dist=", round(d,2), "):")
        print("  Depot -> ", end="")
        
        for idx, cust in enumerate(route):
            print("C" + str(cust), end="")
            if idx < len(times):
                print("[t=" + str(round(times[idx])) + "]", end="")
            if idx < len(route)-1:
                print(" -> ", end="")
        
        print(" -> Depot")
    
    print()
    print("======================================================================")

if __name__ == "__main__":
    import json
    
    print("loading instance...")
    with open('instance_small.json', 'r') as f:
        instance = json.load(f)
    
    sol = build_and_solve_evrp(instance, time_limit=300)
    
    if sol:
        print_solution(sol, instance)
    else:
        print("failed to solve")
