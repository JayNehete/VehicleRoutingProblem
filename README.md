# Electric Vehicle Routing Problem (EVRP) Solver

This repository contains a Python implementation for solving the **Electric Vehicle Routing Problem (EVRP)** with Time Windows. It provides two distinct solving approaches: an exact method using Mixed-Integer Linear Programming (MILP) and a fast heuristic method.

The project aims to minimize total travel distance for a fleet of electric vehicles while satisfying:
* **Capacity Constraints:** Vehicles have a maximum load.
* **Time Windows:** Customers must be served within specific time slots.
* **Battery Constraints:** Vehicles have limited battery range and consumption rates.
* **Flow & Subtour Constraints:** Ensures valid routing without disconnected loops.
