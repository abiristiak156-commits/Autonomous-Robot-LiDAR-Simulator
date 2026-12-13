import time
import heapq
import streamlit as st
import numpy as np
import matplotlib.pyplot as plt

# ==============================================================================
# Page Configuration & Robotics Lab Header
# ==============================================================================
st.set_page_config(
    page_title="Autonomous Robot Path Planning & LiDAR Simulator | Istiak",
    page_icon="🤖",
    layout="wide"
)

st.title("🤖 Autonomous Mobile Robot: A* Path Planning & 2D LiDAR Simulator")
st.markdown("""
**Software-in-the-Loop (SIL) Robotics Navigation, Occupancy Grid Mapping & Ray-Casting Sensor Lab**  
*Robotics Algorithm & System Design:* **Istiak (Dept. of Information and Communication Engineering, BAUET)**
""")
st.divider()

# ==============================================================================
# Sidebar: Robotics Control & Environment Parameters
# ==============================================================================
st.sidebar.header("🎛️ Robot & Arena Controls")
grid_size = st.sidebar.slider("Arena Grid Size (N × N)", min_value=15, max_value=35, value=25, step=5)
obstacle_density = st.sidebar.slider("Obstacle Density (%)", min_value=10, max_value=35, value=22, step=2)
map_seed = st.sidebar.number_input("Environment Map Seed (Change for New Map)", min_value=1, max_value=999, value=42, step=1)
algorithm = st.sidebar.selectbox("Path Planning Algorithm", ["A* (Heuristic Optimal)", "Dijkstra (Uninformed Search)"])

st.sidebar.subheader("📡 2D LiDAR Sensor Settings")
lidar_rays = st.sidebar.slider("Number of 360° LiDAR Beams", min_value=12, max_value=72, value=36, step=6)
lidar_range = st.sidebar.slider("Max LiDAR Detection Range (m)", min_value=3.0, max_value=12.0, value=7.0, step=1.0)
robot_step_pct = st.sidebar.slider("Robot Trajectory Progress (%)", min_value=0, max_value=100, value=45, step=5)

# ==============================================================================
# 1. Occupancy Grid Environment Generator
# ==============================================================================
def generate_arena(size, density_pct, seed):
    np.random.seed(seed)
    grid = np.zeros((size, size), dtype=int)
    
    # Outer boundary walls
    grid[0, :] = 1
    grid[-1, :] = 1
    grid[:, 0] = 1
    grid[:, -1] = 1
    
    # Random internal obstacles
    num_obstacles = int((size - 2) * (size - 2) * (density_pct / 100.0))
    for _ in range(num_obstacles):
        r = np.random.randint(1, size - 1)
        c = np.random.randint(1, size - 1)
        grid[r, c] = 1
        
    start = (1, 1)
    goal = (size - 2, size - 2)
    grid[start] = 0
    grid[goal] = 0
    # Clear immediate neighbors around start & goal
    grid[1, 2] = 0
    grid[2, 1] = 0
    grid[size - 2, size - 3] = 0
    grid[size - 3, size - 2] = 0
    return grid, start, goal

# ==============================================================================
# 2. Robotics Path Planning Algorithms (A* & Dijkstra)
# ==============================================================================
def heuristic(a, b):
    # Euclidean distance heuristic
    return np.hypot(b[0] - a[0], b[1] - a[1])

def plan_path(grid, start, goal, algo="A* (Heuristic Optimal)"):
    t0 = time.perf_counter()
    rows, cols = grid.shape
    # 8-directional robot movement (including diagonals)
    neighbors = [(-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)]
    
    open_set = []
    heapq.heappush(open_set, (0, start))
    came_from = {}
    g_score = {start: 0}
    explored_nodes = set()
    
    while open_set:
        _, current = heapq.heappop(open_set)
        explored_nodes.add(current)
        
        if current == goal:
            path = []
            while current in came_from:
                path.append(current)
                current = came_from[current]
            path.append(start)
            path.reverse()
            exec_ms = (time.perf_counter() - t0) * 1000.0
            return path, explored_nodes, exec_ms
            
        for dr, dc in neighbors:
            nr, nc = current[0] + dr, current[1] + dc
            if 0 <= nr < rows and 0 <= nc < cols and grid[nr, nc] == 0:
                # Prevent diagonal corner-cutting through walls
                if abs(dr) == 1 and abs(dc) == 1:
                    if grid[current[0] + dr, current[1]] == 1 or grid[current[0], current[1] + dc] == 1:
                        continue
                step_cost = np.hypot(dr, dc)
                tentative_g = g_score[current] + step_cost
                if (nr, nc) not in g_score or tentative_g < g_score[(nr, nc)]:
                    came_from[(nr, nc)] = current
                    g_score[(nr, nc)] = tentative_g
                    h_cost = heuristic((nr, nc), goal) if "A*" in algo else 0.0
                    f_score = tentative_g + h_cost
                    heapq.heappush(open_set, (f_score, (nr, nc)))
                    
    exec_ms = (time.perf_counter() - t0) * 1000.0
    return [], explored_nodes, exec_ms

# ==============================================================================
# 3. 2D Virtual LiDAR Ray-Casting Engine
# ==============================================================================
def cast_lidar_rays(grid, robot_pos, num_rays, max_range):
    rows, cols = grid.shape
    angles = np.linspace(0, 2 * np.pi, num_rays, endpoint=False)
    hit_points = []
    distances = []
    
    rx, ry = robot_pos[1] + 0.5, robot_pos[0] + 0.5
    step_size = 0.15
    
    for angle in angles:
        dist = 0.0
        hx, hy = rx, ry
        while dist < max_range:
            dist += step_size
            hx = rx + dist * np.cos(angle)
            hy = ry + dist * np.sin(angle)
            col_idx = int(np.floor(hx))
            row_idx = int(np.floor(hy))
            if row_idx < 0 or row_idx >= rows or col_idx < 0 or col_idx >= cols or grid[row_idx, col_idx] == 1:
                break
        hit_points.append((hx, hy))
        distances.append(dist)
    return hit_points, distances

# ==============================================================================
# Simulation Execution & Visualization
# ==============================================================================
grid, start, goal = generate_arena(grid_size, obstacle_density, map_seed)
path, explored, exec_ms = plan_path(grid, start, goal, algorithm)

if not path:
    st.error("⚠️ No collision-free path found! Please reduce Obstacle Density or change the Map Seed.")
else:
    # Determine current robot position along trajectory
    step_idx = min(int((robot_step_pct / 100.0) * (len(path) - 1)), len(path) - 1)
    robot_pos = path[step_idx]
    
    # Cast 360-degree LiDAR beams from current robot pose
    hit_points, distances = cast_lidar_rays(grid, robot_pos, lidar_rays, lidar_range)
    min_obstacle_dist = min(distances)
    
    # Calculate total path length in meters
    path_length = sum(np.hypot(path[i+1][0]-path[i][0], path[i+1][1]-path[i][1]) for i in range(len(path)-1))
    
    # Robotics Telemetry Dashboard
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Optimal Path Distance", f"{path_length:.2f} m", f"{len(path)} Waypoints")
    c2.metric("Search Space Explored", f"{len(explored)} Nodes", algorithm.split()[0])
    c3.metric("Nearest LiDAR Obstacle", f"{min_obstacle_dist:.2f} m", "Safe Clearance" if min_obstacle_dist > 1.2 else "Proximity Alert!")
    c4.metric("Planner Compute Time", f"{exec_ms:.2f} ms", "Real-Time Ready")
    
    # Visualization Layout
    col_map, col_lidar = st.columns([1.3, 1])
    
    with col_map:
        st.subheader("🗺️ 2D Occupancy Grid, Planned Trajectory & Live LiDAR")
        fig, ax = plt.subplots(figsize=(7, 7))
        ax.imshow(grid, cmap="Greys", origin="upper", extent=[0, grid_size, grid_size, 0])
        
        # Plot explored nodes
        if explored:
            ex_y = [p[0] + 0.5 for p in explored]
            ex_x = [p[1] + 0.5 for p in explored]
            ax.scatter(ex_x, ex_y, c="skyblue", s=18, alpha=0.45, label="Explored Search Space")
            
        # Plot optimal path
        px = [p[1] + 0.5 for p in path]
        py = [p[0] + 0.5 for p in path]
        ax.plot(px, py, c="limegreen", linewidth=2.8, label="Planned Optimal Path")
        
        # Plot LiDAR laser beams
        rx, ry = robot_pos[1] + 0.5, robot_pos[0] + 0.5
        for hx, hy in hit_points:
            ax.plot([rx, hx], [ry, hy], c="red", linewidth=0.8, alpha=0.55)
            
        # Plot Start, Goal & Autonomous Robot
        ax.scatter(start[1] + 0.5, start[0] + 0.5, c="blue", s=140, marker="s", label="Start Base", zorder=5)
        ax.scatter(goal[1] + 0.5, goal[0] + 0.5, c="gold", edgecolors="black", s=180, marker="*", label="Target Goal", zorder=5)
        ax.scatter(rx, ry, c="red", edgecolors="white", s=160, marker="o", label="Autonomous Robot", zorder=6)
        
        ax.set_xlim(0, grid_size)
        ax.set_ylim(grid_size, 0)
        ax.set_xlabel("X Coordinate (meters)")
        ax.set_ylabel("Y Coordinate (meters)")
        ax.grid(True, which="both", color="lightgray", linewidth=0.5)
        ax.legend(loc="upper right", fontsize=8)
        st.pyplot(fig)
        
    with col_lidar:
        st.subheader("📡 360° Polar LiDAR Scan Profile")
        fig_polar = plt.figure(figsize=(6, 6))
        ax_p = fig_polar.add_subplot(111, polar=True)
        angles = np.linspace(0, 2 * np.pi, lidar_rays, endpoint=False)
        ax_p.plot(angles, distances, 'r-o', linewidth=1.8, markersize=4, label="Detected Obstacle Boundary")
        ax_p.fill(angles, distances, color='red', alpha=0.15)
        ax_p.set_ylim(0, lidar_range)
        ax_p.set_title("Real-Time LiDAR Distance Scan (meters)", pad=15, fontweight="bold")
        ax_p.legend(loc="lower right", fontsize=8)
        st.pyplot(fig_polar)

with st.expander("📖 Robotics Mathematical Formulation & Control Architecture"):
    st.latex(r"f(n) = g(n) + h(n)")
    st.markdown("""
  * **A* Heuristic Path Planner:** Minimizes total path cost $f(n)$, where $g(n)$ is the exact Euclidean movement cost from the start node and $h(n) = \sqrt{(x_{goal}-x_n)^2 + (y_{goal}-y_n)^2}$ is the admissible Euclidean heuristic.
    * **Corner-Cutting Prevention:** Diagonal transitions are strictly constrained when adjacent orthogonal grid cells contain obstacles, ensuring safe physical clearance for a differential-drive mobile robot.
  * **2D LiDAR Ray-Casting:** Simulates $K$ uniform laser beams across $360^\circ$ using discrete ray-marching ($r(t) = \mathbf{p}_0 + t\hat{\mathbf{u}}$) until intersection with occupied grid cells (`grid[r, c] == 1`).
    """)
