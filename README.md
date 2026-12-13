
🤖 Autonomous Mobile Robot: A* Path Planning & 2D LiDAR Simulator



A Software-in-the-Loop (SIL) Autonomous Robotics Simulation Lab built to model 2D Occupancy Grid mapping, optimal heuristic path planning (A* vs. Dijkstra), and real-time 360° 2D LiDAR ray-casting obstacle detection.
🔗 Live Interactive Robotics Simulator: autonomous-robot-lidar-istiak.streamlit.app

👨‍🎓 Developer & Affiliation

• Robotics Algorithm & System Design: Istiak
• Department: Information and Communication Engineering (ICE)
• Institution: Bangladesh Army University of Engineering & Technology (BAUET)

🔬 Core Robotics Features & Algorithms

1. 🗺️ 2D Occupancy Grid Environment:
	• Configurable arena grid (15×15 to 35×35) with adjustable obstacle density and deterministic map seeding for reproducible navigation experiments.
2. 🧠 Optimal Path Planning (A* vs. Dijkstra):
	• Evaluates total path cost f(n) = g(n) + h(n) using admissible Euclidean distance heuristics, comparing node exploration efficiency and compute latency (ms) against uninformed Dijkstra search.
	• Includes diagonal corner-cutting prevention to guarantee safe physical clearance for differential-drive mobile robots.
3. 📡 360° Virtual 2D LiDAR Ray-Casting Engine:
	• Simulates configurable laser beams (12 to 72 rays) across 360° using discrete ray-marching (\(r(t) = \mathbf{p}_0 + t\hat{\mathbf{u}}\)).
	• Displays both Cartesian ray projections on the arena map and a 360° Polar LiDAR Distance Scan Profile with automatic proximity alerts.
4. 🎮 Interactive Trajectory Telemetry:
	• Scrub through robot progress (0% to 100%) along the planned trajectory to observe real-time sensor readings and obstacle clearance.

🛠️ Tech Stack

• Simulation & Visualization: Python, NumPy, Matplotlib
• Interactive Web Interface & Cloud: Streamlit Community Cloud

🚀 How to Run Locally

bash
git clone https://github.com/abiristiak156-commits/Autonomous-Robot-LiDAR-Simulator.git
cd Autonomous-Robot-LiDAR-Simulator
pip install -r requirements.txt
streamlit run app.py
