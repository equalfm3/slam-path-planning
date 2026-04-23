# SLAM Path Planning

A from-scratch implementation of Simultaneous Localization and Mapping (SLAM) with integrated path planning. Covers EKF-SLAM, particle filter SLAM, occupancy grid mapping, and planning algorithms including A*, RRT, and RRT*. Demonstrates how a robot can build a map of an unknown environment while simultaneously tracking its own position — and then plan collision-free paths through that map.

## Theory & Background

### The Chicken-and-Egg Problem

A robot dropped into an unknown building faces a fundamental paradox: to know where it is, it needs a map. To build a map, it needs to know where it is. SLAM solves both problems simultaneously by maintaining a joint probability distribution over the robot's pose and the map. Every sensor reading updates both the position estimate and the map, with uncertainty propagating correctly through the system.

This is one of the hardest problems in robotics. A small error in position compounds into map distortion, which feeds back into worse position estimates. The algorithms here break this cycle using probabilistic inference — treating the robot's state as a belief distribution rather than a single point.

### Occupancy Grid Mapping

An occupancy grid divides the environment into a grid of cells, each storing the probability that the cell is occupied. Given a sensor measurement $z_t$ and robot pose $x_t$, the log-odds representation enables efficient Bayesian updates:

```math
l_{t,i} = l_{t-1,i} + \log \frac{p(m_i \mid z_t, x_t)}{1 - p(m_i \mid z_t, x_t)} - l_0
```

where $l_{t,i} = \log \frac{p(m_i = 1)}{p(m_i = 0)}$ is the log-odds of cell $i$ being occupied, and $l_0$ is the prior log-odds. The log-odds form converts Bayesian multiplication into addition, avoiding numerical underflow and enabling fast updates.

**Ray casting** determines which cells a sensor beam passes through (free) and where it terminates (occupied). The Bresenham line algorithm efficiently traces the beam through the grid:

```math
p(m_i \mid z_t, x_t) = \begin{cases} p_{\text{occ}} & \text{if cell } i \text{ is at beam endpoint} \\ p_{\text{free}} & \text{if cell } i \text{ is along beam path} \\ p_{\text{prior}} & \text{otherwise} \end{cases}
```

### EKF-SLAM: The Gaussian Approach

Extended Kalman Filter SLAM maintains a Gaussian belief over the joint state of the robot pose and all landmark positions. The state vector is:

```math
\mathbf{x} = \begin{bmatrix} x_r \\ y_r \\ \theta_r \\ x_1 \\ y_1 \\ \vdots \\ x_N \\ y_N \end{bmatrix} \in \mathbb{R}^{3 + 2N}
```

where $(x_r, y_r, \theta_r)$ is the robot pose and $(x_i, y_i)$ are the $N$ landmark positions. The covariance matrix $\mathbf{P} \in \mathbb{R}^{(3+2N) \times (3+2N)}$ captures the uncertainty and correlations between all state variables.

**Prediction step** (motion model): When the robot moves with control $u_t = (v, \omega)$ (linear and angular velocity):

```math
\hat{\mathbf{x}}_t = f(\mathbf{x}_{t-1}, u_t) = \begin{bmatrix} x_r + v \Delta t \cos\theta_r \\ y_r + v \Delta t \sin\theta_r \\ \theta_r + \omega \Delta t \\ x_1 \\ y_1 \\ \vdots \end{bmatrix}
```

```math
\hat{\mathbf{P}}_t = \mathbf{F}_t \mathbf{P}_{t-1} \mathbf{F}_t^\top + \mathbf{Q}_t
```

where $\mathbf{F}_t$ is the Jacobian of $f$ with respect to the state, and $\mathbf{Q}_t$ is the process noise covariance.

**Update step** (observation model): When the robot observes landmark $j$ at range $r$ and bearing $\phi$:

```math
\mathbf{K}_t = \hat{\mathbf{P}}_t \mathbf{H}_t^\top (\mathbf{H}_t \hat{\mathbf{P}}_t \mathbf{H}_t^\top + \mathbf{R}_t)^{-1}
```

```math
\mathbf{x}_t = \hat{\mathbf{x}}_t + \mathbf{K}_t (z_t - h(\hat{\mathbf{x}}_t)), \quad \mathbf{P}_t = (\mathbf{I} - \mathbf{K}_t \mathbf{H}_t) \hat{\mathbf{P}}_t
```

where $\mathbf{H}_t$ is the Jacobian of the observation model $h$, $\mathbf{R}_t$ is the measurement noise, and $\mathbf{K}_t$ is the Kalman gain.

The key insight: observing a landmark reduces uncertainty not just for that landmark, but for the robot pose and all other landmarks through the off-diagonal covariance terms. This is why SLAM works — landmarks act as anchors that tie the map together.

### SLAM System Architecture

```mermaid
flowchart TD
    Sensors["Sensors (LiDAR, Camera, IMU)"]
    Odometry["Odometry / Motion Model"]
    FrontEnd["SLAM Front-End"]
    DataAssoc["Data Association"]
    StateEst["State Estimation (EKF / Particle Filter)"]
    MapBuild["Map Builder (Occupancy Grid)"]
    LoopClose["Loop Closure Detection"]
    Map["Map Representation"]
    Planner["Path Planner (A* / RRT)"]
    Controller["Motion Controller"]

    Sensors --> FrontEnd
    Odometry --> FrontEnd
    FrontEnd --> DataAssoc
    DataAssoc --> StateEst
    StateEst --> MapBuild
    MapBuild --> Map
    LoopClose --> StateEst
    Map --> LoopClose
    Map --> Planner
    Planner --> Controller
    Controller --> Odometry

    style StateEst fill:#e74c3c,color:#fff
    style Map fill:#3498db,color:#fff
    style Planner fill:#2ecc71,color:#fff
```

### A* Search: Optimal Grid-Based Planning

A* finds the shortest path on a graph by combining the actual cost from the start with a heuristic estimate of the remaining cost. For a grid map, each cell is a node and edges connect adjacent cells.

The evaluation function for node $n$ is:

```math
f(n) = g(n) + h(n)
```

where $g(n)$ is the actual cost from start to $n$, and $h(n)$ is the heuristic estimate from $n$ to the goal. A* is optimal when $h$ is **admissible** (never overestimates) and **consistent** ($h(n) \leq c(n, n') + h(n')$ for all edges).

Common heuristics for grid maps:
- **Euclidean distance**: $h(n) = \sqrt{(x_n - x_g)^2 + (y_n - y_g)^2}$ — admissible for any movement
- **Manhattan distance**: $h(n) = |x_n - x_g| + |y_n - y_g|$ — admissible for 4-connected grids
- **Octile distance**: $h(n) = \max(|dx|, |dy|) + (\sqrt{2} - 1) \min(|dx|, |dy|)$ — admissible for 8-connected grids

A* expands at most $O(b^d)$ nodes where $b$ is the branching factor and $d$ is the solution depth. With a good heuristic, it expands far fewer nodes than Dijkstra's algorithm.

### RRT and RRT*: Sampling-Based Planning

Rapidly-exploring Random Trees (RRT) work in continuous space, making them suitable for high-dimensional configuration spaces where grid-based methods are infeasible.

**RRT algorithm**:
1. Sample a random point $x_{\text{rand}}$ in the configuration space
2. Find the nearest node $x_{\text{near}}$ in the tree
3. Extend from $x_{\text{near}}$ toward $x_{\text{rand}}$ by step size $\delta$: $x_{\text{new}} = x_{\text{near}} + \delta \cdot \frac{x_{\text{rand}} - x_{\text{near}}}{\|x_{\text{rand}} - x_{\text{near}}\|}$
4. If the edge is collision-free, add $x_{\text{new}}$ to the tree

RRT is probabilistically complete — it will find a path if one exists, given enough samples. However, the path is not optimal.

**RRT*** adds a rewiring step: after adding $x_{\text{new}}$, check all nodes within radius $r = \gamma (\log n / n)^{1/d}$ and rewire the tree if a shorter path exists through $x_{\text{new}}$. RRT* is asymptotically optimal — the path cost converges to the true optimum as the number of samples grows:

```math
r_n = \min\left\{\gamma_{\text{RRT*}} \left(\frac{\log n}{n}\right)^{1/d}, \eta\right\}, \quad \gamma_{\text{RRT*}} = 2\left(1 + \frac{1}{d}\right)^{1/d} \left(\frac{\mu(\mathcal{X}_{\text{free}})}{\zeta_d}\right)^{1/d}
```

where $n$ is the number of nodes, $d$ is the dimension, $\mu(\mathcal{X}_{\text{free}})$ is the volume of free space, and $\zeta_d$ is the volume of the unit $d$-ball.

### Path Planning Decision Flow

```mermaid
sequenceDiagram
    participant R as Robot
    participant M as Map (Occupancy Grid)
    participant P as Planner
    participant C as Collision Checker

    R->>M: Request current map
    M->>P: Occupancy grid + robot pose
    P->>P: Select algorithm (A* for grid, RRT for continuous)

    alt Grid-based (A*)
        P->>M: Query cell occupancy
        M->>P: Free/occupied status
        P->>P: Expand nodes by f(n) = g(n) + h(n)
        P->>C: Check path segments
        C->>P: Collision-free path
    else Sampling-based (RRT*)
        P->>P: Sample random configuration
        P->>C: Check edge collision
        C->>P: Edge status
        P->>P: Rewire tree within radius r
    end

    P->>R: Waypoint sequence
    R->>R: Follow path with controller
```

### SLAM Estimation Lifecycle

```mermaid
stateDiagram-v2
    [*] --> Initializing: System boot
    Initializing --> Predicting: First odometry received

    Predicting --> Associating: Sensor measurement received
    Associating --> Updating: Landmarks matched
    Associating --> NewLandmark: Unknown landmark detected
    NewLandmark --> Updating: Landmark added to state
    Updating --> Predicting: Wait for next odometry

    Updating --> LoopClosing: Revisited area detected
    LoopClosing --> Optimizing: Loop closure confirmed
    Optimizing --> Predicting: Map corrected

    Predicting --> Lost: Uncertainty too high
    Lost --> Relocalized: Landmark re-observed
    Relocalized --> Predicting: Pose recovered
```

### Exploration and Mapping Timeline

```mermaid
gantt
    title SLAM Exploration Pipeline
    dateFormat X
    axisFormat %s

    section Initialization
        Sensor calibration          :0, 2
        Initial pose estimate       :2, 3

    section Exploration Phase 1
        Forward traverse            :3, 8
        Landmark detection          :3, 8
        Occupancy grid update       :3, 8
        EKF state estimation        :3, 8

    section Loop Closure
        Revisit known area          :8, 10
        Loop closure detection      :10, 11
        Graph optimization          :11, 12

    section Path Planning
        Goal selection              :12, 13
        A* path computation         :13, 14
        RRT* refinement             :14, 15
        Path execution              :15, 18
```

### Tradeoffs and Alternatives

| Aspect | This Implementation | Alternative | Tradeoff |
|--------|-------------------|-------------|----------|
| **SLAM backend** | EKF-SLAM | Graph-based SLAM (g2o) | EKF is $O(n^2)$ per update but conceptually clear; graph SLAM handles large maps better via sparse optimization |
| **Map representation** | Occupancy grid | Point cloud, TSDF | Grids are simple and support direct planning; point clouds are more memory-efficient for sparse environments |
| **Grid planning** | A* | Dijkstra, D* Lite | A* is optimal with admissible heuristic and faster than Dijkstra; D* Lite handles dynamic environments with incremental replanning |
| **Sampling planning** | RRT* | PRM, FMT* | RRT* is asymptotically optimal and works well online; PRM is better for multi-query scenarios; FMT* converges faster |
| **Localization** | EKF | Particle filter (MCL) | EKF is efficient for Gaussian beliefs; particle filters handle multi-modal distributions (e.g., kidnapped robot problem) |

### Key References

- Thrun, Burgard & Fox, "Probabilistic Robotics" (2005) — [MIT Press](https://mitpress.mit.edu/9780262201629/)
- Durrant-Whyte & Bailey, "Simultaneous Localization and Mapping: Part I" (2006) — [IEEE](https://doi.org/10.1109/MRA.2006.1638022)
- Hart, Nilsson & Raphael, "A Formal Basis for the Heuristic Determination of Minimum Cost Paths" (1968) — [IEEE](https://doi.org/10.1109/TSSC.1968.300136)
- LaValle, "Rapidly-Exploring Random Trees: A New Tool for Path Planning" (1998) — [TR](http://msl.cs.uiuc.edu/~lavalle/papers/Lav98c.pdf)
- Karaman & Frazzoli, "Sampling-based Algorithms for Optimal Motion Planning" (2011) — [IJRR](https://doi.org/10.1177/0278364911406761)

## Real-World Applications

SLAM and path planning are the core navigation stack for any autonomous system that operates in environments it hasn't seen before. These algorithms turn raw sensor data into actionable maps and safe trajectories — enabling machines to move through the physical world without human guidance.

| Industry | Use Case | Impact |
|----------|----------|--------|
| **Autonomous vehicles** | Real-time mapping and localization using LiDAR SLAM, with path planning for lane changes and intersection navigation | Enables self-driving in unmapped areas and construction zones where HD maps are unavailable |
| **Warehouse robotics** | Autonomous mobile robots (AMRs) mapping warehouse layouts and planning pick paths around dynamic obstacles | Reduces order fulfillment time by 40-60% compared to manual picking, with fleets of 100+ robots coordinating in real time |
| **Drone navigation** | GPS-denied navigation in indoor spaces, tunnels, and urban canyons using visual SLAM and RRT-based planning | Enables inspection of infrastructure (bridges, power lines, pipelines) that is dangerous or inaccessible to humans |
| **Mining** | Underground mapping and autonomous haul truck navigation in GPS-denied environments with dynamic obstacles | Removes human operators from hazardous underground environments while maintaining 24/7 operations |
| **Search and rescue** | Rapid mapping of disaster sites (collapsed buildings, flooded areas) with autonomous exploration planning | Accelerates survivor location by systematically covering unknown environments, reducing search time from hours to minutes |

## Project Structure

```
slam-path-planning/
├── src/
│   ├── __init__.py
│   ├── slam/
│   │   ├── __init__.py
│   │   ├── ekf_slam.py            # EKF-SLAM with landmark management
│   │   ├── particle_slam.py       # FastSLAM with Rao-Blackwellized particle filter
│   │   └── data_association.py    # Nearest-neighbor and JCBB data association
│   ├── planning/
│   │   ├── __init__.py
│   │   ├── astar.py               # A* search on occupancy grids
│   │   ├── rrt.py                 # RRT and RRT* in continuous space
│   │   └── potential_field.py     # Artificial potential field for local planning
│   ├── mapping/
│   │   ├── __init__.py
│   │   ├── occupancy_grid.py      # Log-odds occupancy grid with ray casting
│   │   ├── ray_casting.py         # Bresenham ray tracing for sensor models
│   │   └── map_io.py              # Map serialization and visualization
│   └── localization/
│       ├── __init__.py
│       ├── ekf.py                 # Extended Kalman Filter for pose estimation
│       ├── particle_filter.py     # Monte Carlo Localization (MCL)
│       └── scan_matching.py       # ICP-based scan matching for LiDAR
├── requirements.txt
├── .gitignore
└── README.md
```

## Quick Start

```bash
pip install -r requirements.txt

# Run EKF-SLAM on a simulated environment
python -m src.slam.ekf_slam --landmarks 20 --steps 200 --noise 0.1

# Plan a path with A* on an occupancy grid
python -m src.planning.astar --map data/warehouse.yaml --start 0,0 --goal 50,50

# Run RRT* in continuous space with obstacles
python -m src.planning.rrt --obstacles data/obstacles.yaml --start 0,0 --goal 10,10 --samples 5000

# Build an occupancy grid from simulated LiDAR scans
python -m src.mapping.occupancy_grid --resolution 0.05 --range 30.0
```

## Implementation Details

### What makes this non-trivial

- **Data association ambiguity**: When the robot observes a landmark, it must determine which known landmark it corresponds to — or whether it's a new one. The implementation uses both nearest-neighbor (fast but fragile) and Joint Compatibility Branch and Bound (JCBB) for robust multi-hypothesis association, correctly handling the Mahalanobis distance in the joint state space.
- **Covariance growth management**: In EKF-SLAM, the covariance matrix grows as $O(n^2)$ with the number of landmarks. The implementation uses sparse matrix representations and only updates the relevant sub-blocks during each observation, keeping per-step cost manageable for maps with hundreds of landmarks.
- **RRT* rewiring correctness**: The rewiring step must check all nodes within the shrinking radius $r_n$ and update parent pointers without creating cycles. The implementation maintains a KD-tree for efficient nearest-neighbor queries and validates tree consistency after each rewire operation.
- **Log-odds numerical stability**: The log-odds occupancy grid can overflow or underflow with many observations. The implementation clamps log-odds values to $[-l_{\max}, l_{\max}]$ and uses the Bresenham algorithm for efficient ray casting through the grid, correctly handling the sensor's inverse model at beam endpoints.
- **Particle filter resampling**: FastSLAM uses a Rao-Blackwellized particle filter where each particle carries its own EKF for landmark estimates. The implementation uses low-variance resampling to avoid particle depletion and maintains per-particle map estimates with efficient memory management.
