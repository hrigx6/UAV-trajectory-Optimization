"""
Debug script to test optimization constraints
"""
import numpy as np
import gtsam
import math
from drone_planner import (
    DronePlanner, SphereObstacle, 
    unpack_decision_vars, dynamics_constraints_robust,
    boundary_constraints_robust, pack_decision_vars,
    euler_from_rotation_matrix_safe, angle_diff,
    find_hoop_indices_robust
)

# Simple test scenario
start = gtsam.Pose3(gtsam.Rot3(), gtsam.Point3(1, 3, 8))
goal_pos = np.array([9, 7, 6])

# Create hoops
hoops = [
    gtsam.Pose3(gtsam.Rot3.Yaw(math.radians(0)), gtsam.Point3(3, 5, 7)),
    gtsam.Pose3(gtsam.Rot3.Yaw(math.radians(45)), gtsam.Point3(5, 7, 5)),
    gtsam.Pose3(gtsam.Rot3.Yaw(math.radians(90)), gtsam.Point3(7, 5, 7)),
    gtsam.Pose3(gtsam.Rot3.Yaw(math.radians(0)), gtsam.Point3(8, 6, 6))
]

# Create obstacles
obstacles = [
    SphereObstacle(center=np.array([4, 4, 6]), radius=0.8, name="Pillar 1"),
    SphereObstacle(center=np.array([6, 6, 6]), radius=0.8, name="Pillar 2")
]

# Run RRT without optimization
print("Running RRT only (no optimization)...")
config = {
    'seed': 12345,
    'num_knots': 20,  # Reduced
    'time_step': 0.1,
    'weights': {'thrust': 0.05, 'angular': 0.5, 'smoothness': 5.0}
}

from drone_planner import drone_racing_rrt_with_obstacles
import numpy as np

rng = np.random.default_rng(12345)
targets = hoops
rrt_path = drone_racing_rrt_with_obstacles(start, targets, obstacles, rng)

print(f"RRT path length: {len(rrt_path)}")

if len(rrt_path) == 0:
    print("RRT failed!")
    exit(1)

# Test initialization
N = 20  # Matching config
dt = 0.1

print("\nTesting initialization...")
from drone_planner import TrajectoryOptimizer
optimizer = TrajectoryOptimizer(config, obstacles)

# Get initial guess
z_init = optimizer._initialize_from_rrt(rrt_path, N, dt, start)
states_init, controls_init = unpack_decision_vars(z_init, N)

print(f"States shape: {states_init.shape}")
print(f"Controls shape: {controls_init.shape}")
print(f"Decision vector length: {len(z_init)}")
print(f"Expected length: {10*N + 6} = {10*N + 6}")

# Check start state
print(f"\nStart state (initialized): {states_init[0]}")
start_rot = start.rotation().matrix()
start_yaw, start_pitch, start_roll = euler_from_rotation_matrix_safe(start_rot)
expected_start = [1, 3, 8, start_yaw, start_pitch, start_roll]
print(f"Expected start: {expected_start}")
print(f"Start error: {np.linalg.norm(states_init[0] - expected_start):.6f}")

# Check goal state
print(f"\nGoal state (initialized): {states_init[N, :3]}")
print(f"Expected goal: {goal_pos}")
print(f"Goal error: {np.linalg.norm(states_init[N, :3] - goal_pos):.6f}")

# Check hoop waypoints
print(f"\nChecking hoop waypoints...")
trajectory_positions = states_init[:, 0:3]
hoop_positions = [np.array(hoop.translation()) for hoop in hoops]
hoop_indices = find_hoop_indices_robust(trajectory_positions, hoop_positions, N)
print(f"Hoop indices: {hoop_indices}")
for i, (idx, hoop) in enumerate(zip(hoop_indices, hoops)):
    hoop_pos = np.array(hoop.translation())
    traj_pos = states_init[idx, :3]
    error = np.linalg.norm(traj_pos - hoop_pos)
    print(f"  Hoop {i+1} at index {idx}: error = {error:.6f}")

# Test dynamics constraints
print("\nTesting dynamics constraints...")
dyn_violations = dynamics_constraints_robust(z_init, N, dt)
print(f"Dynamics violations shape: {dyn_violations.shape}")
print(f"Expected shape: {6*N}")
print(f"Max dynamics violation: {np.max(np.abs(dyn_violations)):.6f}")
print(f"Mean dynamics violation: {np.mean(np.abs(dyn_violations)):.6f}")
print(f"RMS dynamics violation: {np.sqrt(np.mean(dyn_violations**2)):.6f}")

# Test boundary constraints
print("\nTesting boundary constraints...")
bound_violations = boundary_constraints_robust(z_init, N, start, goal_pos, hoops)
print(f"Boundary violations shape: {bound_violations.shape}")
print(f"Expected shape: 9 + 3*{len(hoops)} = {9 + 3*len(hoops)}")
print(f"Max boundary violation: {np.max(np.abs(bound_violations)):.6f}")
print(f"Mean boundary violation: {np.mean(np.abs(bound_violations)):.6f}")

print("\nBreakdown of boundary violations:")
print(f"  Start position error: {np.linalg.norm(bound_violations[:3]):.6f}")
print(f"  Start orientation error: {np.linalg.norm(bound_violations[3:6]):.6f}")
print(f"  Goal position error: {np.linalg.norm(bound_violations[6:9]):.6f}")
if len(hoops) > 0:
    hoop_viols = bound_violations[9:].reshape(-1, 3)
    for i, hv in enumerate(hoop_viols):
        print(f"  Hoop {i+1} error: {np.linalg.norm(hv):.6f}")

# Check if any hoop indices are the same (this causes singular Jacobian!)
print("\n" + "="*60)
print("DIAGNOSING SINGULAR JACOBIAN ISSUE:")
print("="*60)

if len(set(hoop_indices)) < len(hoop_indices):
    print("✗ PROBLEM FOUND: Multiple hoops mapped to same trajectory index!")
    print("  This creates redundant constraints -> singular Jacobian")
    print(f"  Hoop indices: {hoop_indices}")
    print(f"  Unique indices: {set(hoop_indices)}")
    print("\n  SOLUTION: Increase N (num_knots) to spread out trajectory points")
    print(f"  Try N >= {len(hoops) * 5} (currently N={N})")
else:
    print("✓ Hoop indices are unique")

# Check if start/goal constraints overlap with hoop constraints
if 0 in hoop_indices:
    print("✗ PROBLEM: Hoop constraint at start position (index 0)")
    print("  This conflicts with start constraint!")
if N in hoop_indices:
    print("✗ PROBLEM: Hoop constraint at goal position (index N)")
    print("  This conflicts with goal constraint!")

# Check control limits
print("\nControl statistics:")
print(f"  Angular controls range: [{controls_init[:, :3].min():.4f}, {controls_init[:, :3].max():.4f}] rad")
print(f"  Thrust range: [{controls_init[:, 3].min():.2f}, {controls_init[:, 3].max():.2f}] N")
deg_to_rad = np.pi / 180
print(f"  Max angular control: {np.max(np.abs(controls_init[:, :3])) * 180/np.pi:.2f} deg (limit: 10 deg)")

print("\n" + "="*60)
if np.max(np.abs(dyn_violations)) < 2.0 and np.max(np.abs(bound_violations)) < 1.0:
    print("✓ Constraint violations are reasonable")
    if len(set(hoop_indices)) == len(hoop_indices):
        print("  Issue is likely numerical conditioning, not fundamental")
        print("  Try: Fewer hoops, or adjust weights")
else:
    print("✗ Large constraint violations in initialization")
    print("  Optimization will struggle to converge")
"""
Debug script to test optimization constraints
"""
import numpy as np
import gtsam
import math
from drone_planner import (
    DronePlanner, SphereObstacle, 
    unpack_decision_vars, dynamics_constraints_robust,
    boundary_constraints_robust, pack_decision_vars,
    euler_from_rotation_matrix_safe
)

# Simple test scenario
start = gtsam.Pose3(gtsam.Rot3(), gtsam.Point3(1, 3, 8))
goal_pos = np.array([9, 7, 6])

# Create hoops
hoops = [
    gtsam.Pose3(gtsam.Rot3.Yaw(math.radians(0)), gtsam.Point3(3, 5, 7)),
    gtsam.Pose3(gtsam.Rot3.Yaw(math.radians(45)), gtsam.Point3(5, 7, 5)),
    gtsam.Pose3(gtsam.Rot3.Yaw(math.radians(90)), gtsam.Point3(7, 5, 7)),
    gtsam.Pose3(gtsam.Rot3.Yaw(math.radians(0)), gtsam.Point3(8, 6, 6))
]

# Create obstacles
obstacles = [
    SphereObstacle(center=np.array([4, 4, 6]), radius=0.8, name="Pillar 1"),
    SphereObstacle(center=np.array([6, 6, 6]), radius=0.8, name="Pillar 2")
]

# Run RRT
print("Running RRT...")
config = {
    'seed': 12345,
    'num_knots': 25,
    'time_step': 0.1,
    'weights': {'thrust': 0.05, 'angular': 0.5, 'smoothness': 5.0}
}

planner = DronePlanner(config)
targets = hoops
rrt_path = planner.plan_trajectory(
    start=start,
    goal=hoops[-1],  # Last hoop as goal
    hoops=targets,
    obstacles=obstacles
).rrt_path

print(f"RRT path length: {len(rrt_path)}")

if len(rrt_path) == 0:
    print("RRT failed!")
    exit(1)

# Test initialization
N = 25
dt = 0.1

print("\nTesting initialization...")
from drone_planner import TrajectoryOptimizer
optimizer = TrajectoryOptimizer(config, obstacles)

# Get initial guess
z_init = optimizer._initialize_from_rrt(rrt_path, N, dt, start)
states_init, controls_init = unpack_decision_vars(z_init, N)

print(f"States shape: {states_init.shape}")
print(f"Controls shape: {controls_init.shape}")
print(f"Decision vector length: {len(z_init)}")
print(f"Expected length: {10*N + 6} = {10*25 + 6}")

# Check start state
print(f"\nStart state (initialized): {states_init[0]}")
start_rot = start.rotation().matrix()
start_yaw, start_pitch, start_roll = euler_from_rotation_matrix_safe(start_rot)
expected_start = [1, 3, 8, start_yaw, start_pitch, start_roll]
print(f"Expected start: {expected_start}")

# Check goal state
print(f"\nGoal state (initialized): {states_init[N, :3]}")
print(f"Expected goal: {goal_pos}")

# Test dynamics constraints
print("\nTesting dynamics constraints...")
dyn_violations = dynamics_constraints_robust(z_init, N, dt)
print(f"Dynamics violations shape: {dyn_violations.shape}")
print(f"Max dynamics violation: {np.max(np.abs(dyn_violations)):.6f}")
print(f"Mean dynamics violation: {np.mean(np.abs(dyn_violations)):.6f}")

# Test boundary constraints
print("\nTesting boundary constraints...")
bound_violations = boundary_constraints_robust(z_init, N, start, goal_pos, hoops)
print(f"Boundary violations shape: {bound_violations.shape}")
print(f"Expected shape: 9 + 3*{len(hoops)} = {9 + 3*len(hoops)}")
print(f"Max boundary violation: {np.max(np.abs(bound_violations)):.6f}")
print(f"Mean boundary violation: {np.mean(np.abs(bound_violations)):.6f}")

print("\nBreakdown of boundary violations:")
print(f"  Start position error: {np.linalg.norm(bound_violations[:3]):.6f}")
print(f"  Start orientation error: {np.linalg.norm(bound_violations[3:6]):.6f}")
print(f"  Goal position error: {np.linalg.norm(bound_violations[6:9]):.6f}")
if len(hoops) > 0:
    hoop_viols = bound_violations[9:].reshape(-1, 3)
    for i, hv in enumerate(hoop_viols):
        print(f"  Hoop {i+1} error: {np.linalg.norm(hv):.6f}")

print("\n" + "="*60)
if np.max(np.abs(dyn_violations)) < 1.0 and np.max(np.abs(bound_violations)) < 1.0:
    print("✓ Initialization looks reasonable!")
    print("  The singular matrix error might be from constraint redundancy.")
    print("  Try reducing num_knots to 15 or 20.")
else:
    print("✗ Initialization has large constraint violations!")
    print("  This could cause optimization to fail.")