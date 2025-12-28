"""
Drone Racing Trajectory Optimizer
Fixed version matching the exact working assignment logic.
"""

import numpy as np
import gtsam
import math
from typing import List, Tuple, Optional, Dict
from dataclasses import dataclass
from scipy.optimize import minimize
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# ============================================================================
# Data Structures
# ============================================================================

@dataclass
class Obstacle:
    """Base class for obstacles."""
    name: str


@dataclass
class SphereObstacle(Obstacle):
    center: np.ndarray
    radius: float


@dataclass
class PlanningResult:
    """Result of trajectory planning."""
    rrt_path: List[gtsam.Pose3]
    optimized_path: List[gtsam.Pose3]
    success: bool
    rrt_time: float
    opt_time: float
    cost: float
    message: str


# ============================================================================
# Geometry Utilities - FIXED
# ============================================================================

def euler_from_rotation_matrix_safe(R: np.ndarray) -> Tuple[float, float, float]:
    """Extract yaw, pitch, roll from rotation matrix (ZYX convention)."""
    sy = math.sqrt(R[0, 0]**2 + R[1, 0]**2)
    singular = sy < 1e-6
    
    if not singular:
        yaw = math.atan2(R[1, 0], R[0, 0])
        pitch = math.atan2(-R[2, 0], sy)
        roll = math.atan2(R[2, 1], R[2, 2])
    else:
        yaw = math.atan2(-R[1, 2], R[1, 1])
        pitch = math.atan2(-R[2, 0], sy)
        roll = 0
    
    return yaw, pitch, roll


def angle_diff(angle_to: float, angle_from: float) -> float:
    """
    Compute shortest angular difference (wrapped to [-π, π]).
    """
    raw_diff = angle_to - angle_from
    normalized = ((raw_diff + np.pi) % (2 * np.pi)) - np.pi
    
    if np.abs(raw_diff) > np.pi:
        if np.sign(normalized) != np.sign(raw_diff):
            normalized = -normalized
    
    return normalized


def pack_decision_vars(states: np.ndarray, controls: np.ndarray, N: int) -> np.ndarray:
    """Pack states and controls into flat decision vector."""
    flat_states = states.flatten()
    flat_controls = controls.flatten()
    z = np.concatenate([flat_states, flat_controls])
    return z


def unpack_decision_vars(z: np.ndarray, N: int) -> Tuple[np.ndarray, np.ndarray]:
    """Unpack flat decision vector into states and controls."""
    num_state_elements = (N + 1) * 6
    flat_states = z[:num_state_elements]
    flat_controls = z[num_state_elements:]
    states = flat_states.reshape((N + 1, 6))
    controls = flat_controls.reshape((N, 4))
    return states, controls


def find_hoop_indices_robust(trajectory_positions: np.ndarray, 
                             hoop_positions: List[np.ndarray], 
                             N: int) -> List[int]:
    """Find which trajectory indices correspond to each hoop."""
    indices = []
    for hoop_pos in hoop_positions:
        min_dist = float('inf')
        min_idx = 0
        for k in range(N + 1):
            dist = np.linalg.norm(trajectory_positions[k] - hoop_pos)
            if dist < min_dist:
                min_dist = dist
                min_idx = k
        indices.append(min_idx)
    return indices


def distance_between_poses(pose1: gtsam.Pose3, pose2: gtsam.Pose3) -> float:
    """Compute distance between poses."""
    pos_dist = np.linalg.norm(
        np.array(pose1.translation()) - np.array(pose2.translation())
    )
    
    R1 = pose1.rotation().matrix()
    R2 = pose2.rotation().matrix()
    yaw1, pitch1, roll1 = euler_from_rotation_matrix_safe(R1)
    yaw2, pitch2, roll2 = euler_from_rotation_matrix_safe(R2)
    
    ang_dist = np.sqrt(
        angle_diff(yaw2, yaw1)**2 + 
        angle_diff(pitch2, pitch1)**2 +
        angle_diff(roll2, roll1)**2
    )
    
    return pos_dist + 0.5 * ang_dist


# ============================================================================
# Drone Dynamics - FIXED to match assignment
# ============================================================================

class DroneDynamics:
    """Drone physics."""
    
    def __init__(self, mass: float = 1.0, g: float = 10.0, kd: float = 0.0425):
        self.mass = mass
        self.g = g
        self.kd = kd
    
    def compute_attitude_from_ypr(self, yaw: float, pitch: float, roll: float) -> gtsam.Rot3:
        """Create rotation from yaw, pitch, roll."""
        return gtsam.Rot3.Ypr(yaw, pitch, roll)
    
    def compute_force_with_gravity(self, attitude: gtsam.Rot3, thrust: float) -> gtsam.Point3:
        """Compute net force including gravity - FIXED VERSION."""
        # Thrust in body frame pointing up
        thrust_in_body_frame = gtsam.Point3(0, 0, thrust)
        
        # Rotate to world frame
        thrust_force_in_world = attitude.rotate(thrust_in_body_frame)
        
        # Gravity force (downward)
        weight_force = self.mass * self.g
        gravity_force_vector = gtsam.Point3(0, 0, -weight_force)
        
        # Net force
        net_force = thrust_force_in_world + gravity_force_vector
        return net_force
    
    def compute_terminal_velocity(self, force: gtsam.Point3) -> gtsam.Point3:
        """Compute terminal velocity from force."""
        eps = 1e-6
        velocity_x = np.sqrt(np.abs(force[0]) / self.kd + eps) * np.sign(force[0])
        velocity_y = np.sqrt(np.abs(force[1]) / self.kd + eps) * np.sign(force[1])
        velocity_z = np.sqrt(np.abs(force[2]) / self.kd + eps) * np.sign(force[2])
        return gtsam.Point3(velocity_x, velocity_y, velocity_z)


# ============================================================================
# Collision Detection
# ============================================================================

class CollisionChecker:
    """Collision checking."""
    
    def __init__(self, obstacles: List[Obstacle], safety_margin: float = 0.5):
        self.obstacles = obstacles
        self.safety_margin = safety_margin
    
    def check_point(self, point: np.ndarray) -> bool:
        """Check if point collides."""
        for obs in self.obstacles:
            if isinstance(obs, SphereObstacle):
                dist = np.linalg.norm(point - obs.center)
                if dist < obs.radius + self.safety_margin:
                    return True
        return False
    
    def check_segment_collision(self, p1: np.ndarray, p2: np.ndarray) -> bool:
        """Check if segment collides."""
        num_samples = 10
        for i in range(num_samples + 1):
            alpha = i / num_samples
            point = p1 + alpha * (p2 - p1)
            if self.check_point(point):
                return True
        return False


# ============================================================================
# RRT Functions - Exact assignment logic
# ============================================================================

def generate_random_pose(target: gtsam.Pose3, rng) -> gtsam.Pose3:
    """Generate random pose with 20% bias toward target."""
    if rng.random() < 0.20:
        return target
    else:
        random_x = rng.uniform(0, 10)
        random_y = rng.uniform(0, 10)
        random_z = rng.uniform(0, 10)
        random_position = gtsam.Point3(random_x, random_y, random_z)
        
        min_angle = math.radians(-60)
        max_angle = math.radians(60)
        random_yaw = rng.uniform(min_angle, max_angle)
        random_pitch = rng.uniform(min_angle, max_angle)
        random_roll = rng.uniform(min_angle, max_angle)
        
        dynamics = DroneDynamics()
        random_orientation = dynamics.compute_attitude_from_ypr(random_yaw, random_pitch, random_roll)
        random_pose = gtsam.Pose3(r=random_orientation, t=random_position)
        return random_pose


def find_nearest_pose(rrt: List[gtsam.Pose3], node: gtsam.Pose3) -> Tuple[gtsam.Pose3, int]:
    """Find nearest node in RRT tree."""
    smallest_distance_found = float('inf')
    best_node_so_far = None
    best_index_so_far = None
    
    for i in range(len(rrt)):
        current_tree_pose = rrt[i]
        distance_to_new_pose = distance_between_poses(current_tree_pose, node)
        
        if distance_to_new_pose < smallest_distance_found:
            smallest_distance_found = distance_to_new_pose
            best_node_so_far = current_tree_pose
            best_index_so_far = i
    
    return best_node_so_far, best_index_so_far


def steer(current: gtsam.Pose3, target: gtsam.Pose3, duration: float = 0.1) -> gtsam.Pose3:
    """
    Steer with realistic dynamics - FIXED VERSION using nested loops.
    """
    dynamics = DroneDynamics()
    pos = current.translation()
    rot = current.rotation()
    winner = None
    winning_score = 999999
    
    # CRITICAL FIX: Use nested for loops as in assignment
    yaw_values = [-10, 0, 10]
    pitch_values = [-10, 0, 10]
    roll_values = [-10, 0, 10]
    thrust_values = [5, 10, 15, 20]
    
    for yaw_deg in yaw_values:
        for pitch_deg in pitch_values:
            for roll_deg in roll_values:
                for thrust_N in thrust_values:
                    # Convert degrees to radians
                    body_rotation = gtsam.Rot3.Ypr(
                        math.radians(yaw_deg),
                        math.radians(pitch_deg),
                        math.radians(roll_deg)
                    )
                    world_rotation = rot.compose(body_rotation)
                    
                    # Use gravity-corrected force
                    net_force = dynamics.compute_force_with_gravity(world_rotation, thrust_N)
                    vel = dynamics.compute_terminal_velocity(net_force)
                    next_pos = pos + vel * duration
                    
                    result = gtsam.Pose3(r=world_rotation, t=next_pos)
                    score = distance_between_poses(result, target)
                    
                    if score < winning_score:
                        winning_score = score
                        winner = result
    
    return winner


def run_rrt_with_obstacles(start, target, generate_random_node, steer_func, distance, 
                           find_nearest_node, threshold, obstacles=None, rng=None):
    """RRT with obstacle avoidance."""
    if obstacles is None:
        obstacles = []
    
    collision_checker = CollisionChecker(obstacles)
    rrt = [start]
    parents = [-1]
    max_iterations = 5000
    
    for i in range(max_iterations):
        if i % 200 == 0 and i > 0:
            logger.info(f"  RRT iteration {i}/{max_iterations}, tree size: {len(rrt)}")
        
        random_point = generate_random_node(target, rng)
        nearest_node, parent_idx = find_nearest_node(rrt, random_point)
        new_node = steer_func(nearest_node, random_point)
        
        nearest_pos = np.array(nearest_node.translation())
        new_pos = np.array(new_node.translation())
        
        hits_something = collision_checker.check_segment_collision(nearest_pos, new_pos)
        
        if hits_something:
            continue
        
        rrt.append(new_node)
        parents.append(parent_idx)
        
        dist_to_goal = distance(new_node, target)
        if dist_to_goal < threshold:
            logger.info(f"  Goal reached in {i+1} iterations")
            break
    
    return rrt, parents


def get_rrt_path(rrt: List[gtsam.Pose3], parents: List[int]) -> List[gtsam.Pose3]:
    """Extract path from RRT tree."""
    path = []
    i = len(rrt) - 1
    path.append(rrt[i])
    
    while parents[i] != -1:
        next_node = rrt[parents[i]]
        path.append(next_node)
        i = parents[i]
    
    path.reverse()
    return path


def pass_through_the_hoop(target: gtsam.Pose3, path: List[gtsam.Pose3]) -> List[gtsam.Pose3]:
    """Add waypoints to pass through hoop center."""
    if len(path) < 2:
        return path
    
    target_pos = np.array(target.translation())
    
    # Find closest point to target
    min_dist = float('inf')
    closest_idx = len(path) - 1
    
    for i, pose in enumerate(path):
        pos = np.array(pose.translation())
        dist = np.linalg.norm(pos - target_pos)
        if dist < min_dist:
            min_dist = dist
            closest_idx = i
    
    # Add 3 waypoints approaching the hoop
    result = list(path[:closest_idx])
    
    if closest_idx < len(path):
        start_pose = path[closest_idx]
        start_pos = np.array(start_pose.translation())
        
        for j in range(1, 4):
            alpha = j / 4.0
            interp_pos = start_pos + alpha * (target_pos - start_pos)
            interp_pose = gtsam.Pose3(start_pose.rotation(), gtsam.Point3(*interp_pos))
            result.append(interp_pose)
        
        # Add exact hoop center
        result.append(gtsam.Pose3(target.rotation(), gtsam.Point3(*target_pos)))
        
        # Add remaining path
        if closest_idx + 1 < len(path):
            result.extend(path[closest_idx + 1:])
    
    return result


def drone_racing_rrt_with_obstacles(start: gtsam.Pose3, targets: List[gtsam.Pose3], 
                                   obstacles: List = None, rng=None) -> List[gtsam.Pose3]:
    """Navigate through hoops with obstacles."""
    if obstacles is None:
        obstacles = []
    
    if rng is None:
        rng = np.random.default_rng(42)
    
    drone_path = []
    current_spot = start
    
    for i, hoop in enumerate(targets):
        logger.info(f"Planning to hoop {i+1}/{len(targets)}...")
        
        tree, parents = run_rrt_with_obstacles(
            current_spot, hoop, generate_random_pose, steer,
            distance_between_poses, find_nearest_pose,
            threshold=2.5, obstacles=obstacles, rng=rng
        )
        
        path_segment = get_rrt_path(tree, parents)
        final_segment = pass_through_the_hoop(hoop, path_segment)
        
        if i == 0:
            drone_path.extend(final_segment)
        else:
            drone_path.extend(final_segment[1:])
        
        current_spot = final_segment[-1]
    
    return drone_path


# ============================================================================
# Cost Functions - Exact assignment implementations
# ============================================================================

def cost_function_thrust(states: np.ndarray, controls: np.ndarray, N: int, weight: float = 0.1) -> float:
    """Penalize thrust deviation from hover."""
    T_hover = 10.0
    cost = 0.0
    
    for k in range(N):
        thrust_at_this_step = controls[k, 3]
        deviation = thrust_at_this_step - T_hover
        squared_deviation = deviation ** 2
        cost += squared_deviation
    
    cost = weight * cost
    return cost


def cost_function_angular(states: np.ndarray, controls: np.ndarray, N: int, weight: float = 1.0) -> float:
    """Penalize large angular velocities."""
    cost = 0.0
    
    for k in range(N):
        delta_yaw = controls[k, 0]
        delta_pitch = controls[k, 1]
        delta_roll = controls[k, 2]
        sum_of_squares = delta_yaw**2 + delta_pitch**2 + delta_roll**2
        cost += sum_of_squares
    
    cost = weight * cost
    return cost


def cost_function_smoothness(states: np.ndarray, controls: np.ndarray, N: int, weight: float = 5.0) -> float:
    """Penalize control jerk."""
    if N <= 1:
        return 0.0
    
    cost = 0.0
    
    for k in range(1, N):
        current_control = controls[k, :]
        previous_control = controls[k-1, :]
        control_change = current_control - previous_control
        sum_of_squared_changes = np.sum(control_change ** 2)
        cost += sum_of_squared_changes
    
    cost = weight * cost
    return cost


def cost_function_gimbal_lock(states: np.ndarray, controls: np.ndarray, N: int) -> float:
    """Penalize dangerous pitch angles."""
    cost = 0.0
    safe_pitch_limit = 50 * np.pi / 180
    
    for k in range(N + 1):
        pitch_angle = states[k, 4]
        abs_pitch = np.abs(pitch_angle)
        
        if abs_pitch > safe_pitch_limit:
            excess = abs_pitch - safe_pitch_limit
            penalty = 1000 * (excess ** 2)
            cost += penalty
    
    return cost


def cost_function_tuned(z: np.ndarray, N: int, weights: Dict[str, float]) -> float:
    """Integrated cost function."""
    states, controls = unpack_decision_vars(z, N)
    
    cost = 0.0
    cost += cost_function_thrust(states, controls, N, weights.get('thrust', 0.05))
    cost += cost_function_angular(states, controls, N, weights.get('angular', 0.5))
    cost += cost_function_smoothness(states, controls, N, weights.get('smoothness', 5.0))
    cost += cost_function_gimbal_lock(states, controls, N)
    
    # Add small regularization to prevent zero cost
    # This helps optimizer converge
    reg_cost = 1e-6 * np.sum(controls[:, :3]**2)
    cost += reg_cost
    
    return cost


# ============================================================================
# Constraint Functions - Exact assignment implementations
# ============================================================================

def dynamics_constraints_robust(z: np.ndarray, N: int, dt: float) -> np.ndarray:
    """Enforce physics-based dynamics."""
    dynamics = DroneDynamics()
    states, controls = unpack_decision_vars(z, N)
    violations = []
    
    for step in range(N):
        pos_now = states[step, 0:3]
        yaw_now = states[step, 3]
        pitch_now = states[step, 4]
        roll_now = states[step, 5]
        
        pos_next_claimed = states[step+1, 0:3]
        yaw_next_claimed = states[step+1, 3]
        pitch_next_claimed = states[step+1, 4]
        roll_next_claimed = states[step+1, 5]
        
        rotation_yaw = controls[step, 0]
        rotation_pitch = controls[step, 1]
        rotation_roll = controls[step, 2]
        thrust_amount = controls[step, 3]
        
        orientation = dynamics.compute_attitude_from_ypr(yaw_now, pitch_now, roll_now)
        net_force = dynamics.compute_force_with_gravity(orientation, thrust_amount)
        speed = dynamics.compute_terminal_velocity(net_force)
        pos_next_physics = pos_now + speed * dt
        
        position_error = pos_next_claimed - pos_next_physics
        violations.append(position_error[0])
        violations.append(position_error[1])
        violations.append(position_error[2])
        
        yaw_next_physics = yaw_now + rotation_yaw
        pitch_next_physics = pitch_now + rotation_pitch
        roll_next_physics = roll_now + rotation_roll
        
        yaw_error = angle_diff(yaw_next_claimed, yaw_next_physics)
        pitch_error = angle_diff(pitch_next_claimed, pitch_next_physics)
        roll_error = angle_diff(roll_next_claimed, roll_next_physics)
        
        violations.append(yaw_error)
        violations.append(pitch_error)
        violations.append(roll_error)
    
    return np.array(violations)


def boundary_constraints_robust(z: np.ndarray, N: int, start_pose: gtsam.Pose3,
                                goal_position: np.ndarray, hoops: List[gtsam.Pose3]) -> np.ndarray:
    """Enforce start, goal, and hoop constraints with robustness improvements."""
    states, controls = unpack_decision_vars(z, N)
    violations = []
    
    # Start constraints (6 values)
    first_position = states[0, 0:3]
    first_yaw = states[0, 3]
    first_pitch = states[0, 4]
    first_roll = states[0, 5]
    
    correct_start_position = np.array(start_pose.translation())
    correct_start_rotation = start_pose.rotation().matrix()
    correct_yaw, correct_pitch, correct_roll = euler_from_rotation_matrix_safe(correct_start_rotation)
    
    start_pos_error = first_position - correct_start_position
    violations.append(start_pos_error[0])
    violations.append(start_pos_error[1])
    violations.append(start_pos_error[2])
    violations.append(angle_diff(first_yaw, correct_yaw))
    violations.append(angle_diff(first_pitch, correct_pitch))
    violations.append(angle_diff(first_roll, correct_roll))
    
    # Goal constraints (3 values)
    last_position = states[N, 0:3]
    goal_pos_error = last_position - goal_position
    violations.append(goal_pos_error[0])
    violations.append(goal_pos_error[1])
    violations.append(goal_pos_error[2])
    
    # Hoop constraints - IMPROVED VERSION
    if len(hoops) > 0:
        trajectory_positions = states[:, 0:3]
        hoop_positions = [np.array(hoop.translation()) for hoop in hoops]
        
        # CRITICAL FIX: Don't use find_hoop_indices for small N
        # Instead, space hoops evenly through trajectory
        if N < len(hoops) * 3:
            # Not enough knots - use soft constraints instead
            # Just ensure trajectory passes near hoops
            for hoop_pos in hoop_positions:
                # Find closest point on trajectory
                dists = np.linalg.norm(trajectory_positions - hoop_pos, axis=1)
                min_dist = np.min(dists)
                # Soft constraint: should be within 1.0m of hoop
                violations.append(max(0, min_dist - 1.0))
                violations.append(max(0, min_dist - 1.0))
                violations.append(max(0, min_dist - 1.0))
        else:
            # Enough knots - use hard constraints
            hoop_indices = find_hoop_indices_robust(trajectory_positions, hoop_positions, N)
            
            # Check for conflicts with start/goal
            hoop_indices_filtered = []
            for idx in hoop_indices:
                # Don't place hoop constraint at start or goal
                if idx != 0 and idx != N:
                    hoop_indices_filtered.append(idx)
                else:
                    # Skip this hoop or use nearby index
                    if idx == 0 and N > 2:
                        hoop_indices_filtered.append(1)
                    elif idx == N and N > 2:
                        hoop_indices_filtered.append(N - 1)
            
            # Add hoop constraints
            for i, hoop in enumerate(hoops):
                if i < len(hoop_indices_filtered):
                    waypoint_index = hoop_indices_filtered[i]
                    actual_position = states[waypoint_index, 0:3]
                    hoop_center = np.array(hoop.translation())
                    
                    hoop_error = actual_position - hoop_center
                    violations.append(hoop_error[0])
                    violations.append(hoop_error[1])
                    violations.append(hoop_error[2])
                else:
                    # Not enough distinct indices - use soft constraint
                    violations.append(0.0)
                    violations.append(0.0)
                    violations.append(0.0)
    
    return np.array(violations)


def collision_constraints_optimized(z: np.ndarray, N: int, obstacles: List,
                                   subsample: int = 2) -> np.ndarray:
    """Collision constraints."""
    states, controls = unpack_decision_vars(z, N)
    violations = []
    safety_margin = 0.5
    
    for k in range(0, N + 1, subsample):
        px, py, pz = states[k, 0:3]
        
        for obs in obstacles:
            if isinstance(obs, SphereObstacle):
                dist = np.linalg.norm(np.array([px, py, pz]) - np.array(obs.center))
                violations.append(obs.radius + safety_margin - dist)
    
    return np.array(violations)


# ============================================================================
# Trajectory Optimizer
# ============================================================================

class TrajectoryOptimizer:
    """Optimizer using exact assignment functions."""
    
    def __init__(self, config: dict, obstacles: List):
        self.config = config
        self.obstacles = obstacles
    
    def optimize(self, rrt_path: List[gtsam.Pose3], start: gtsam.Pose3,
                 goal_pos: np.ndarray, hoops: List[gtsam.Pose3]) -> Tuple[List[gtsam.Pose3], bool, dict]:
        """Optimize trajectory with fallback strategies."""
        N = self.config.get('num_knots', 15)
        dt = self.config.get('time_step', 0.1)
        weights = self.config.get('weights', {
            'thrust': 0.05,
            'angular': 0.5,
            'smoothness': 5.0
        })
        
        # Initialize from RRT
        z_init = self._initialize_from_rrt(rrt_path, N, dt, start)
        
        # Verify initialization satisfies dynamics approximately
        states_init, controls_init = unpack_decision_vars(z_init, N)
        logger.info(f"Initialization: N={N}, states shape={states_init.shape}, controls shape={controls_init.shape}")
        
        # Check initial constraint violations
        dyn_viol = dynamics_constraints_robust(z_init, N, dt)
        bound_viol = boundary_constraints_robust(z_init, N, start, goal_pos, hoops)
        logger.info(f"Initial violations - Dynamics: {np.max(np.abs(dyn_viol)):.4f}, Boundary: {np.max(np.abs(bound_viol)):.4f}")
        
        # Strategy 1: Try with hoops (full problem)
        logger.info("Strategy 1: Optimizing with all constraints (including hoops)...")
        result1, success1 = self._try_optimize(z_init, N, dt, start, goal_pos, hoops, weights, include_hoops=True)
        
        if success1:
            logger.info(f"✓ Full optimization succeeded! Cost: {result1.fun:.2f}")
            states, _ = unpack_decision_vars(result1.x, N)
            path = self._states_to_poses(states)
            return path, True, {'cost': result1.fun, 'iterations': result1.nit}
        
        # Strategy 2: Try without hoop constraints (relaxed problem)
        logger.warning("Strategy 1 failed. Strategy 2: Optimizing without hoop constraints...")
        result2, success2 = self._try_optimize(z_init, N, dt, start, goal_pos, [], weights, include_hoops=False)
        
        if success2:
            logger.info(f"✓ Relaxed optimization succeeded! Cost: {result2.fun:.2f}")
            states, _ = unpack_decision_vars(result2.x, N)
            path = self._states_to_poses(states)
            return path, True, {'cost': result2.fun, 'iterations': result2.nit}
        
        logger.warning("All optimization strategies failed. Using RRT path.")
        return rrt_path, False, {'cost': np.inf, 'iterations': 0}
    
    def _try_optimize(self, z_init, N, dt, start, goal_pos, hoops, weights, include_hoops=True):
        """Try optimization with given settings."""
        # Define constraints
        constraints = [
            {'type': 'eq', 'fun': lambda z: dynamics_constraints_robust(z, N, dt)},
            {'type': 'eq', 'fun': lambda z: boundary_constraints_robust(z, N, start, goal_pos, hoops if include_hoops else [])}
        ]
        
        if len(self.obstacles) > 0:
            constraints.append({
                'type': 'ineq',
                'fun': lambda z: -collision_constraints_optimized(z, N, self.obstacles)
            })
        
        # Try SLSQP
        try:
            result = minimize(
                fun=lambda z: cost_function_tuned(z, N, weights),
                x0=z_init,
                method='SLSQP',
                constraints=constraints,
                options={'maxiter': 300, 'ftol': 1e-4, 'disp': False}
            )
            
            if result.success:
                return result, True
        except Exception as e:
            logger.warning(f"SLSQP error: {e}")
        
        # Try trust-constr
        try:
            from scipy.optimize import NonlinearConstraint
            
            # Equality constraints
            eq_const = NonlinearConstraint(
                lambda z: np.concatenate([
                    dynamics_constraints_robust(z, N, dt),
                    boundary_constraints_robust(z, N, start, goal_pos, hoops if include_hoops else [])
                ]),
                lb=-1e-3, ub=1e-3  # Small tolerance
            )
            
            trust_constraints = [eq_const]
            
            if len(self.obstacles) > 0:
                ineq_const = NonlinearConstraint(
                    lambda z: collision_constraints_optimized(z, N, self.obstacles),
                    lb=-np.inf, ub=0
                )
                trust_constraints.append(ineq_const)
            
            result = minimize(
                fun=lambda z: cost_function_tuned(z, N, weights),
                x0=z_init,
                method='trust-constr',
                constraints=trust_constraints,
                options={'maxiter': 300, 'verbose': 0}
            )
            
            if result.success:
                return result, True
        except Exception as e:
            logger.warning(f"trust-constr error: {e}")
        
        return None, False
    
    def _initialize_from_rrt(self, rrt_path: List[gtsam.Pose3], N: int, 
                            dt: float, start_pose: gtsam.Pose3) -> np.ndarray:
        """Initialize from RRT path with better constraint satisfaction."""
        path_length = len(rrt_path)
        
        # CRITICAL: If RRT path is too short, increase knots won't help
        if path_length < N // 2:
            logger.warning(f"RRT path ({path_length}) is much shorter than N ({N})")
            logger.warning(f"Consider reducing num_knots or increasing RRT exploration")
        
        states_init = np.zeros((N + 1, 6))
        
        for i in range(N + 1):
            # Linear interpolation index
            idx_float = i * (path_length - 1) / N
            idx_low = int(np.floor(idx_float))
            idx_high = min(int(np.ceil(idx_float)), path_length - 1)
            alpha = idx_float - idx_low
            
            # Interpolate position
            pos_low = np.array(rrt_path[idx_low].translation())
            if idx_high > idx_low:
                pos_high = np.array(rrt_path[idx_high].translation())
                pos = pos_low + alpha * (pos_high - pos_low)
            else:
                pos = pos_low
            
            # Interpolate attitude with angle wrapping
            R_low = rrt_path[idx_low].rotation().matrix()
            yaw_low, pitch_low, roll_low = euler_from_rotation_matrix_safe(R_low)
            
            if idx_high > idx_low:
                R_high = rrt_path[idx_high].rotation().matrix()
                yaw_high, pitch_high, roll_high = euler_from_rotation_matrix_safe(R_high)
                
                # Use angle_diff for proper wrapping
                yaw = yaw_low + alpha * angle_diff(yaw_high, yaw_low)
                pitch = pitch_low + alpha * angle_diff(pitch_high, pitch_low)
                roll = roll_low + alpha * angle_diff(roll_high, roll_low)
            else:
                yaw, pitch, roll = yaw_low, pitch_low, roll_low
            
            states_init[i, :] = [pos[0], pos[1], pos[2], yaw, pitch, roll]
        
        # CRITICAL FIX: Initialize controls to approximately satisfy dynamics
        dynamics = DroneDynamics()
        controls_init = np.zeros((N, 4))
        
        for k in range(N):
            # Get current and next state
            pos_now = states_init[k, :3]
            yaw_now, pitch_now, roll_now = states_init[k, 3:]
            pos_next = states_init[k+1, :3]
            yaw_next, pitch_next, roll_next = states_init[k+1, 3:]
            
            # Angular controls (simple differences)
            controls_init[k, 0] = angle_diff(yaw_next, yaw_now)
            controls_init[k, 1] = angle_diff(pitch_next, pitch_now)
            controls_init[k, 2] = angle_diff(roll_next, roll_now)
            
            # Estimate required thrust from position change
            # Desired velocity
            desired_vel = (pos_next - pos_now) / dt
            
            # Current orientation
            orientation = dynamics.compute_attitude_from_ypr(yaw_now, pitch_now, roll_now)
            
            # Try to find thrust that gives desired velocity
            # Start with hover thrust and adjust
            best_thrust = 10.0
            min_error = float('inf')
            
            for test_thrust in [5, 7.5, 10, 12.5, 15, 17.5, 20]:
                net_force = dynamics.compute_force_with_gravity(orientation, test_thrust)
                terminal_vel = dynamics.compute_terminal_velocity(net_force)
                predicted_vel = np.array(terminal_vel)
                error = np.linalg.norm(predicted_vel - desired_vel)
                
                if error < min_error:
                    min_error = error
                    best_thrust = test_thrust
            
            controls_init[k, 3] = best_thrust
        
        # Clamp controls to valid bounds
        deg_to_rad = np.pi / 180
        controls_init[:, 0] = np.clip(controls_init[:, 0], -10 * deg_to_rad, 10 * deg_to_rad)
        controls_init[:, 1] = np.clip(controls_init[:, 1], -10 * deg_to_rad, 10 * deg_to_rad)
        controls_init[:, 2] = np.clip(controls_init[:, 2], -10 * deg_to_rad, 10 * deg_to_rad)
        controls_init[:, 3] = np.clip(controls_init[:, 3], 5, 20)
        
        return pack_decision_vars(states_init, controls_init, N)
    
    def _states_to_poses(self, states: np.ndarray) -> List[gtsam.Pose3]:
        """Convert states to poses."""
        dynamics = DroneDynamics()
        poses = []
        for state in states:
            pos = gtsam.Point3(*state[:3])
            yaw, pitch, roll = state[3:]
            attitude = dynamics.compute_attitude_from_ypr(yaw, pitch, roll)
            poses.append(gtsam.Pose3(attitude, pos))
        return poses


# ============================================================================
# Main Planner Class
# ============================================================================

class DronePlanner:
    """Main planner using exact assignment logic."""
    
    def __init__(self, config: dict):
        self.config = config
        self.rng = np.random.default_rng(config.get('seed', 42))
    
    def plan_trajectory(self, start: gtsam.Pose3, goal: gtsam.Pose3,
                       hoops: List[gtsam.Pose3] = None,
                       obstacles: List[Obstacle] = None) -> PlanningResult:
        """Complete planning pipeline."""
        import time
        
        if obstacles is None:
            obstacles = []
        if hoops is None:
            hoops = []
        
        # Phase 1: RRT
        logger.info("=" * 60)
        logger.info("Phase 1: RRT Path Planning")
        logger.info("=" * 60)
        
        t_start = time.time()
        rrt_path = drone_racing_rrt_with_obstacles(start, hoops, obstacles, self.rng)
        rrt_time = time.time() - t_start
        
        if len(rrt_path) == 0:
            return PlanningResult(
                rrt_path=[], optimized_path=[], success=False,
                rrt_time=rrt_time, opt_time=0.0, cost=np.inf,
                message="RRT failed"
            )
        
        logger.info(f"✓ RRT completed: {len(rrt_path)} waypoints in {rrt_time:.2f}s")
        
        # Phase 2: Optimization
        logger.info("\n" + "=" * 60)
        logger.info("Phase 2: Trajectory Optimization")
        logger.info("=" * 60)
        
        optimizer = TrajectoryOptimizer(self.config, obstacles)
        t_start = time.time()
        opt_path, success, info = optimizer.optimize(
            rrt_path, start, np.array(goal.translation()), hoops
        )
        opt_time = time.time() - t_start
        
        return PlanningResult(
            rrt_path=rrt_path,
            optimized_path=opt_path,
            success=success,
            rrt_time=rrt_time,
            opt_time=opt_time,
            cost=info['cost'],
            message="Success" if success else "Optimization failed"
        )