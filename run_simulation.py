"""
Main simulation runner for drone racing trajectory optimization.
Updated to work with fixed drone_planner using your exact assignment code.

Usage:
    python run_simulation.py --scenario racing_easy
    python run_simulation.py --scenario racing_hard
    python run_simulation.py --scenario racing_easy --animate --velocity
"""

import argparse
import yaml
import gtsam
import math
import numpy as np
from pathlib import Path
from drone_planner import DronePlanner, SphereObstacle
from visualization import visualize_result


def load_config(config_path: str = "config.yaml") -> dict:
    """Load configuration from YAML file."""
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)


def create_hoop(x: float, y: float, z: float, yaw: float = 0.0) -> gtsam.Pose3:
    """Create hoop pose."""
    return gtsam.Pose3(
        gtsam.Rot3.Yaw(math.radians(yaw)),
        gtsam.Point3(x, y, z)
    )


def create_sphere_obstacle(center: list, radius: float, name: str) -> SphereObstacle:
    """Create sphere obstacle."""
    return SphereObstacle(
        center=np.array(center),
        radius=radius,
        name=name
    )


def setup_racing_easy():
    """Setup easy racing scenario - matching your assignment."""
    start = gtsam.Pose3(gtsam.Rot3(), gtsam.Point3(1, 3, 8))
    goal = gtsam.Pose3(gtsam.Rot3(), gtsam.Point3(9, 7, 6))
    
    # Target hoops (what RRT aims for)
    targets = [
        create_hoop(3, 5, 7, 0),
        create_hoop(5, 7, 5, 45),
        create_hoop(7, 5, 7, 90),
        create_hoop(8, 6, 6, 0)
    ]
    
    # Hoops for visualization (same as targets)
    hoops = targets
    
    obstacles = [
        create_sphere_obstacle([4, 4, 6], 0.8, "Pillar 1"),
        create_sphere_obstacle([6, 6, 6], 0.8, "Pillar 2")
    ]
    
    return start, goal, targets, hoops, obstacles


def setup_racing_hard():
    """Setup hard racing scenario."""
    start = gtsam.Pose3(gtsam.Rot3(), gtsam.Point3(1, 3, 8))
    goal = gtsam.Pose3(gtsam.Rot3(), gtsam.Point3(9, 7, 6))
    
    targets = [
        create_hoop(3, 5, 7, 0),
        create_hoop(5, 7, 5, 45),
        create_hoop(7, 5, 7, 90),
        create_hoop(8, 6, 6, 0)
    ]
    
    hoops = targets
    
    obstacles = [
        create_sphere_obstacle([4, 4, 6], 0.8, "Pillar 1"),
        create_sphere_obstacle([6, 6, 6], 0.8, "Pillar 2"),
        create_sphere_obstacle([5, 3, 7], 0.7, "Pillar 3"),
        create_sphere_obstacle([3, 6, 5], 0.7, "Pillar 4"),
        create_sphere_obstacle([7, 4, 6], 0.6, "Pillar 5"),
        create_sphere_obstacle([8, 8, 7], 0.6, "Pillar 6"),
        create_sphere_obstacle([2, 7, 6], 0.5, "Pillar 7"),
        create_sphere_obstacle([6, 3, 8], 0.5, "Pillar 8")
    ]
    
    return start, goal, targets, hoops, obstacles


def main():
    parser = argparse.ArgumentParser(description="Run drone racing simulation")
    parser.add_argument(
        '--scenario',
        type=str,
        choices=['racing_easy', 'racing_hard'],
        default='racing_easy',
        help='Scenario to run'
    )
    parser.add_argument(
        '--visualize',
        action='store_true',
        default=True,
        help='Show visualization'
    )
    parser.add_argument(
        '--animate',
        action='store_true',
        default=False,
        help='Show animated trajectory (slower)'
    )
    parser.add_argument(
        '--velocity',
        action='store_true',
        default=False,
        help='Show velocity/acceleration profiles'
    )
    args = parser.parse_args()
    
    # Load configuration
    print("\n" + "=" * 80)
    print(f"DRONE RACING TRAJECTORY OPTIMIZER")
    print("=" * 80)
    print(f"Scenario: {args.scenario}")
    
    config = load_config()
    
    # Setup scenario
    if args.scenario == 'racing_easy':
        start, goal, targets, hoops, obstacles = setup_racing_easy()
    else:
        start, goal, targets, hoops, obstacles = setup_racing_hard()
    
    print(f"Start: {start.translation()}")
    print(f"Goal: {goal.translation()}")
    print(f"Hoops: {len(hoops)}")
    print(f"Obstacles: {len(obstacles)}")
    
    # Create planner and run
    planner = DronePlanner(config)
    result = planner.plan_trajectory(start, goal, targets, obstacles)
    
    # Print results
    print("\n" + "=" * 80)
    print("RESULTS")
    print("=" * 80)
    print(f"Status: {result.message}")
    print(f"RRT Path: {len(result.rrt_path)} waypoints in {result.rrt_time:.2f}s")
    if result.success:
        print(f"✓ Optimized Path: {len(result.optimized_path)} waypoints in {result.opt_time:.2f}s")
        print(f"✓ Final Cost: {result.cost:.2f}")
    else:
        print(f"✗ Optimization failed - showing RRT path only")
    print(f"Total Time: {result.rrt_time + result.opt_time:.2f}s")
    
    # Visualize
    if args.visualize:
        print("\nGenerating visualization...")
        visualize_result(result, start, goal, hoops, obstacles, 
                        title=f"Drone Racing - {args.scenario.replace('_', ' ').title()}")
    
    if args.animate and result.success:
        print("\nGenerating animation (this may take a moment)...")
        from visualization import animate_trajectory
        animate_trajectory(result, start, goal, hoops, obstacles,
                          title=f"Animated - {args.scenario.replace('_', ' ').title()}")
    
    if args.velocity and result.success:
        print("\nGenerating velocity profiles...")
        from visualization import plot_velocity_profile
        plot_velocity_profile(result)


if __name__ == "__main__":
    main()