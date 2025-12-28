"""
Visualization utilities for drone trajectories.
Enhanced version matching Colab quality.
"""

import plotly.graph_objects as go
import numpy as np
import gtsam
from typing import List
from drone_planner import PlanningResult, SphereObstacle


def extract_positions(path: List[gtsam.Pose3]) -> np.ndarray:
    """Extract positions from path of poses."""
    return np.array([np.array(pose.translation()) for pose in path])


def plot_path(fig, path: List[gtsam.Pose3], color: str, name: str, 
             width: int = 4, dash: str = None, opacity: float = 1.0):
    """Add path to plotly figure."""
    if len(path) == 0:
        return
    
    positions = extract_positions(path)
    
    fig.add_trace(go.Scatter3d(
        x=positions[:, 0],
        y=positions[:, 1],
        z=positions[:, 2],
        mode='lines+markers',
        name=name,
        line=dict(color=color, width=width, dash=dash),
        marker=dict(size=3, color=color),
        opacity=opacity
    ))


def plot_obstacles(fig, obstacles: List[SphereObstacle]):
    """Add obstacles to plotly figure."""
    for obs in obstacles:
        # Create sphere surface with more detail
        u = np.linspace(0, 2 * np.pi, 30)
        v = np.linspace(0, np.pi, 30)
        x = obs.center[0] + obs.radius * np.outer(np.cos(u), np.sin(v))
        y = obs.center[1] + obs.radius * np.outer(np.sin(u), np.sin(v))
        z = obs.center[2] + obs.radius * np.outer(np.ones(np.size(u)), np.cos(v))
        
        fig.add_trace(go.Surface(
            x=x, y=y, z=z,
            opacity=0.4,
            colorscale=[[0, 'rgba(255,0,0,0.3)'], [1, 'rgba(255,0,0,0.3)']],
            showscale=False,
            name=obs.name,
            hovertext=obs.name,
            lighting=dict(ambient=0.8, diffuse=0.8, specular=0.5),
            lightposition=dict(x=100, y=100, z=100)
        ))


def plot_hoops(fig, hoops: List[gtsam.Pose3], radius: float = 1.0):
    """Add racing hoops to plotly figure with enhanced visuals."""
    theta = np.linspace(0, 2*np.pi, 50)  # More points for smoother circles
    
    for i, hoop in enumerate(hoops):
        center = np.array(hoop.translation())
        
        # Create circle in XY plane
        x_circle = radius * np.cos(theta)
        y_circle = radius * np.sin(theta)
        z_circle = np.zeros_like(theta)
        
        # Rotate by hoop orientation
        R = hoop.rotation().matrix()
        points = np.vstack([x_circle, y_circle, z_circle])
        rotated = R @ points
        
        # Translate to hoop center
        x = rotated[0, :] + center[0]
        y = rotated[1, :] + center[1]
        z = rotated[2, :] + center[2]
        
        # Add the hoop ring
        fig.add_trace(go.Scatter3d(
            x=x, y=y, z=z,
            mode='lines',
            name=f'Hoop {i+1}',
            line=dict(color='gold', width=10),
            showlegend=(i == 0),
            hovertext=f'Hoop {i+1}',
            hoverinfo='text'
        ))
        
        # Add center marker for each hoop
        fig.add_trace(go.Scatter3d(
            x=[center[0]], y=[center[1]], z=[center[2]],
            mode='markers',
            marker=dict(size=4, color='gold', symbol='circle'),
            showlegend=False,
            hovertext=f'Hoop {i+1} Center',
            hoverinfo='text'
        ))


def plot_start_goal(fig, start: gtsam.Pose3, goal: gtsam.Pose3):
    """Add start and goal markers."""
    start_pos = np.array(start.translation())
    goal_pos = np.array(goal.translation())
    
    fig.add_trace(go.Scatter3d(
        x=[start_pos[0]], y=[start_pos[1]], z=[start_pos[2]],
        mode='markers',
        name='Start',
        marker=dict(size=12, color='limegreen', symbol='diamond', 
                   line=dict(color='darkgreen', width=2))
    ))
    
    fig.add_trace(go.Scatter3d(
        x=[goal_pos[0]], y=[goal_pos[1]], z=[goal_pos[2]],
        mode='markers',
        name='Goal',
        marker=dict(size=12, color='red', symbol='diamond',
                   line=dict(color='darkred', width=2))
    ))


def visualize_result(result: PlanningResult, start: gtsam.Pose3, goal: gtsam.Pose3,
                    hoops: List[gtsam.Pose3], obstacles: List[SphereObstacle],
                    title: str = "Drone Racing Trajectory"):
    """Create complete visualization of planning result - HD Quality."""
    
    fig = go.Figure()
    
    # Plot paths - RRT first (background), then optimized (foreground)
    if len(result.rrt_path) > 0:
        plot_path(fig, result.rrt_path, 'cyan', 'RRT Path', 
                 width=4, dash='dot', opacity=0.6)
    
    if result.success and len(result.optimized_path) > 0:
        plot_path(fig, result.optimized_path, 'magenta', 'Optimized Path', 
                 width=6, opacity=1.0)
    
    # Plot environment
    plot_obstacles(fig, obstacles)
    plot_hoops(fig, hoops)
    plot_start_goal(fig, start, goal)
    
    # Enhanced layout for HD quality
    fig.update_layout(
        title=dict(
            text=f"<b>{title}</b><br>"
                 f"<sub>RRT: {len(result.rrt_path)} waypoints ({result.rrt_time:.1f}s) | "
                 f"Optimized: {len(result.optimized_path)} waypoints ({result.opt_time:.1f}s) | "
                 f"Cost: {result.cost:.1f}</sub>",
            x=0.5,
            xanchor='center',
            font=dict(size=20)
        ),
        scene=dict(
            xaxis=dict(
                title='X (East)',
                backgroundcolor="rgb(230, 230,230)",
                gridcolor="white",
                showbackground=True,
                zerolinecolor="white",
            ),
            yaxis=dict(
                title='Y (North)',
                backgroundcolor="rgb(230, 230,230)",
                gridcolor="white",
                showbackground=True,
                zerolinecolor="white"
            ),
            zaxis=dict(
                title='Z (Up)',
                backgroundcolor="rgb(230, 230,230)",
                gridcolor="white",
                showbackground=True,
                zerolinecolor="white",
            ),
            aspectmode='cube',
            camera=dict(
                eye=dict(x=1.5, y=1.5, z=1.3),
                center=dict(x=0, y=0, z=0)
            ),
            bgcolor='rgb(240, 240, 240)'
        ),
        width=1200,
        height=900,
        showlegend=True,
        legend=dict(
            x=0.02, 
            y=0.98,
            bgcolor='rgba(255, 255, 255, 0.8)',
            bordercolor='black',
            borderwidth=1,
            font=dict(size=12)
        ),
        paper_bgcolor='white',
        font=dict(family='Arial, sans-serif', size=12)
    )
    
    # Add better hover interactions
    fig.update_traces(hovertemplate='<b>%{fullData.name}</b><br>'
                                   'X: %{x:.2f}<br>'
                                   'Y: %{y:.2f}<br>'
                                   'Z: %{z:.2f}<br>'
                                   '<extra></extra>')
    
    fig.show()


def animate_trajectory(result: PlanningResult, start: gtsam.Pose3, goal: gtsam.Pose3,
                      hoops: List[gtsam.Pose3], obstacles: List[SphereObstacle],
                      fps: int = 20, title: str = "Animated Trajectory"):
    """Create animated trajectory visualization (like the Colab notebook)."""
    if not result.success:
        print("Cannot animate failed optimization")
        return
    
    positions = extract_positions(result.optimized_path)
    
    # Create frames for animation
    frames = []
    for i in range(1, len(positions) + 1):
        frame_data = [
            go.Scatter3d(
                x=positions[:i, 0],
                y=positions[:i, 1],
                z=positions[:i, 2],
                mode='lines+markers',
                line=dict(color='magenta', width=8),
                marker=dict(
                    size=5, 
                    color=np.arange(i),
                    colorscale='Viridis',
                    showscale=False
                ),
                name='Trajectory'
            )
        ]
        frames.append(go.Frame(data=frame_data, name=f'frame{i}'))
    
    # Initial figure
    fig = go.Figure(
        data=[go.Scatter3d(
            x=[positions[0, 0]],
            y=[positions[0, 1]],
            z=[positions[0, 2]],
            mode='lines+markers',
            line=dict(color='magenta', width=8),
            marker=dict(size=5, color='magenta'),
            name='Trajectory'
        )],
        frames=frames
    )
    
    # Add environment (static)
    for obs in obstacles:
        u = np.linspace(0, 2 * np.pi, 30)
        v = np.linspace(0, np.pi, 30)
        x = obs.center[0] + obs.radius * np.outer(np.cos(u), np.sin(v))
        y = obs.center[1] + obs.radius * np.outer(np.sin(u), np.sin(v))
        z = obs.center[2] + obs.radius * np.outer(np.ones(np.size(u)), np.cos(v))
        
        fig.add_trace(go.Surface(
            x=x, y=y, z=z,
            opacity=0.3,
            colorscale=[[0, 'red'], [1, 'red']],
            showscale=False,
            name=obs.name
        ))
    
    plot_hoops(fig, hoops)
    plot_start_goal(fig, start, goal)
    
    # Animation settings
    fig.update_layout(
        title=f"<b>{title}</b><br><sub>Press Play to animate trajectory</sub>",
        scene=dict(
            xaxis_title='X (East)',
            yaxis_title='Y (North)',
            zaxis_title='Z (Up)',
            aspectmode='cube',
            camera=dict(eye=dict(x=1.5, y=1.5, z=1.3)),
            bgcolor='rgb(240, 240, 240)'
        ),
        updatemenus=[{
            'type': 'buttons',
            'showactive': False,
            'y': 0.95,
            'x': 0.1,
            'xanchor': 'left',
            'yanchor': 'top',
            'buttons': [
                {
                    'label': '▶ Play',
                    'method': 'animate',
                    'args': [None, {
                        'frame': {'duration': 1000//fps, 'redraw': True},
                        'fromcurrent': True,
                        'mode': 'immediate',
                        'transition': {'duration': 0}
                    }]
                },
                {
                    'label': '⏸ Pause',
                    'method': 'animate',
                    'args': [[None], {
                        'frame': {'duration': 0, 'redraw': False},
                        'mode': 'immediate',
                        'transition': {'duration': 0}
                    }]
                },
                {
                    'label': '⏮ Reset',
                    'method': 'animate',
                    'args': [[frames[0].name], {
                        'frame': {'duration': 0, 'redraw': True},
                        'mode': 'immediate',
                        'transition': {'duration': 0}
                    }]
                }
            ]
        }],
        width=1200,
        height=900
    )
    
    fig.show()


def plot_velocity_profile(result: PlanningResult, dt: float = 0.1):
    """Plot velocity and acceleration profiles."""
    if not result.success:
        print("Cannot plot velocity profile for failed optimization")
        return
    
    positions = extract_positions(result.optimized_path)
    
    # Compute velocities
    velocities = np.diff(positions, axis=0) / dt
    speeds = np.linalg.norm(velocities, axis=1)
    
    # Compute accelerations
    accelerations = np.diff(velocities, axis=0) / dt
    accel_mags = np.linalg.norm(accelerations, axis=1)
    
    # Time vector
    time = np.arange(len(speeds)) * dt
    time_accel = np.arange(len(accel_mags)) * dt
    
    # Create subplots
    from plotly.subplots import make_subplots
    
    fig = make_subplots(
        rows=2, cols=1,
        subplot_titles=('Speed Profile', 'Acceleration Profile'),
        vertical_spacing=0.12,
        specs=[[{"type": "scatter"}],
               [{"type": "scatter"}]]
    )
    
    # Speed plot
    fig.add_trace(
        go.Scatter(
            x=time, y=speeds,
            mode='lines',
            name='Speed',
            line=dict(color='blue', width=3),
            fill='tozeroy',
            fillcolor='rgba(0,0,255,0.1)'
        ),
        row=1, col=1
    )
    
    # Acceleration plot
    fig.add_trace(
        go.Scatter(
            x=time_accel, y=accel_mags,
            mode='lines',
            name='Acceleration',
            line=dict(color='red', width=3),
            fill='tozeroy',
            fillcolor='rgba(255,0,0,0.1)'
        ),
        row=2, col=1
    )
    
    fig.update_xaxes(title_text="Time (s)", row=1, col=1)
    fig.update_xaxes(title_text="Time (s)", row=2, col=1)
    fig.update_yaxes(title_text="Speed (m/s)", row=1, col=1)
    fig.update_yaxes(title_text="Acceleration (m/s²)", row=2, col=1)
    
    fig.update_layout(
        title='<b>Velocity and Acceleration Analysis</b>',
        height=700,
        width=1000,
        showlegend=True,
        hovermode='x unified',
        font=dict(family='Arial, sans-serif', size=12)
    )
    
    fig.show()
    
    # Print stats
    print("\n" + "=" * 60)
    print("VELOCITY & ACCELERATION STATISTICS")
    print("=" * 60)
    print(f"Max speed: {speeds.max():.2f} m/s")
    print(f"Mean speed: {speeds.mean():.2f} m/s")
    print(f"Max acceleration: {accel_mags.max():.2f} m/s²")
    print(f"Mean acceleration: {accel_mags.mean():.2f} m/s²")
    print(f"Flight time: {time[-1]:.2f} seconds")