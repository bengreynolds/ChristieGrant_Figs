import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import numpy as np

# Create test 3D plot
fig = plt.figure()
ax = fig.add_subplot(111, projection='3d')

# Create some test trajectories
trajectories = []
for i in range(5):
    x = np.linspace(i, i+2, 50)
    y = np.linspace(0, 1, 50) + i*0.5
    z = np.sin(x) + i*0.3
    trajectories.append((x, y, z))
    ax.plot(x, y, z, color='gray', linewidth=2)

# Test click detection
def test_click(event):
    if event.inaxes != ax or event.xdata is None or event.ydata is None:
        return
    
    print(f"Click at: ({event.xdata:.2f}, {event.ydata:.2f})")
    
    # Get axis limits
    xlims = ax.get_xlim()
    ylims = ax.get_ylim() 
    zlims = ax.get_zlim()
    
    x_range = xlims[1] - xlims[0]
    y_range = ylims[1] - ylims[0]
    z_range = zlims[1] - zlims[0]
    
    print(f"Axis ranges: X={x_range:.2f}, Y={y_range:.2f}, Z={z_range:.2f}")
    
    threshold = min(x_range, y_range) * 0.5
    print(f"Threshold: {threshold:.2f}")
    
    # Find closest trajectory
    min_dist = float('inf')
    closest_idx = -1
    
    for i, (x_coords, y_coords, z_coords) in enumerate(trajectories):
        distances = np.sqrt((x_coords - event.xdata)**2 + (y_coords - event.ydata)**2)
        min_traj_dist = np.min(distances)
        print(f"Trajectory {i} min distance: {min_traj_dist:.2f}")
        
        if min_traj_dist < min_dist:
            min_dist = min_traj_dist
            closest_idx = i
    
    print(f"Closest: trajectory {closest_idx}, distance {min_dist:.2f}")
    print(f"Would select: {min_dist < threshold}")
    print("---")

# Connect click handler
fig.canvas.mpl_connect('button_press_event', test_click)

ax.set_xlabel('X')
ax.set_ylabel('Y')
ax.set_zlabel('Z')
ax.set_title('3D Selection Test')

plt.show()