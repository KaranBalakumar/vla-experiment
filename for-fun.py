import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

# Define a simple 3D cube vertices
def create_cube():
    """Create vertices of a unit cube centered at origin"""
    vertices = np.array([
        [-1, -1, -1],
        [1, -1, -1],
        [1, 1, -1],
        [-1, 1, -1],
        [-1, -1, 1],
        [1, -1, 1],
        [1, 1, 1],
        [-1, 1, 1]
    ])
    return vertices.T  # Shape: (3, 8)

# Rotation matrices
def rotation_matrix_x(angle):
    """Rotation matrix around X-axis"""
    c, s = np.cos(angle), np.sin(angle)
    return np.array([
        [1, 0, 0],
        [0, c, -s],
        [0, s, c]
    ])

def rotation_matrix_y(angle):
    """Rotation matrix around Y-axis"""
    c, s = np.cos(angle), np.sin(angle)
    return np.array([
        [c, 0, s],
        [0, 1, 0],
        [-s, 0, c]
    ])

def rotation_matrix_z(angle):
    """Rotation matrix around Z-axis"""
    c, s = np.cos(angle), np.sin(angle)
    return np.array([
        [c, -s, 0],
        [s, c, 0],
        [0, 0, 1]
    ])

# Create figure with subplots
fig = plt.figure(figsize=(15, 5))

# Original cube
ax1 = fig.add_subplot(131, projection='3d')
cube = create_cube()
ax1.scatter(cube[0], cube[1], cube[2], c='blue', s=100, marker='o')
# Add labels to each vertex
for i in range(cube.shape[1]):
    ax1.text(cube[0, i], cube[1, i], cube[2, i], f'  {i}', fontsize=12, color='black')
ax1.set_title('Original Cube')
ax1.set_xlabel('X')
ax1.set_ylabel('Y')
ax1.set_zlabel('Z')
ax1.set_xlim([-2, 2])
ax1.set_ylim([-2, 2])
ax1.set_zlim([-2, 2])

# Rotate around X-axis by 45 degrees
ax2 = fig.add_subplot(132, projection='3d')
angle_x = np.pi / 4  # 45 degrees
R_x = rotation_matrix_x(angle_x)
cube_rotated_x = R_x @ cube
ax2.scatter(cube_rotated_x[0], cube_rotated_x[1], cube_rotated_x[2], c='red', s=100, marker='o')
# Add labels to each vertex
for i in range(cube_rotated_x.shape[1]):
    ax2.text(cube_rotated_x[0, i], cube_rotated_x[1, i], cube_rotated_x[2, i], f'  {i}', fontsize=12, color='black')
ax2.set_title('Rotated around X-axis (45°)')
ax2.set_xlabel('X')
ax2.set_ylabel('Y')
ax2.set_zlabel('Z')
ax2.set_xlim([-2, 2])
ax2.set_ylim([-2, 2])
ax2.set_zlim([-2, 2])

# Combined rotation: X, Y, Z
ax3 = fig.add_subplot(133, projection='3d')
angle_y = np.pi / 6  # 30 degrees
angle_z = np.pi / 3  # 60 degrees
R_y = rotation_matrix_y(angle_y)
R_z = rotation_matrix_z(angle_z)
R_combined = R_z @ R_y @ R_x  # Apply rotations in order: X -> Y -> Z
cube_rotated_combined = R_combined @ cube
ax3.scatter(cube_rotated_combined[0], cube_rotated_combined[1], cube_rotated_combined[2], 
            c='green', s=100, marker='o')
# Add labels to each vertex
for i in range(cube_rotated_combined.shape[1]):
    ax3.text(cube_rotated_combined[0, i], cube_rotated_combined[1, i], cube_rotated_combined[2, i], 
             f'  {i}', fontsize=12, color='black')
ax3.set_title('Combined Rotation (X:45°, Y:30°, Z:60°)')
ax3.set_xlabel('X')
ax3.set_ylabel('Y')
ax3.set_zlabel('Z')
ax3.set_xlim([-2, 2])
ax3.set_ylim([-2, 2])
ax3.set_zlim([-2, 2])

plt.tight_layout()
plt.show()

print("Rotation Matrix around X-axis (45°):")
print(R_x)
print("\nRotation Matrix around Y-axis (30°):")
print(R_y)
print("\nRotation Matrix around Z-axis (60°):")
print(R_z)
print("\nCombined Rotation Matrix:")
print(R_combined)


